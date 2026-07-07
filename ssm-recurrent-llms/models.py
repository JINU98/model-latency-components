from __future__ import annotations

import math
from typing import Any

from config import SSMShape
from latency import LatencyRecorder


def require_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise SystemExit("PyTorch is required. Install torch before running the profiler.") from exc
    return torch, nn, F


torch, nn, F = require_torch()


class ProfiledFFN(nn.Module):
    def __init__(self, d_model: int, d_inner: int, recorder: LatencyRecorder) -> None:
        super().__init__()
        self.recorder = recorder
        self.linear1 = nn.Linear(d_model, d_inner, bias=False)
        self.linear2 = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x):
        with self.recorder.record("ff.linear1"):
            hidden = self.linear1(x)
        with self.recorder.record("ff.gelu"):
            hidden = F.gelu(hidden)
        with self.recorder.record("ff.linear2"):
            return self.linear2(hidden)


class MambaBlock(nn.Module):
    def __init__(self, shape: SSMShape, recorder: LatencyRecorder, use_ffn: bool = False) -> None:
        super().__init__()
        self.shape = shape
        self.recorder = recorder
        self.norm1 = nn.LayerNorm(shape.d_model)
        self.in_proj = nn.Linear(shape.d_model, 2 * shape.d_inner, bias=False)
        self.depthwise_conv = nn.Conv1d(
            shape.d_inner,
            shape.d_inner,
            kernel_size=shape.conv_kernel_size,
            groups=shape.d_inner,
            padding=shape.conv_kernel_size - 1,
            bias=True,
        )
        dt_rank = max(8, min(64, shape.d_model // 16))
        self.dt_rank = dt_rank
        self.param_proj = nn.Linear(shape.d_inner, dt_rank + 2 * shape.state_dim, bias=False)
        self.dt_proj = nn.Linear(dt_rank, shape.d_inner, bias=True)
        self.a_log = nn.Parameter(torch.randn(shape.d_inner, shape.state_dim) * 0.02)
        self.d_skip = nn.Parameter(torch.ones(shape.d_inner))
        self.out_proj = nn.Linear(shape.d_inner, shape.d_model, bias=False)
        self.norm2 = nn.LayerNorm(shape.d_model)
        self.ffn = ProfiledFFN(shape.d_model, shape.d_inner, recorder) if use_ffn else None

    def _initial_state(self, batch_size: int, device, dtype) -> dict[str, Any]:
        with self.recorder.record("model.cache_or_state_alloc"):
            return {
                "ssm": torch.zeros(batch_size, self.shape.d_inner, self.shape.state_dim, device=device, dtype=dtype),
                "conv": torch.zeros(
                    batch_size,
                    self.shape.d_inner,
                    max(self.shape.conv_kernel_size - 1, 1),
                    device=device,
                    dtype=dtype,
                ),
            }

    def forward(self, x, state: dict[str, Any] | None = None):
        residual = x
        with self.recorder.record("block.norm1"):
            x = self.norm1(x)
        batch_size, seq_len, _ = x.shape
        if state is None:
            state = self._initial_state(batch_size, x.device, x.dtype)

        with self.recorder.record("ssm.in_projection"):
            projected = self.in_proj(x)
        x_branch, gate = projected.chunk(2, dim=-1)

        if seq_len == 1:
            with self.recorder.record("ssm.conv_state_read"):
                conv_state = state["conv"]
            conv_input = torch.cat([conv_state, x_branch.transpose(1, 2)], dim=-1)
            with self.recorder.record("ssm.depthwise_conv"):
                conv_out = self.depthwise_conv(conv_input)[..., -1:].transpose(1, 2)
            with self.recorder.record("ssm.conv_state_write"):
                next_conv = conv_input[..., -max(self.shape.conv_kernel_size - 1, 1) :].detach()
        else:
            with self.recorder.record("ssm.depthwise_conv"):
                conv_out = self.depthwise_conv(x_branch.transpose(1, 2))[..., :seq_len].transpose(1, 2)
            with self.recorder.record("ssm.conv_state_write"):
                next_conv = x_branch.transpose(1, 2)[..., -max(self.shape.conv_kernel_size - 1, 1) :].detach()

        with self.recorder.record("ssm.param_proj"):
            params = self.param_proj(conv_out)
        dt_low, b_param, c_param = torch.split(params, [self.dt_rank, self.shape.state_dim, self.shape.state_dim], dim=-1)
        with self.recorder.record("ssm.dt_projection"):
            dt = F.softplus(self.dt_proj(dt_low))
        with self.recorder.record("ssm.discretize"):
            decay = torch.sigmoid(dt).unsqueeze(-1)

        if seq_len == 1:
            with self.recorder.record("ssm.state_read"):
                ssm_state = state["ssm"]
            with self.recorder.record("ssm.decode_state_update"):
                next_ssm = ssm_state * decay[:, 0] + conv_out[:, 0].unsqueeze(-1) * b_param[:, 0].unsqueeze(1)
                y = (next_ssm * c_param[:, 0].unsqueeze(1)).sum(dim=-1) + conv_out[:, 0] * self.d_skip
                y = y.unsqueeze(1)
            with self.recorder.record("ssm.state_write"):
                next_ssm = next_ssm.detach()
        else:
            with self.recorder.record("ssm.selective_scan"):
                scan_input = conv_out.unsqueeze(-1) * b_param.unsqueeze(2)
                scan_state = torch.cumsum(scan_input, dim=1)
                y = (scan_state * c_param.unsqueeze(2)).sum(dim=-1) + conv_out * self.d_skip
                next_ssm = scan_state[:, -1].detach()

        with self.recorder.record("ssm.gate_activation"):
            y = y * F.silu(gate)
        with self.recorder.record("ssm.out_projection"):
            y = self.out_proj(y)
        with self.recorder.record("block.residual_add"):
            x = residual + y

        if self.ffn is not None:
            residual = x
            with self.recorder.record("block.norm2"):
                x = self.norm2(x)
            x = residual + self.ffn(x)
        return x, {"ssm": next_ssm, "conv": next_conv}


class Mamba2Block(nn.Module):
    def __init__(self, shape: SSMShape, recorder: LatencyRecorder) -> None:
        super().__init__()
        self.shape = shape
        self.recorder = recorder
        self.norm1 = nn.LayerNorm(shape.d_model)
        self.in_proj = nn.Linear(shape.d_model, 2 * shape.d_inner, bias=False)
        self.out_proj = nn.Linear(shape.d_inner, shape.d_model, bias=False)
        self.state_proj = nn.Linear(shape.d_inner, shape.state_dim, bias=False)

    def _initial_state(self, batch_size: int, device, dtype):
        with self.recorder.record("model.cache_or_state_alloc"):
            return torch.zeros(batch_size, self.shape.d_inner, self.shape.state_dim, device=device, dtype=dtype)

    def forward(self, x, state=None):
        residual = x
        with self.recorder.record("block.norm1"):
            x = self.norm1(x)
        batch_size, seq_len, _ = x.shape
        if state is None:
            state = self._initial_state(batch_size, x.device, x.dtype)

        with self.recorder.record("ssm.ssd_projection"):
            hidden, gate = self.in_proj(x).chunk(2, dim=-1)
        if seq_len == 1:
            with self.recorder.record("ssm.state_read"):
                prev_state = state
            with self.recorder.record("ssm.ssd_state_update"):
                token_hidden = hidden[:, 0]
                update = self.state_proj(token_hidden).unsqueeze(1)
                next_state = 0.95 * prev_state + token_hidden.unsqueeze(-1) * torch.tanh(update)
                y = next_state.mean(dim=-1).unsqueeze(1)
            with self.recorder.record("ssm.state_write"):
                next_state = next_state.detach()
        else:
            chunk_size = max(1, self.shape.chunk_size)
            pad = (chunk_size - seq_len % chunk_size) % chunk_size
            h = F.pad(hidden, (0, 0, 0, pad))
            chunks = h.view(batch_size, -1, chunk_size, self.shape.d_inner)
            with self.recorder.record("ssm.ssd_chunk_scan"):
                chunk_scan = torch.cumsum(chunks, dim=2)
            with self.recorder.record("ssm.ssd_state_passing"):
                chunk_state = torch.cumsum(chunk_scan[:, :, -1], dim=1)
            with self.recorder.record("ssm.ssd_combine"):
                y = (chunk_scan + chunk_state[:, :, None, :]).reshape(batch_size, -1, self.shape.d_inner)[:, :seq_len]
                next_state = self.state_proj(y[:, -1]).unsqueeze(1).expand(-1, self.shape.d_inner, -1).detach()

        with self.recorder.record("ssm.gate_activation"):
            y = y * F.silu(gate)
        with self.recorder.record("ssm.out_projection"):
            y = self.out_proj(y)
        with self.recorder.record("block.residual_add"):
            return residual + y, next_state


class HyenaBlock(nn.Module):
    def __init__(self, shape: SSMShape, recorder: LatencyRecorder) -> None:
        super().__init__()
        self.shape = shape
        self.recorder = recorder
        self.norm1 = nn.LayerNorm(shape.d_model)
        self.in_proj = nn.Linear(shape.d_model, 2 * shape.d_inner, bias=False)
        self.short_conv = nn.Conv1d(shape.d_inner, shape.d_inner, kernel_size=shape.conv_kernel_size, groups=shape.d_inner, padding=shape.conv_kernel_size - 1)
        self.out_proj = nn.Linear(shape.d_inner, shape.d_model, bias=False)
        self.filter_scale = nn.Parameter(torch.randn(shape.d_inner) * 0.02)

    def forward(self, x, state=None):
        residual = x
        with self.recorder.record("block.norm1"):
            x = self.norm1(x)
        batch_size, seq_len, _ = x.shape
        with self.recorder.record("hyena.in_projection"):
            hidden, gate = self.in_proj(x).chunk(2, dim=-1)
        with self.recorder.record("hyena.short_conv"):
            hidden = self.short_conv(hidden.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        if seq_len == 1:
            with self.recorder.record("recurrent.state_read"):
                prev = state if state is not None else torch.zeros_like(hidden[:, 0])
            with self.recorder.record("recurrent.state_update"):
                y = (0.9 * prev + hidden[:, 0]).unsqueeze(1)
            with self.recorder.record("recurrent.state_write"):
                next_state = y[:, 0].detach()
        else:
            fft_len = 2 ** math.ceil(math.log2(max(2 * seq_len, 2)))
            with self.recorder.record("hyena.filter_generation"):
                t = torch.arange(seq_len, device=x.device, dtype=hidden.dtype)
                filt = torch.exp(-t / max(seq_len, 1))[None, :, None] * self.filter_scale[None, None, :]
            with self.recorder.record("hyena.fft_forward"):
                hidden_f = torch.fft.rfft(hidden.float(), n=fft_len, dim=1)
                filt_f = torch.fft.rfft(filt.float(), n=fft_len, dim=1)
            with self.recorder.record("hyena.long_conv"):
                y_f = hidden_f * filt_f
            with self.recorder.record("hyena.fft_inverse"):
                y = torch.fft.irfft(y_f, n=fft_len, dim=1)[:, :seq_len].to(hidden.dtype)
            next_state = y[:, -1].detach()
        with self.recorder.record("hyena.gate_multiply"):
            y = y * F.silu(gate)
        with self.recorder.record("hyena.out_projection"):
            y = self.out_proj(y)
        with self.recorder.record("block.residual_add"):
            return residual + y, next_state


class RecurrentBlock(nn.Module):
    def __init__(self, shape: SSMShape, recorder: LatencyRecorder) -> None:
        super().__init__()
        self.shape = shape
        self.recorder = recorder
        self.norm1 = nn.LayerNorm(shape.d_model)
        self.in_proj = nn.Linear(shape.d_model, shape.d_inner, bias=False)
        self.gate_proj = nn.Linear(shape.d_model, shape.d_inner, bias=False)
        self.out_proj = nn.Linear(shape.d_inner, shape.d_model, bias=False)

    def _initial_state(self, batch_size: int, device, dtype):
        with self.recorder.record("model.cache_or_state_alloc"):
            return torch.zeros(batch_size, self.shape.d_inner, device=device, dtype=dtype)

    def forward(self, x, state=None):
        residual = x
        with self.recorder.record("block.norm1"):
            x = self.norm1(x)
        batch_size, seq_len, _ = x.shape
        if state is None:
            state = self._initial_state(batch_size, x.device, x.dtype)
        with self.recorder.record("recurrent.in_projection"):
            values = self.in_proj(x)
        with self.recorder.record("recurrent.gate_projection"):
            gates = torch.sigmoid(self.gate_proj(x))
        outputs = []
        current = state
        if seq_len == 1:
            with self.recorder.record("recurrent.state_read"):
                current = state
        with self.recorder.record("recurrent.state_update"):
            for idx in range(seq_len):
                current = gates[:, idx] * current + (1.0 - gates[:, idx]) * torch.tanh(values[:, idx])
                outputs.append(current)
            y = torch.stack(outputs, dim=1)
        with self.recorder.record("recurrent.state_write"):
            next_state = current.detach()
        with self.recorder.record("recurrent.out_projection"):
            y = self.out_proj(y)
        with self.recorder.record("block.residual_add"):
            return residual + y, next_state


class SyntheticSSMLM(nn.Module):
    def __init__(self, shape: SSMShape, family: str, recorder: LatencyRecorder) -> None:
        super().__init__()
        self.shape = shape
        self.family = family
        self.recorder = recorder
        self.token_embedding = nn.Embedding(shape.vocab_size, shape.d_model)
        if family == "mamba":
            block_factory = lambda: MambaBlock(shape, recorder, use_ffn=False)
        elif family == "mamba2":
            block_factory = lambda: Mamba2Block(shape, recorder)
        elif family == "hyena":
            block_factory = lambda: HyenaBlock(shape, recorder)
        elif family == "recurrent":
            block_factory = lambda: RecurrentBlock(shape, recorder)
        else:
            raise ValueError(f"Unsupported SSM family: {family}")
        self.layers = nn.ModuleList([block_factory() for _ in range(shape.num_layers)])
        self.final_norm = nn.LayerNorm(shape.d_model)
        self.output_head = nn.Linear(shape.d_model, shape.vocab_size, bias=False)

    def forward(self, input_ids, states=None, full_logits: bool = True):
        with self.recorder.record("model.token_embedding"):
            x = self.token_embedding(input_ids)
        if states is None:
            states = [None] * len(self.layers)
        next_states = []
        for layer, state in zip(self.layers, states):
            x, next_state = layer(x, state)
            next_states.append(next_state)
        with self.recorder.record("model.final_norm"):
            x = self.final_norm(x)
        logits_input = x if full_logits else x[:, -1:, :]
        with self.recorder.record("model.output_head"):
            _ = self.output_head(logits_input)
        return x, next_states


def build_model(shape: SSMShape, family: str, recorder: LatencyRecorder, device, dtype):
    model = SyntheticSSMLM(shape, family, recorder).to(device=device, dtype=dtype)
    model.recorder = recorder
    return model
