from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class SSMShape:
    name: str
    d_model: int
    num_layers: int
    d_inner: int
    state_dim: int
    conv_kernel_size: int = 4
    chunk_size: int = 128
    vocab_size: int = 32000
    note: str = ""


MODEL_SHAPES: dict[str, SSMShape] = {
    "tiny_debug": SSMShape("tiny_debug", 128, 2, 256, 8, conv_kernel_size=4, chunk_size=32, note="fast CPU smoke test"),
    "mamba_130m_like": SSMShape("mamba_130m_like", 768, 24, 1536, 16, conv_kernel_size=4, chunk_size=128),
    "mamba_370m_like": SSMShape("mamba_370m_like", 1024, 48, 2048, 16, conv_kernel_size=4, chunk_size=128),
    "mamba2_780m_like": SSMShape("mamba2_780m_like", 1536, 48, 3072, 64, conv_kernel_size=4, chunk_size=128),
    "hyena_small_like": SSMShape("hyena_small_like", 768, 24, 1536, 16, conv_kernel_size=3, chunk_size=256),
    "griffin_recurrent_like": SSMShape("griffin_recurrent_like", 1024, 24, 2048, 128, conv_kernel_size=4, chunk_size=128),
}

FAMILY_DEFAULT_SHAPES = {
    "mamba": "mamba_130m_like",
    "mamba2": "mamba2_780m_like",
    "hyena": "hyena_small_like",
    "recurrent": "griffin_recurrent_like",
}

SEQ_LEN_PRESETS = {
    "quick": [64, 128],
    "standard": [256, 512, 1024, 2048],
    "long": [512, 1024, 2048, 4096, 8192],
}


def parse_int_list(value: str | None, fallback: list[int]) -> list[int]:
    if not value:
        return fallback
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def shape_with_overrides(
    base: SSMShape,
    d_model: int | None,
    num_layers: int | None,
    d_inner: int | None,
    state_dim: int | None,
    conv_kernel_size: int | None,
    chunk_size: int | None,
) -> SSMShape:
    if not any(v is not None for v in [d_model, num_layers, d_inner, state_dim, conv_kernel_size, chunk_size]):
        return base
    d_model = d_model or base.d_model
    return replace(
        base,
        name=f"custom_d{d_model}_layers{num_layers or base.num_layers}",
        d_model=d_model,
        num_layers=num_layers or base.num_layers,
        d_inner=d_inner or max(2 * d_model, base.d_inner if d_model == base.d_model else 0),
        state_dim=state_dim or base.state_dim,
        conv_kernel_size=conv_kernel_size or base.conv_kernel_size,
        chunk_size=chunk_size or base.chunk_size,
        note="custom override",
    )


def estimate_state_gb(batch_size: int, shape: SSMShape, dtype_bytes: int) -> float:
    state = batch_size * shape.num_layers * shape.d_inner * shape.state_dim * dtype_bytes
    conv = batch_size * shape.num_layers * shape.d_inner * max(shape.conv_kernel_size - 1, 1) * dtype_bytes
    return (state + conv) / (1024**3)


def dtype_bytes(dtype_name: str) -> int:
    return 2 if dtype_name in {"float16", "bfloat16", "fp16", "bf16"} else 4
