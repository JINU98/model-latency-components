from __future__ import annotations

import contextlib
import statistics
import time
from collections import defaultdict
from typing import Iterator


class LatencyRecorder:
    def __init__(self, sync_cuda: bool = True, torch_module=None) -> None:
        self.sync_cuda = sync_cuda
        self.torch = torch_module
        self.enabled = True
        self.samples_ms: dict[str, list[float]] = defaultdict(list)

    def sync(self) -> None:
        if self.sync_cuda and self.torch is not None and self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    @contextlib.contextmanager
    def record(self, key: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        self.sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            self.sync()
            self.samples_ms[key].append((time.perf_counter() - start) * 1000.0)

    @contextlib.contextmanager
    def disabled(self) -> Iterator[None]:
        previous = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = previous

    def clear(self) -> None:
        self.samples_ms.clear()

    def rows(self, metadata: dict[str, object], timed_repeats: int, phase_tokens: int) -> list[dict[str, object]]:
        totals = {key: sum(values) for key, values in self.samples_ms.items() if values}
        grand_total = sum(totals.values())
        rows: list[dict[str, object]] = []
        timed_repeats = max(timed_repeats, 1)
        phase_tokens = max(phase_tokens, 1)
        for key in sorted(totals):
            values = self.samples_ms[key]
            total_ms = totals[key]
            row = dict(metadata)
            row.update(
                {
                    "operation_key": key,
                    "count": len(values),
                    "avg_ms": statistics.fmean(values),
                    "min_ms": min(values),
                    "max_ms": max(values),
                    "std_ms": statistics.pstdev(values) if len(values) > 1 else 0.0,
                    "total_ms": total_ms,
                    "avg_total_ms_per_repeat": total_ms / timed_repeats,
                    "avg_total_ms_per_token": total_ms / (timed_repeats * phase_tokens),
                    "pct_total": (100.0 * total_ms / grand_total) if grand_total else 0.0,
                }
            )
            rows.append(row)
        return rows
