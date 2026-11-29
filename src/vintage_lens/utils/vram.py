"""CuPy VRAM accounting and lightweight per-stage peak tracking.

The tracker deliberately uses only CuPy's default memory pool statistics and
``cudaMemGetInfo``.  It does not install hooks into kernels, so it is safe to use
around any CuPy code and adds essentially no GPU work.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

import cupy as cp

_MB = 1024.0 * 1024.0


def _default_pool() -> cp.cuda.MemoryPool:
    return cp.get_default_memory_pool()


def free_gpu_memory() -> None:
    """Synchronize the default stream and release all CuPy GPU workspaces.

    ``MemoryPool.free_all_blocks()`` only returns *allocation* blocks.  cuFFT keeps
    its own plan/workspace cache keyed by transform size, and those workspaces are
    not part of the CuPy pool.  A 61 MP optical pipeline can accumulate several
    gigabytes there across 10 ghost paths, three glare scales and four presets, so the
    plan cache must be cleared explicitly at every stage boundary.
    """

    cp.cuda.Stream.null.synchronize()
    try:
        cp.fft.config.get_plan_cache().clear()
    except Exception:
        # Older / non-CUDA CuPy builds may not expose a plan cache.
        pass
    _default_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def get_vram_stats() -> dict[str, float]:
    """Return a snapshot of CuPy-pool and device memory usage in MiB."""

    pool = _default_pool()
    free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
    device_total = float(total_bytes) / _MB
    device_used = float(total_bytes - free_bytes) / _MB
    return {
        "used_mb": float(pool.used_bytes()) / _MB,
        "pool_total_mb": float(pool.total_bytes()) / _MB,
        "device_used_mb": device_used,
        "device_total_mb": device_total,
    }


@dataclass
class StageStats:
    """Recorded usage for one :meth:`VramTracker.stage` block."""

    name: str
    start_used_mb: float
    end_used_mb: float
    peak_used_mb: float
    start_device_used_mb: float
    end_device_used_mb: float
    peak_device_used_mb: float
    elapsed_ms: float

    @property
    def peak_used_gb(self) -> float:
        return self.peak_used_mb / 1024.0

    @property
    def peak_device_used_gb(self) -> float:
        return self.peak_device_used_mb / 1024.0


@dataclass
class VramTracker:
    """Track CuPy pool and device memory peaks around named stages.

    Example
    -------
    >>> tracker = VramTracker(max_vram_gb=12.0)
    >>> with tracker.stage("demosaic"):
    ...     ...  # GPU work
    >>> print(tracker.summary())
    """

    max_vram_gb: float = 12.0
    enforce_limit: bool = False
    stages: list[StageStats] = field(default_factory=list)
    baseline_device_used_mb: float | None = None

    def __post_init__(self) -> None:
        # ``cudaMemGetInfo`` is device-wide, so it includes unrelated desktop
        # applications.  Record the pre-pipeline device usage once and report the
        # *delta* as this process's true CUDA footprint.
        if self.baseline_device_used_mb is None:
            try:
                self.baseline_device_used_mb = float(
                    get_vram_stats()["device_used_mb"]
                )
            except Exception:  # pragma: no cover - no CUDA context available
                self.baseline_device_used_mb = 0.0

    @property
    def baseline_device_used_gb(self) -> float:
        """Device usage at tracker creation, in GiB."""

        return max(0.0, float(self.baseline_device_used_mb or 0.0)) / 1024.0

    @property
    def peak_device_delta_gb(self) -> float:
        """Peak device usage attributable to this pipeline, in GiB.

        The raw device peak includes arbitrary host desktop applications.  The delta
        against the tracker-creation baseline is the meaningful CUDA budget number
        and includes transient cuFFT plan workspaces.
        """

        if not self.stages:
            return 0.0
        baseline = float(self.baseline_device_used_mb or 0.0)
        peak_mb = max(stage.peak_device_used_mb for stage in self.stages)
        return max(0.0, (peak_mb - baseline) / 1024.0)

    def stage(self, name: str) -> "_StageContext":
        """Return a context manager that records one named stage."""

        return _StageContext(self, name)

    @property
    def peak_used_gb(self) -> float:
        """Largest CuPy-pool peak observed across all recorded stages."""

        if not self.stages:
            return 0.0
        return max(stage.peak_used_mb for stage in self.stages) / 1024.0

    @property
    def peak_device_used_gb(self) -> float:
        """Largest device-wide usage observed across all recorded stages."""

        if not self.stages:
            return 0.0
        return max(stage.peak_device_used_mb for stage in self.stages) / 1024.0

    def summary(self) -> str:
        """Human-readable per-stage summary."""

        if not self.stages:
            return "VramTracker: no stages recorded"
        lines = [
            "VramTracker stage summary "
            f"(limit={self.max_vram_gb:.2f} GiB, enforce={self.enforce_limit})"
        ]
        for stage in self.stages:
            lines.append(
                f"  {stage.name:<24s} "
                f"pool {stage.start_used_mb:8.1f} -> {stage.end_used_mb:8.1f} "
                f"peak {stage.peak_used_mb:8.1f} MiB | "
                f"device peak {stage.peak_device_used_mb:8.1f} MiB | "
                f"{stage.elapsed_ms:8.1f} ms"
            )
        lines.append(
            f"  PEAK pool={self.peak_used_gb:.3f} GiB, "
            f"device={self.peak_device_used_gb:.3f} GiB, "
            f"device delta={self.peak_device_delta_gb:.3f} GiB "
            f"(baseline {self.baseline_device_used_gb:.3f} GiB)"
        )
        return "\n".join(lines)

    def reset(self) -> None:
        """Forget all recorded stages."""

        self.stages.clear()

    def _check_limit(self, stats: StageStats) -> None:
        if not self.enforce_limit:
            return
        pool_peak_gb = stats.peak_used_mb / 1024.0
        baseline = float(self.baseline_device_used_mb or 0.0)
        device_delta_gb = max(0.0, (stats.peak_device_used_mb - baseline) / 1024.0)
        if pool_peak_gb > self.max_vram_gb or device_delta_gb > self.max_vram_gb:
            raise MemoryError(
                f"VRAM limit exceeded in stage {stats.name!r}: "
                f"pool peak {pool_peak_gb:.3f} GiB, "
                f"device delta {device_delta_gb:.3f} GiB "
                f"(raw {stats.peak_device_used_mb / 1024.0:.3f} GiB), "
                f"limit {self.max_vram_gb:.3f} GiB"
            )


class _StageContext:
    """Context manager implementation for one tracker stage."""

    _SAMPLE_INTERVAL_S = 0.005

    def __init__(self, tracker: VramTracker, name: str) -> None:
        self._tracker = tracker
        self._name = name
        self._start = 0.0
        self._start_stats: dict[str, float] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._peak_used_mb = 0.0
        self._peak_device_used_mb = 0.0

    def __enter__(self) -> "_StageContext":
        cp.cuda.Stream.null.synchronize()
        self._start = time.perf_counter()
        self._start_stats = get_vram_stats()
        self._peak_used_mb = self._start_stats["used_mb"]
        self._peak_device_used_mb = self._start_stats["device_used_mb"]
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._sample_loop,
            name=f"vram-{self._name}",
            daemon=True,
        )
        self._thread.start()
        return self

    def _sample_loop(self) -> None:
        while not self._stop.wait(self._SAMPLE_INTERVAL_S):
            try:
                stats = get_vram_stats()
            except Exception:
                return
            with self._lock:
                self._peak_used_mb = max(self._peak_used_mb, stats["used_mb"])
                self._peak_device_used_mb = max(
                    self._peak_device_used_mb, stats["device_used_mb"]
                )

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        cp.cuda.Stream.null.synchronize()
        elapsed_ms = (time.perf_counter() - self._start) * 1000.0
        end_stats = get_vram_stats()
        with self._lock:
            peak_used = max(
                self._peak_used_mb,
                self._start_stats["used_mb"],
                end_stats["used_mb"],
            )
            peak_device = max(
                self._peak_device_used_mb,
                self._start_stats["device_used_mb"],
                end_stats["device_used_mb"],
            )
        stage = StageStats(
            name=self._name,
            start_used_mb=self._start_stats["used_mb"],
            end_used_mb=end_stats["used_mb"],
            peak_used_mb=peak_used,
            start_device_used_mb=self._start_stats["device_used_mb"],
            end_device_used_mb=end_stats["device_used_mb"],
            peak_device_used_mb=peak_device,
            elapsed_ms=elapsed_ms,
        )
        self._tracker.stages.append(stage)
        self._tracker._check_limit(stage)
        # Returning False re-raises any exception from the with-body.
        return False
