"""Composable optical pipeline.

Stages run in a fixed physical order:

1. spatially varying aberrations + LaCA;
2. veiling glare / SA halo / starburst / micro-scatter;
3. multi-path ghosts / arc flares / cover-glass halo / directional wash;
4. vignetting.

Each stage is wrapped in :class:`~vintage_lens.utils.vram.VramTracker`, and cached
GPU memory is released at every stage boundary.  Diagnostics are captured only on a
small downsampled canvas, never as full-resolution three-channel copies.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import cupy as cp

from ..config import LensProfile
from ..light_source import LightSourceField
from ..utils.fft_utils import downsample_area_rgb, upsample_bilinear_rgb
from ..utils.vram import StageStats, VramTracker, free_gpu_memory
from .aberrations import apply_radial_psf_laca
from .coords import half_diagonal
from .ghosts_flares import apply_ghosts_flares
from .glare_halo import apply_glare_halo
from .presets import get_preset
from .vignetting import apply_vignetting

__all__ = ["OpticalDiagnostics", "OpticalPipeline"]


def _as_rgb(img_rgb: cp.ndarray) -> cp.ndarray:
    arr = cp.asarray(img_rgb, dtype=cp.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"rgb_wb must have shape (H, W, 3), got {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("rgb_wb must be non-empty")
    return cp.ascontiguousarray(arr)


def _ds_layer(
    layer: cp.ndarray | None,
    height: int,
    width: int,
    scale: int,
) -> cp.ndarray:
    """Return a compact diagnostic copy of a stage layer."""

    if layer is None:
        target_h = max(1, int(height) // int(scale))
        target_w = max(1, int(width) // int(scale))
        return cp.zeros((target_h, target_w, 3), dtype=cp.float32)
    arr = cp.asarray(layer, dtype=cp.float32)
    if arr.ndim == 2:
        arr = cp.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return cp.zeros((1, 1, 3), dtype=cp.float32)
    target_h = max(1, int(height) // int(scale))
    target_w = max(1, int(width) // int(scale))
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h == target_h and w == target_w:
        return cp.array(arr, copy=True)
    if h % target_h == 0 and w % target_w == 0 and h >= target_h and w >= target_w:
        sy, sx = h // target_h, w // target_w
        if sy == sx:
            return downsample_area_rgb(arr, sy)
    return upsample_bilinear_rgb(arr, (target_h, target_w))


@dataclass
class OpticalDiagnostics:
    """Compact diagnostics returned by :meth:`OpticalPipeline.process`."""

    glare_layer_ds: cp.ndarray
    ghost_layer_ds: cp.ndarray
    glare_scale: int = 1
    ghost_scale: int = 1
    stage_stats: list[StageStats] = field(default_factory=list)
    stage_times_ms: dict[str, float] = field(default_factory=dict)
    peak_pool_gb: float = 0.0
    peak_device_gb: float = 0.0
    tracker: VramTracker | None = None
    caustic_layer_ds: cp.ndarray | None = None

    def __getitem__(self, key: str) -> Any:
        if not hasattr(self, key):
            raise KeyError(key)
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self):
        return (
            "glare_layer_ds",
            "ghost_layer_ds",
            "glare_scale",
            "ghost_scale",
            "stage_stats",
            "stage_times_ms",
            "peak_pool_gb",
            "peak_device_gb",
            "caustic_layer_ds",
        )

    def items(self):
        return [(key, self[key]) for key in self.keys()]

    def values(self):
        return [self[key] for key in self.keys()]

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.keys()

    def __len__(self) -> int:
        return len(self.keys())


class OpticalPipeline:
    """Run the four optical stages in physical order."""

    STAGE_NAMES = ("aberrations", "glare_halo", "ghosts_flares", "vignetting")

    def __init__(
        self,
        profile: LensProfile | str | None = None,
        tracker: VramTracker | None = None,
        *,
        max_vram_gb: float = 12.0,
        diagnostics_scale: int = 8,
        preset: str | None = None,
        preset_name: str | None = None,
    ) -> None:
        name = preset if preset is not None else preset_name
        if profile is None:
            if name is None:
                raise ValueError("a LensProfile or preset name is required")
            profile = get_preset(name)
        if isinstance(profile, str):
            profile = get_preset(profile)
        if not isinstance(profile, LensProfile):
            raise TypeError("profile must be a LensProfile or a preset name")
        self.profile = profile
        self.tracker = tracker if tracker is not None else VramTracker(
            max_vram_gb=float(max_vram_gb)
        )
        self.diagnostics_scale = max(1, int(diagnostics_scale))
        self.last_diagnostics: OpticalDiagnostics | None = None

    # -- helpers --------------------------------------------------------

    def _tracked(self, name: str):
        return self.tracker.stage(name)

    def _free(self) -> None:
        try:
            free_gpu_memory()
        except Exception:
            pass

    # -- public API -----------------------------------------------------

    def process(
        self,
        rgb_wb: cp.ndarray,
        light_field: LightSourceField | None = None,
        *,
        clip_mask_rgb: cp.ndarray | None = None,
        meta: Any = None,
        optical_center: tuple[float, float] | None = None,
        center: tuple[float, float] | None = None,
        light_source: LightSourceField | None = None,
        return_diagnostics: bool = False,
    ):
        """Run all enabled stages.

        Parameters
        ----------
        rgb_wb:
            White-balanced scene-linear RGB, ``(H, W, 3)``.
        light_field:
            Optional pluggable :class:`LightSourceField`; it drives ghosts, arc
            flares, cover-glass halo and excess-radiance glare.
        optical_center:
            Optional normalized centre override.  Defaults to the profile's centre.
        return_diagnostics:
            When true, return ``(rgb_out, OpticalDiagnostics)``.

        The input is never modified.
        """

        started = time.perf_counter()
        if light_source is not None:
            light_field = light_source
        current = cp.array(_as_rgb(rgb_wb), copy=True)
        height, width = int(current.shape[0]), int(current.shape[1])
        center = (
            tuple(float(v) for v in optical_center)
            if optical_center is not None
            else (
                tuple(float(v) for v in center)
                if center is not None
                else tuple(float(v) for v in self.profile.optical_center)
            )
        )
        r0 = float(half_diagonal(height, width))
        stage_times: dict[str, float] = {}

        glare_layer_full: cp.ndarray | None = None
        ghost_layer_full: cp.ndarray | None = None
        caustic_layer_full: cp.ndarray | None = None
        glare_scale = 1
        ghost_scale = 1

        stage_started = time.perf_counter()
        with self._tracked("aberrations"):
            if self.profile.aberrations.enabled:
                next_img = apply_radial_psf_laca(
                    current,
                    self.profile.aberrations,
                    center,
                    half_diagonal_px=r0,
                )
                current = next_img
        stage_times["aberrations"] = (time.perf_counter() - stage_started) * 1000.0
        self._free()

        stage_started = time.perf_counter()
        with self._tracked("glare_halo"):
            if self.profile.glare_halo.enabled:
                next_img, glare_diag = apply_glare_halo(
                    current,
                    self.profile.glare_halo,
                    light_field,
                    center,
                    return_diagnostics=True,
                )
                glare_layer_full = glare_diag.glare_only_ds
                glare_scale = int(glare_diag.scale)
                current = next_img
        stage_times["glare_halo"] = (time.perf_counter() - stage_started) * 1000.0
        self._free()

        stage_started = time.perf_counter()
        with self._tracked("ghosts_flares"):
            if self.profile.ghosts_flares.enabled:
                next_img, ghost_diag = apply_ghosts_flares(
                    current,
                    self.profile.ghosts_flares,
                    light_field,
                    center,
                    return_diagnostics=True,
                )
                ghost_layer_full = ghost_diag.ghost_layer_ds
                if ghost_layer_full is None:
                    ghost_layer_full = ghost_diag.flare_only_ds
                caustic_layer_full = ghost_diag.caustic_layer_ds
                ghost_scale = int(ghost_diag.scale)
                current = next_img
        stage_times["ghosts_flares"] = (time.perf_counter() - stage_started) * 1000.0
        self._free()

        stage_started = time.perf_counter()
        with self._tracked("vignetting"):
            if self.profile.vignetting.enabled:
                current = apply_vignetting(
                    current,
                    self.profile.vignetting,
                    center,
                )
        stage_times["vignetting"] = (time.perf_counter() - stage_started) * 1000.0
        self._free()

        cp.nan_to_num(current, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        cp.maximum(current, 0.0, out=current)
        stage_times["total"] = (time.perf_counter() - started) * 1000.0

        diagnostics = OpticalDiagnostics(
            glare_layer_ds=_ds_layer(
                glare_layer_full, height, width, self.diagnostics_scale
            ),
            ghost_layer_ds=_ds_layer(
                ghost_layer_full, height, width, self.diagnostics_scale
            ),
            glare_scale=int(glare_scale),
            ghost_scale=int(ghost_scale),
            stage_stats=list(self.tracker.stages),
            stage_times_ms=stage_times,
            peak_pool_gb=float(self.tracker.peak_used_gb),
            peak_device_gb=float(self.tracker.peak_device_used_gb),
            tracker=self.tracker,
            caustic_layer_ds=(
                None
                if caustic_layer_full is None
                else _ds_layer(
                    caustic_layer_full,
                    height,
                    width,
                    self.diagnostics_scale,
                )
            ),
        )
        self.last_diagnostics = diagnostics
        if return_diagnostics:
            return current, diagnostics
        return current

    def __call__(self, *args, **kwargs):
        return self.process(*args, **kwargs)

    def run(self, *args, **kwargs):
        """Alias for :meth:`process`."""

        return self.process(*args, **kwargs)

    def apply(self, *args, **kwargs):
        """Alias for :meth:`process`."""

        return self.process(*args, **kwargs)

    def summary(self) -> str:
        """Human-readable stage summary."""

        return self.tracker.summary()
