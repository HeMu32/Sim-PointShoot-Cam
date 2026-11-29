"""Centrally symmetric cos^4 + mechanical vignetting.

The attenuation is computed around the exact pixel centre of symmetry and applied
channel-by-channel on the GPU.  A single scalar radial map is shared by all three
channels; the optional edge tint is a small per-channel modulation.
"""

from __future__ import annotations

import math

import cupy as cp

from ..config import VignettingConfig
from .coords import half_diagonal, make_polar_grid

__all__ = ["vignetting_map", "apply_vignetting"]


def vignetting_map(
    height: int,
    width: int,
    cfg: VignettingConfig | None = None,
    optical_center: tuple[float, float] = (0.5, 0.5),
) -> cp.ndarray:
    """Return the scalar vignetting map ``(H, W)`` in ``[0.05, 1]``."""

    config = cfg if cfg is not None else VignettingConfig()
    h, w = int(height), int(width)
    if h < 1 or w < 1:
        raise ValueError("height and width must be positive")
    grid = make_polar_grid(h, w, optical_center)
    rho = grid.rho
    theta = rho * cp.float32(math.radians(float(config.fov_half_angle_deg)))
    cos4 = cp.power(cp.cos(theta), cp.float32(float(config.cos4_power)))
    mechanical = cp.float32(1.0) - cp.float32(float(config.mechanical_v2)) * rho * rho
    mechanical -= cp.float32(float(config.mechanical_v4)) * rho**4
    mechanical = cp.clip(mechanical, cp.float32(0.05), cp.float32(1.0))
    attenuation = cos4 * mechanical
    return cp.clip(attenuation, cp.float32(0.05), cp.float32(1.0)).astype(
        cp.float32, copy=False
    )


def apply_vignetting(
    img_rgb: cp.ndarray,
    cfg: VignettingConfig | None = None,
    optical_center: tuple[float, float] = (0.5, 0.5),
    *,
    out: cp.ndarray | None = None,
    center: tuple[float, float] | None = None,
    return_map: bool = False,
):
    """Apply centrally symmetric vignetting in-place on the GPU.

    The caller's input is never modified.  When ``out`` is supplied it must have the
    same shape and is filled in place; otherwise a new array is allocated.
    """

    if center is not None:
        optical_center = center
    config = cfg if cfg is not None else VignettingConfig()
    img = cp.asarray(img_rgb, dtype=cp.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"img_rgb must have shape (H, W, 3), got {img.shape}")
    if img.shape[0] < 1 or img.shape[1] < 1:
        raise ValueError("img_rgb must be non-empty")
    if not bool(config.enabled):
        result = cp.array(img, copy=True) if out is None else out
        if out is not None:
            out[...] = img
        if return_map:
            return result, cp.ones(img.shape[:2], dtype=cp.float32)
        return result

    height, width = int(img.shape[0]), int(img.shape[1])
    scalar = vignetting_map(height, width, config, optical_center)
    tint = cp.asarray(config.edge_tint_rgb, dtype=cp.float32)
    grid = make_polar_grid(height, width, optical_center)
    result = cp.empty_like(img) if out is None else out
    if result.shape != img.shape:
        raise ValueError("out must have the same shape as img_rgb")
    for channel in range(3):
        channel_tint = cp.float32(1.0) + grid.rho * grid.rho * (
            tint[channel] - cp.float32(1.0)
        )
        result[..., channel] = img[..., channel] * scalar * channel_tint
    cp.nan_to_num(result, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    cp.maximum(result, 0.0, out=result)
    if return_map:
        return result, scalar
    return result
