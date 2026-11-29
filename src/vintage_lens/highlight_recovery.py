"""White-balanced scene-linear highlight recovery.

Why this module exists
----------------------
A Bayer sensor saturates each colour channel at the same *camera-native* signal
level, but the white-balance gains are very different (for the project samples
``g = (2.31, 1.00, 2.00)``).  In camera-native space green therefore clips
roughly 2.3x earlier than red and 2.0x earlier than blue.  If a partially clipped
highlight is left as ``(1, 1, 1)`` and is then white balanced, it becomes
``(2.31, 1.00, 2.00)`` -- a bright magenta/pink patch.  Any optical blur or glare
that bleeds out of such a patch inherits the same magenta cast.

The fix is to do all highlight reconstruction and all subsequent optical work in
**white-balanced scene-linear camera RGB** (``rgb_wb = rgb_cam * wb_gains``).  In that
space the neutral clip ceilings are ``C_c = g_c * clip_margin`` and the correct
neutral reconstruction of a fully clipped pixel is ``Y * (1, 1, 1)`` rather than
``(C_R, C_G, C_B)``.

The recovery is a smooth, GPU-accelerated chromaticity inpainting:

1.  Unclipped, reasonably bright pixels define a relative chromaticity field
    ``u = rgb / mean(rgb)`` (neutral white is ``(1, 1, 1)``).
2.  That field is inpainted into clipped regions with multi-scale normalized
    convolution on a downsampled pyramid.  Normalized convolution only uses valid
    pixels, so clipped pixels never contaminate the estimate.
3.  Where the valid support is weak (deep inside a huge blown-out blob) the
    chromaticity is blended toward neutral, which prevents unrelated blue sky or
    green foliage from bleeding hundreds of pixels into the highlight.
4.  Partially clipped pixels are reconstructed from their still-valid channels and
    an estimated unclipped luminance.  The estimate is smoothly desaturated toward
    neutral as it approaches the largest clip ceiling, so extreme white highlights
    stay neutral while coloured mid-highlights (warm tungsten, red neon, ...) keep
    their hue.
5.  Fully clipped pixels use a neutral-weighted chromaticity and the largest clip
    ceiling, which produces a smooth, strictly non-magenta highlight core.

Everything is deliberately plane-based / channel-based and frees intermediate CuPy
buffers, so a 61 MP image stays comfortably below the 12 GB project ceiling.
"""

from __future__ import annotations

from typing import Literal

import cupy as cp
import numpy as np
import cupyx.scipy.ndimage as cndi

from .utils.vram import free_gpu_memory

__all__ = [
    "to_wb_linear",
    "from_wb_linear",
    "recover_highlights_wb",
]

HighlightMode = Literal["reconstruct_color", "clip_desaturate"]

_VALID_MODES = ("reconstruct_color", "clip_desaturate")
_EPS = 1e-6


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _as_gains(wb_gains: np.ndarray | cp.ndarray) -> cp.ndarray:
    """Return a contiguous float32 ``(3,)`` gain vector on the GPU."""

    gains = cp.asarray(wb_gains, dtype=cp.float32).reshape(-1)
    if gains.size != 3:
        raise ValueError(f"wb_gains must have 3 elements, got {gains.size}")
    if not bool(cp.isfinite(gains).all()):
        raise ValueError("wb_gains contains NaN or Inf")
    if bool((gains <= 0).any()):
        raise ValueError("wb_gains must be strictly positive")
    return cp.ascontiguousarray(gains)


def _validate_rgb(rgb: cp.ndarray, name: str) -> cp.ndarray:
    arr = cp.asarray(rgb, dtype=cp.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"{name} must have shape (H, W, 3), got {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty")
    return cp.ascontiguousarray(arr)


def _validate_args(
    rgb_wb: cp.ndarray,
    clip_mask_rgb: cp.ndarray,
    clip_margin: float,
    mode: str,
    max_radius: int,
) -> None:
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
    if not (0.0 < float(clip_margin) <= 1.0):
        raise ValueError("clip_margin must be in (0, 1]")
    if int(max_radius) < 1:
        raise ValueError("max_radius must be >= 1")
    mask = cp.asarray(clip_mask_rgb)
    if mask.shape != rgb_wb.shape:
        raise ValueError(
            "clip_mask_rgb must have the same shape as rgb_cam, got "
            f"{mask.shape} vs {rgb_wb.shape}"
        )


def _smoothstep(edge0: float, edge1: float, x: cp.ndarray) -> cp.ndarray:
    """C1-continuous smoothstep; also works when ``edge0 > edge1``."""

    t = cp.clip((x - cp.float32(edge0)) / cp.float32(edge1 - edge0), 0.0, 1.0)
    return t * t * (cp.float32(3.0) - cp.float32(2.0) * t)


def _choose_ds(max_radius: int, height: int, width: int) -> int:
    """Pick a power-of-two downsampling factor.

    The contract is ``max_radius // ds <= 64``.  ``ds = 4`` is used for the
    normal 256 px radius and ``ds = 8`` for larger radii.  Very small images fall
    back to a smaller factor so the pyramid is always well defined.
    """

    ds = 4
    if int(max_radius) > 256:
        ds = 8
    limit = max(1, min(height, width) // 2)
    while ds > 1 and ds > limit:
        ds //= 2
    return max(1, int(ds))


def _crop_shape(height: int, width: int, ds: int) -> tuple[int, int]:
    """Largest top-left crop whose dimensions are multiples of ``ds``."""

    return (height // ds) * ds, (width // ds) * ds


def _ds_mean(x: cp.ndarray, ds: int) -> cp.ndarray:
    """Area-average downsample of a 2-D or 3-D array by ``ds``."""

    height, width = int(x.shape[0]), int(x.shape[1])
    h_crop, w_crop = _crop_shape(height, width, ds)
    h_ds, w_ds = h_crop // ds, w_crop // ds
    if x.ndim == 2:
        blocks = x[:h_crop, :w_crop].reshape(h_ds, ds, w_ds, ds)
        return blocks.mean(axis=(1, 3))
    channels = int(x.shape[2])
    blocks = x[:h_crop, :w_crop].reshape(h_ds, ds, w_ds, ds, channels)
    return blocks.mean(axis=(1, 3))


def _ds_max(x: cp.ndarray, ds: int) -> cp.ndarray:
    """Max-pooling downsample of a 2-D array by ``ds``."""

    height, width = int(x.shape[0]), int(x.shape[1])
    h_crop, w_crop = _crop_shape(height, width, ds)
    h_ds, w_ds = h_crop // ds, w_crop // ds
    blocks = x[:h_crop, :w_crop].reshape(h_ds, ds, w_ds, ds)
    return blocks.max(axis=(1, 3))


def _upsample_2d(x_ds: cp.ndarray, height: int, width: int, ds: int) -> cp.ndarray:
    """Bilinear upsample of a small 2-D field to ``(height, width)``."""

    h_ds, w_ds = int(x_ds.shape[0]), int(x_ds.shape[1])
    if h_ds == 0 or w_ds == 0:
        return cp.ones((height, width), dtype=cp.float32)
    if h_ds == height and w_ds == width:
        return cp.ascontiguousarray(x_ds, dtype=cp.float32)

    up = cndi.zoom(
        x_ds.astype(cp.float32, copy=False),
        (float(height) / float(h_ds), float(width) / float(w_ds)),
        order=1,
        mode="nearest",
        prefilter=False,
        grid_mode=True,
    )
    if up.shape[0] < height or up.shape[1] < width:
        pad_y = max(0, height - int(up.shape[0]))
        pad_x = max(0, width - int(up.shape[1]))
        if pad_y or pad_x:
            up = cp.pad(up, ((0, pad_y), (0, pad_x)), mode="edge")
    return cp.ascontiguousarray(up[:height, :width], dtype=cp.float32)


def _scale_sigmas(ds: int) -> list[float]:
    """Pyramid sigmas in downsampled pixels (``[2, 8, 24]`` at ``ds = 4``)."""

    base = max(1.0, float(ds) / 4.0)
    return [max(1.0, 2.0 * base), max(2.0, 8.0 * base), max(4.0, 24.0 * base)]


def _normalized_convolution(
    u_ds: cp.ndarray,
    weight_ds: cp.ndarray,
    sigmas: list[float],
) -> tuple[cp.ndarray, list[cp.ndarray]]:
    """Multi-scale normalized convolution of a chromaticity field.

    Returns the combined chromaticity and the per-scale support maps (``den``).
    The convolution is run channel-by-channel to keep the working set tiny.
    """

    channels = int(u_ds.shape[2])
    support_maps: list[cp.ndarray] = []
    scale_fields: list[cp.ndarray] = []

    for sigma in sigmas:
        sigma_f = float(max(sigma, 1e-3))
        den = cndi.gaussian_filter(weight_ds, sigma=sigma_f, mode="nearest")
        den = cp.maximum(den, 0.0).astype(cp.float32, copy=False)
        num = cp.empty_like(u_ds)
        for c in range(channels):
            num[..., c] = cndi.gaussian_filter(
                u_ds[..., c] * weight_ds, sigma=sigma_f, mode="nearest"
            )
        field = num / (den[..., None] + _EPS)
        support_maps.append(den)
        scale_fields.append(field)
        del num

    # Coarse-to-fine combination: large scales fill the holes, fine scales
    # restore local colour wherever valid support is available.
    combined = scale_fields[-1]
    for index in range(len(scale_fields) - 2, -1, -1):
        fine = scale_fields[index]
        fine_support = support_maps[index]
        alpha = _smoothstep(0.02, 0.30, fine_support)[..., None]
        combined = combined * (cp.float32(1.0) - alpha) + fine * alpha
    return combined, support_maps


def _neutralise_chromaticity(
    field: cp.ndarray, mean_tolerance: float = 1e-6
) -> cp.ndarray:
    """Normalize a chromaticity field so its channel mean is one."""

    mean = field.mean(axis=-1, keepdims=True)
    safe = mean > cp.float32(mean_tolerance)
    out = cp.where(safe, field / (mean + _EPS), cp.float32(1.0))
    out = cp.clip(out, cp.float32(0.05), cp.float32(5.0))
    mean = out.mean(axis=-1, keepdims=True)
    out = out / (mean + _EPS)
    return out.astype(cp.float32, copy=False)


def _neutralise_chromaticity_inplace(field: cp.ndarray) -> None:
    """In-place variant used for full-resolution chromaticity arrays."""

    mean = field.mean(axis=-1, keepdims=True)
    bad = mean <= cp.float32(_EPS)
    field /= cp.maximum(mean, cp.float32(_EPS))
    if bool(bad.any()):
        field[bad[..., 0]] = cp.float32(1.0)
    cp.clip(field, cp.float32(0.05), cp.float32(5.0), out=field)
    mean = field.mean(axis=-1, keepdims=True)
    field /= mean + cp.float32(_EPS)
    del mean, bad


# ---------------------------------------------------------------------------
# Public colour-space helpers
# ---------------------------------------------------------------------------


def to_wb_linear(
    rgb_cam: cp.ndarray, wb_gains: np.ndarray | cp.ndarray
) -> cp.ndarray:
    """Convert camera-native linear RGB to white-balanced linear RGB.

    ``rgb_wb = rgb_cam * wb_gains`` (float32).
    """

    gains = _as_gains(wb_gains)
    rgb = cp.asarray(rgb_cam, dtype=cp.float32)
    return (rgb * gains).astype(cp.float32, copy=False)


def from_wb_linear(
    rgb_wb: cp.ndarray, wb_gains: np.ndarray | cp.ndarray
) -> cp.ndarray:
    """Convert white-balanced linear RGB back to camera-native linear RGB.

    ``rgb_cam = rgb_wb / wb_gains`` (float32).
    """

    gains = _as_gains(wb_gains)
    rgb = cp.asarray(rgb_wb, dtype=cp.float32)
    return (rgb / gains).astype(cp.float32, copy=False)


# ---------------------------------------------------------------------------
# Main recovery entry point
# ---------------------------------------------------------------------------


def recover_highlights_wb(
    rgb_cam: cp.ndarray,
    clip_mask_rgb: cp.ndarray,
    wb_gains: np.ndarray | cp.ndarray,
    clip_margin: float = 0.985,
    mode: str = "reconstruct_color",
    max_radius: int = 256,
) -> cp.ndarray:
    """Recover clipped highlights in white-balanced scene-linear RGB.

    Parameters
    ----------
    rgb_cam:
        ``(H, W, 3)`` float32 demosaiced camera-native linear RGB.
    clip_mask_rgb:
        ``(H, W, 3)`` bool clip mask propagated from the CFA sites.
    wb_gains:
        ``(3,)`` normalized white-balance gains (green is normally 1.0).
    clip_margin:
        Fraction of the white level that defines a clipped channel.
    mode:
        ``"reconstruct_color"`` (default) or ``"clip_desaturate"``.
    max_radius:
        Largest expected blown-out radius in full-resolution pixels.  It controls
        the downsampling factor and the neutral fallback scale.

    Returns
    -------
    cp.ndarray
        ``(H, W, 3)`` float32 white-balanced linear RGB, finite and
        non-negative.
    """

    gains = _as_gains(wb_gains)
    rgb_wb = _validate_rgb(rgb_cam, "rgb_cam")
    _validate_args(rgb_wb, clip_mask_rgb, clip_margin, mode, max_radius)

    # Camera-native input is already non-negative after demosaicing, but be
    # defensive without touching the caller's array.  The multiplication by the
    # gains creates a fresh WB array; all subsequent in-place work is done on it.
    rgb_wb = rgb_wb * gains
    cp.nan_to_num(rgb_wb, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    cp.maximum(rgb_wb, 0.0, out=rgb_wb)

    ceilings = gains * cp.float32(clip_margin)
    c_min = float(cp.min(ceilings))
    c_max = float(cp.max(ceilings))

    clip_mask = cp.asarray(clip_mask_rgb, dtype=cp.bool_)
    n_clipped = cp.zeros((int(rgb_wb.shape[0]), int(rgb_wb.shape[1])), dtype=cp.uint8)
    for c in range(3):
        channel_clip = clip_mask[..., c] | (rgb_wb[..., c] >= ceilings[c])
        n_clipped += channel_clip.astype(cp.uint8)
        del channel_clip

    if int(n_clipped.max()) == 0:
        # Fast path: no clipped channel anywhere.  Return the WB image exactly.
        del n_clipped
        free_gpu_memory()
        return rgb_wb

    if mode == "clip_desaturate":
        result = _clip_desaturate(rgb_wb, n_clipped, c_min)
        del n_clipped
        cp.nan_to_num(result, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        cp.maximum(result, 0.0, out=result)
        free_gpu_memory()
        return result

    result = _reconstruct_color(
        rgb_wb=rgb_wb,
        clip_mask=clip_mask,
        n_clipped=n_clipped,
        ceilings=ceilings,
        c_min=c_min,
        c_max=c_max,
        max_radius=int(max_radius),
    )
    del n_clipped
    cp.nan_to_num(result, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    cp.maximum(result, 0.0, out=result)
    free_gpu_memory()
    return result


# ---------------------------------------------------------------------------
# Reconstruction modes
# ---------------------------------------------------------------------------


def _clip_desaturate(
    rgb_wb: cp.ndarray, n_clipped: cp.ndarray, c_min: float
) -> cp.ndarray:
    """Clamp every clipped channel to the neutral ceiling.

    Clipping each channel independently at ``C_min`` removes the magenta
    imbalance of a fully clipped pixel (which becomes ``(C_min, C_min, C_min)``)
    while keeping a coloured highlight's still-unclipped channels intact.  No
    channel of a clipped pixel can exceed the neutral balance level.
    """

    clipped_any = (n_clipped > 0)[..., None]
    clamped = cp.minimum(rgb_wb, cp.float32(c_min))
    result = cp.where(clipped_any, clamped, rgb_wb)
    del clipped_any, clamped
    return result.astype(cp.float32, copy=False)


def _reconstruct_color(
    rgb_wb: cp.ndarray,
    clip_mask: cp.ndarray,
    n_clipped: cp.ndarray,
    ceilings: cp.ndarray,
    c_min: float,
    c_max: float,
    max_radius: int,
) -> cp.ndarray:
    height, width = int(rgb_wb.shape[0]), int(rgb_wb.shape[1])
    channels = 3
    ds = _choose_ds(max_radius, height, width)
    h_crop, w_crop = _crop_shape(height, width, ds)
    h_ds, w_ds = h_crop // ds, w_crop // ds

    # ------------------------------------------------------------------
    # 1. Build the valid chromaticity field on the downsampled grid.
    # ------------------------------------------------------------------
    mean_luma = rgb_wb.mean(axis=-1)
    valid_pixel = n_clipped == 0
    valid_pixel &= mean_luma > cp.float32(0.03)
    valid_weight = _ds_mean(valid_pixel.astype(cp.float32), ds)

    rgb_valid = cp.empty((h_ds, w_ds, channels), dtype=cp.float32)
    valid_fraction = cp.empty((h_ds, w_ds, channels), dtype=cp.float32)
    for c in range(channels):
        channel_valid = valid_pixel & (~clip_mask[..., c]) & (
            rgb_wb[..., c] < ceilings[c]
        )
        fraction = _ds_mean(channel_valid.astype(cp.float32), ds)
        weighted = _ds_mean(
            rgb_wb[..., c] * channel_valid.astype(cp.float32), ds
        )
        rgb_valid[..., c] = weighted / (fraction + _EPS)
        valid_fraction[..., c] = fraction
        del channel_valid, fraction, weighted

    luma_valid = rgb_valid.mean(axis=-1)
    safe_luma = luma_valid > cp.float32(0.03)
    u_ds = cp.where(
        safe_luma[..., None],
        rgb_valid / (luma_valid[..., None] + _EPS),
        cp.float32(0.0),
    )
    u_ds = cp.ascontiguousarray(u_ds, dtype=cp.float32)
    del luma_valid, safe_luma

    # Weight of the normalized convolution.  Only blocks with any valid pixels
    # contribute; the fraction preserves a smooth falloff at the clip boundary.
    weight_ds = cp.clip(valid_weight, 0.0, 1.0).astype(cp.float32, copy=False)
    del valid_weight, valid_pixel, mean_luma

    # ------------------------------------------------------------------
    # 2. Multi-scale normalized convolution on the downsampled pyramid.
    # ------------------------------------------------------------------
    scale_sigmas = _scale_sigmas(ds)
    u_multi, support_maps = _normalized_convolution(u_ds, weight_ds, scale_sigmas)
    u_multi = _neutralise_chromaticity(u_multi)

    # The finest-scale support is the local validity measure: it is large near
    # unclipped pixels and decays to zero deep inside huge blown-out regions.
    support = cp.clip(support_maps[0], 0.0, 1.0)
    t_support = _smoothstep(0.02, 0.25, support)[..., None]
    u_eff_ds = u_multi * t_support + (cp.float32(1.0) - t_support)
    del support_maps, support, t_support, u_multi

    # ------------------------------------------------------------------
    # 3. Estimate unclipped luminance on the downsampled grid and fade
    #    chromaticity toward neutral as the estimate approaches the largest
    #    clip ceiling.
    # ------------------------------------------------------------------
    sum_rgb = cp.zeros((h_ds, w_ds), dtype=cp.float32)
    sum_u = cp.zeros((h_ds, w_ds), dtype=cp.float32)
    for c in range(channels):
        fraction = valid_fraction[..., c]
        sum_rgb += rgb_valid[..., c] * fraction
        sum_u += u_eff_ds[..., c] * fraction
    y_hat_ds = sum_rgb / (sum_u + _EPS)
    t_luma = _smoothstep(c_min, c_max, y_hat_ds)[..., None]
    u_eff_ds = u_eff_ds * (cp.float32(1.0) - t_luma) + t_luma
    u_eff_ds = _neutralise_chromaticity(u_eff_ds)
    del (
        sum_rgb,
        sum_u,
        y_hat_ds,
        t_luma,
        valid_fraction,
        rgb_valid,
        u_ds,
        weight_ds,
    )

    # ------------------------------------------------------------------
    # 4. Upsample the chromaticity field channel-by-channel and reconstruct.
    # ------------------------------------------------------------------
    u_eff = cp.empty((height, width, channels), dtype=cp.float32)
    for c in range(channels):
        channel = _upsample_2d(u_eff_ds[..., c], h_crop, w_crop, ds)
        if h_crop < height:
            channel = cp.pad(channel, ((0, height - h_crop), (0, 0)), mode="edge")
        if w_crop < width:
            channel = cp.pad(channel, ((0, 0), (0, width - w_crop)), mode="edge")
        u_eff[..., c] = channel
        del channel
    del u_eff_ds

    full_clip = n_clipped == 3
    partial = (n_clipped > 0) & (~full_clip)

    # Partial clipping: reconstruct only clipped channels using the valid
    # channels and the local chromaticity.  Y_hat is the estimated unclipped
    # luminance.  The chromaticity fade and normalization are done in place to
    # keep the 61 MP working set small.
    if bool(partial.any()):
        sum_rgb_valid = cp.zeros((height, width), dtype=cp.float32)
        sum_u_valid = cp.zeros((height, width), dtype=cp.float32)
        for c in range(channels):
            channel_clip = clip_mask[..., c] | (
                rgb_wb[..., c] >= ceilings[c]
            )
            channel_valid = (~channel_clip) & partial
            sum_rgb_valid += cp.where(
                channel_valid, rgb_wb[..., c], cp.float32(0.0)
            )
            sum_u_valid += cp.where(
                channel_valid, u_eff[..., c], cp.float32(0.0)
            )
            del channel_clip, channel_valid
        y_hat = sum_rgb_valid / (sum_u_valid + _EPS)
        del sum_rgb_valid, sum_u_valid

        t_luma = _smoothstep(c_min, c_max, y_hat)[..., None]
        u_eff *= cp.float32(1.0) - t_luma
        u_eff += t_luma
        del t_luma
        _neutralise_chromaticity_inplace(u_eff)

        for c in range(channels):
            channel_clip = clip_mask[..., c] | (
                rgb_wb[..., c] >= ceilings[c]
            )
            channel_clip &= partial
            recon = y_hat * u_eff[..., c]
            cp.maximum(recon, rgb_wb[..., c], out=recon)
            cp.copyto(rgb_wb[..., c], recon, where=channel_clip)
            del channel_clip, recon
        del y_hat
    del partial

    # Full 3-channel clipping: neutral-weighted chromaticity and a smooth
    # monotonic highlight core.  This is the key step that prevents the raw
    # (C_R, C_G, C_B) magenta core.  The 15%/85% neutral weighting is
    # evaluated channel-by-channel so no full-resolution 3-channel temporary is
    # needed.
    if bool(full_clip.any()):
        y3 = cp.max(rgb_wb, axis=-1)
        cp.maximum(y3, cp.float32(c_max), out=y3)
        mean_u3 = u_eff.mean(axis=-1, keepdims=True)
        mean_u3 = mean_u3 * cp.float32(0.15) + cp.float32(0.85)
        for c in range(channels):
            u3_c = u_eff[..., c] * cp.float32(0.15) + cp.float32(0.85)
            u3_c /= mean_u3[..., 0] + _EPS
            core_c = y3 * u3_c
            cp.copyto(rgb_wb[..., c], core_c, where=full_clip)
            del u3_c, core_c
        del y3, mean_u3
    del full_clip, u_eff

    return rgb_wb
