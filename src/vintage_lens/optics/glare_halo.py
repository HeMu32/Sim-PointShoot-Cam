"""Multi-scale veiling glare, spherical-aberration halo, starburst and corona.

The stage is intentionally built from low-resolution pyramid operations.  A 61 MP
frame cannot afford three full-resolution complex FFTs, so each large-radius band is
evaluated at 1/2, 1/4 or 1/8 resolution and only the final combined glare field
is upsampled.  The SA halo and diffraction kernels use the same approach.

The model follows the literature notes in ``docs/references/explore-vintage-halo``:

* ISO 9358 / Talvala GSF: a three-band heavy-tailed glare spread function plus a
  uniform diffuse floor, with the total redistributed flux equal to the VGI;
* Zeiss / H07-003: a non-uniform SA PSF with a sharp core, a soft bell and a
  prominent bright outer ring, plus per-channel longitudinal CA;
* Hullin / H01-003 and H01-006: polygonal iris diffraction spikes and Fresnel
  rings;
* H01-007: a wide localized cover-glass / detector halo;
* H07-004: a thresholded, additive bloom/glare layer.

All kernels are non-negative and normalised.  The only non-conservative operation is
the final linear addition of the glare layer, which is the physical model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cupy as cp
import cupyx.scipy.ndimage as cndi

from ..config import GlareHaloConfig
from ..light_source import LightSourceField
from ..utils.fft_utils import (
    downsample_area_rgb,
    tiled_fft_convolve_rgb,
    upsample_bilinear_rgb,
)
from ..utils.vram import free_gpu_memory
from .coords import half_diagonal, optical_center_px

__all__ = [
    "GlareHaloDiagnostics",
    "apply_glare_halo",
    "build_veiling_glare_field",
    "build_sa_halo_kernel",
    "build_starburst_kernel",
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _as_rgb(img_rgb: cp.ndarray) -> cp.ndarray:
    arr = cp.asarray(img_rgb, dtype=cp.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"img_rgb must have shape (H, W, 3), got {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("img_rgb must be non-empty")
    return cp.ascontiguousarray(arr)


def _resize_rgb(
    img_rgb: cp.ndarray,
    out_h: int,
    out_w: int,
    *,
    area: bool = True,
) -> cp.ndarray:
    """Resize RGB with centre-aligned area / bilinear resampling."""

    arr = _as_rgb(img_rgb)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h == out_h and w == out_w:
        return cp.array(arr, copy=True)
    if area and h % out_h == 0 and w % out_w == 0 and h >= out_h and w >= out_w:
        scale_y, scale_x = h // out_h, w // out_w
        if scale_y == scale_x:
            return downsample_area_rgb(arr, scale_y)
        # Non-square integer ratio: block mean in two passes.
        temp = downsample_area_rgb(arr, scale_y)
        return downsample_area_rgb(temp, scale_x)
    return upsample_bilinear_rgb(arr, (int(out_h), int(out_w)))


def _resize_plane(plane: cp.ndarray, out_h: int, out_w: int) -> cp.ndarray:
    arr = cp.asarray(plane, dtype=cp.float32)
    if arr.ndim != 2:
        raise ValueError("plane must be 2-D")
    if int(arr.shape[0]) == out_h and int(arr.shape[1]) == out_w:
        return cp.array(arr, copy=True)
    out = cndi.zoom(
        arr,
        (float(out_h) / float(arr.shape[0]), float(out_w) / float(arr.shape[1])),
        order=1,
        mode="nearest",
        prefilter=False,
        grid_mode=True,
    )
    if int(out.shape[0]) < out_h or int(out.shape[1]) < out_w:
        out = cp.pad(
            out,
            (
                (0, max(0, out_h - int(out.shape[0]))),
                (0, max(0, out_w - int(out.shape[1]))),
            ),
            mode="edge",
        )
    return cp.ascontiguousarray(out[:out_h, :out_w], dtype=cp.float32)


def _blur_rgb(img_rgb: cp.ndarray, sigma: float) -> cp.ndarray:
    arr = _as_rgb(img_rgb)
    sigma_f = float(max(sigma, 1e-3))
    out = cp.empty_like(arr)
    for channel in range(3):
        out[..., channel] = cndi.gaussian_filter(
            arr[..., channel], sigma=sigma_f, mode="reflect", truncate=3.5
        )
    return out


def _normalise_kernel(kernel: cp.ndarray) -> cp.ndarray:
    arr = cp.asarray(kernel, dtype=cp.float32)
    arr = cp.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    cp.maximum(arr, 0.0, out=arr)
    total = float(cp.sum(arr))
    if not math.isfinite(total) or total <= 0.0:
        arr = cp.zeros_like(arr)
        arr[arr.shape[0] // 2, arr.shape[1] // 2] = 1.0
        return arr
    arr = arr / cp.float32(total)
    return cp.ascontiguousarray(arr, dtype=cp.float32)


def _excess_rgb(
    light_field: LightSourceField | None,
    out_h: int,
    out_w: int,
) -> cp.ndarray:
    if light_field is None:
        return cp.zeros((int(out_h), int(out_w), 3), dtype=cp.float32)
    excess = getattr(light_field, "excess_map_ds", None)
    if excess is None:
        return cp.zeros((int(out_h), int(out_w), 3), dtype=cp.float32)
    arr = cp.asarray(excess, dtype=cp.float32)
    if arr.ndim == 2:
        arr = cp.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return cp.zeros((int(out_h), int(out_w), 3), dtype=cp.float32)
    arr = cp.nan_to_num(arr, nan=0.0, neginf=0.0, posinf=0.0)
    cp.maximum(arr, 0.0, out=arr)
    return _resize_rgb(arr, out_h, out_w, area=False)


def _sample_excess_at_source(
    arr: cp.ndarray,
    x_ds: float,
    y_ds: float,
) -> cp.ndarray:
    """Bilinearly sample one 3-channel excess-map point."""

    h, w = int(arr.shape[0]), int(arr.shape[1])
    x = float(min(max(x_ds, 0.0), float(w - 1)))
    y = float(min(max(y_ds, 0.0), float(h - 1)))
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    tx = cp.float32(x - x0)
    ty = cp.float32(y - y0)
    out = cp.empty((3,), dtype=cp.float32)
    for channel in range(3):
        v00 = arr[y0, x0, channel]
        v01 = arr[y0, x1, channel]
        v10 = arr[y1, x0, channel]
        v11 = arr[y1, x1, channel]
        a = v00 + tx * (v01 - v00)
        b = v10 + tx * (v11 - v10)
        out[channel] = a + ty * (b - a)
    return out


def _excess_spatial_map(
    light_field: LightSourceField | None,
    full_h: int,
    full_w: int,
    out_h: int,
    out_w: int,
    optical_center: tuple[float, float],
    ds_star: int,
) -> cp.ndarray:
    """Build a source-localized excess map at the starburst canvas scale.

    The raw ``excess_map_ds`` is defined on the estimator's 1/8-resolution grid.
    Sampling it at the inferred source positions and re-splatting at the exact
    centre-aligned canvas coordinates preserves both its spatial localization and
    exact 90-degree rotational equivariance.  When no source list is available the
    resampled raw map is returned directly.
    """

    direct = _excess_rgb(light_field, out_h, out_w)
    if light_field is None:
        return direct
    sources = list(getattr(light_field, "sources", []) or [])
    excess = getattr(light_field, "excess_map_ds", None)
    if not sources or excess is None:
        return direct
    arr = cp.asarray(excess, dtype=cp.float32)
    if arr.ndim == 2:
        arr = cp.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return direct
    arr = cp.nan_to_num(arr, nan=0.0, neginf=0.0, posinf=0.0)
    cp.maximum(arr, 0.0, out=arr)
    field_ds = max(1.0, float(getattr(light_field, "ds_scale", 8)))
    cx, cy = optical_center_px(full_h, full_w, optical_center)
    r0 = float(max(half_diagonal(full_h, full_w), 1.0))
    yy, xx = cp.mgrid[0:int(out_h), 0:int(out_w)].astype(cp.float32)
    result = cp.zeros((int(out_h), int(out_w), 3), dtype=cp.float32)
    for source in sources:
        x_full = float(getattr(source, "x", 0.0))
        y_full = float(getattr(source, "y", 0.0))
        if abs(x_full) < 1e-9 and abs(y_full) < 1e-9:
            nx = float(getattr(source, "nx", 0.0))
            ny = float(getattr(source, "ny", 0.0))
            x_full = cx + nx * r0
            y_full = cy + ny * r0
        amp = _sample_excess_at_source(
            arr,
            x_full / field_ds - 0.5,
            y_full / field_ds - 0.5,
        )
        if float(cp.max(amp)) <= 0.0:
            peak = float(max(0.0, getattr(source, "peak_excess", 0.0)))
            color = cp.asarray(
                getattr(source, "color_rgb", (1.0, 1.0, 1.0)), dtype=cp.float32
            )
            amp = color * cp.float32(peak)
        # Exact centre-aligned full -> canvas mapping.
        x_star = (x_full + 0.5) / float(ds_star) - 0.5
        y_star = (y_full + 0.5) / float(ds_star) - 0.5
        sigma = max(1.0, float(getattr(source, "radius_px", 1.0)) / float(ds_star))
        gaussian = cp.exp(
            -0.5
            * (
                ((xx - cp.float32(x_star)) ** 2 + (yy - cp.float32(y_star)) ** 2)
                / cp.float32(sigma * sigma)
            )
        )
        result += gaussian[..., None] * amp[None, None, :]
    if float(cp.max(result)) <= 0.0:
        return direct
    return result


def _rgb_mean(img_rgb: cp.ndarray) -> cp.ndarray:
    arr = _as_rgb(img_rgb)
    return cp.mean(arr, axis=(0, 1)).astype(cp.float32)


# ---------------------------------------------------------------------------
# SA halo kernel
# ---------------------------------------------------------------------------


def build_sa_halo_kernel(
    radius_px: float,
    ring_prominence: float = 0.45,
    loca_rgb_scale: tuple[float, float, float] = (1.08, 1.0, 1.15),
) -> list[cp.ndarray]:
    """Build per-channel non-uniform SA halo kernels.

    Each kernel is a sharp Gaussian core, a broad soft bell and a bright outer
    ring near ``0.85 R``.  The three RGB channels may have slightly different
    radii (longitudinal CA).
    """

    scales = tuple(float(max(0.05, v)) for v in loca_rgb_scale)
    radius_max = max(float(radius_px) * max(scales), 1.0)
    half = max(1, int(math.ceil(2.7 * radius_max + 1.0)))
    size = 2 * half + 1
    yy, xx = cp.mgrid[0:size, 0:size].astype(cp.float32)
    u = xx - half
    v = yy - half
    r = cp.hypot(u, v)
    kernels: list[cp.ndarray] = []
    prominence = float(min(max(ring_prominence, 0.0), 1.0))
    for scale in scales:
        radius = max(1.0, float(radius_px) * scale)
        core_sigma = max(0.55, 0.045 * radius)
        bell_scale = max(0.85, 0.24 * radius)
        ring_radius = max(0.85, 0.85 * radius)
        ring_sigma = max(0.55, 0.11 * radius)
        # Normalise each component to unit energy before mixing so the sharp
        # central core retains real weight and decays rapidly around the pixel
        # rather than being overwhelmed by the wider ring/bell area.
        core = _normalise_kernel(cp.exp(-0.5 * (r / core_sigma) ** 2))
        bell = _normalise_kernel(cp.power(1.0 + (r / bell_scale) ** 2, -1.85))
        ring = _normalise_kernel(cp.exp(-0.5 * ((r - ring_radius) / ring_sigma) ** 2))
        ring_weight = 0.35 * prominence
        kernel = (1.0 - ring_weight) * (0.58 * core + 0.42 * bell)
        kernel += ring_weight * ring
        kernels.append(_normalise_kernel(kernel))
    return kernels


# ---------------------------------------------------------------------------
# Veiling glare field
# ---------------------------------------------------------------------------


def _resample_band(
    img_rgb: cp.ndarray,
    band_ds: int,
    target_ds: int,
    sigma_px: float,
) -> cp.ndarray:
    """Blur one image at ``band_ds`` and resample it to ``target_ds``."""

    band = _resize_rgb(img_rgb, max(1, int(img_rgb.shape[0]) // band_ds), max(1, int(img_rgb.shape[1]) // band_ds))
    blurred = _blur_rgb(band, sigma_px / float(band_ds))
    target_h = max(1, int(img_rgb.shape[0]) // target_ds)
    target_w = max(1, int(img_rgb.shape[1]) // target_ds)
    if band_ds == target_ds:
        return blurred
    if band_ds < target_ds and target_ds % band_ds == 0:
        out = downsample_area_rgb(blurred, target_ds // band_ds)
        if (int(out.shape[0]), int(out.shape[1])) != (target_h, target_w):
            # ``downsample_area_rgb`` uses round() for non-divisible shapes;
            # force the exact canvas used by every other band so the additive
            # combination below cannot broadcast-fail on odd frame widths.
            out = _resize_rgb(out, target_h, target_w, area=False)
        return out
    return _resize_rgb(blurred, target_h, target_w, area=False)


def build_veiling_glare_field(
    img_rgb: cp.ndarray,
    cfg: GlareHaloConfig,
    target_ds: int = 1,
    *,
    return_bands: bool = False,
):
    """Build the normalized multi-scale GSF field at ``target_ds``.

    The three bands are evaluated at their own scales (near 1/2, mid 1/4, far
    1/8 for large frames) and combined after resampling to ``target_ds``.  The
    result has unit mean for a uniform input field, so the final
    ``(1 - vgi) * img + vgi * field`` is energy conserving in the VGI sense.
    """

    img = _as_rgb(img_rgb)
    height, width = int(img.shape[0]), int(img.shape[1])
    diagonal = float(math.hypot(float(width), float(height)))
    target = int(max(1, target_ds))
    large = max(height, width) > 2560
    near_ds = 4 if large else 1
    mid_ds = 4 if max(height, width) > 1024 else 2
    far_ds = 8 if large else 4

    bands: list[cp.ndarray] = []
    for frac, ds in zip(cfg.gsf_sigma_fracs, (near_ds, mid_ds, far_ds)):
        sigma_px = max(0.25, float(frac) * diagonal)
        bands.append(_resample_band(img, ds, target, sigma_px))

    weights = cp.asarray(cfg.gsf_weights, dtype=cp.float32)
    weights = cp.maximum(weights, 0.0)
    total = float(cp.sum(weights))
    if not math.isfinite(total) or total <= 1e-8:
        weights = cp.full((3,), 1.0 / 3.0, dtype=cp.float32)
    else:
        weights = weights / cp.float32(total)

    floor_fraction = float(min(max(cfg.uniform_floor_fraction, 0.0), 1.0))
    target_h = max(1, height // target)
    target_w = max(1, width // target)
    mean = _rgb_mean(_resize_rgb(img, target_h, target_w, area=False))
    floor = cp.ones((target_h, target_w, 3), dtype=cp.float32) * mean

    field = floor * cp.float32(floor_fraction)
    for weight, band in zip(weights, bands):
        field += band * cp.float32(1.0 - floor_fraction) * weight
    cp.maximum(field, 0.0, out=field)
    if return_bands:
        return field, bands
    return field


# ---------------------------------------------------------------------------
# Starburst / micro-scatter kernel
# ---------------------------------------------------------------------------


def _angular_delta(a: cp.ndarray, b: float) -> cp.ndarray:
    d = cp.abs(a - cp.float32(b))
    return cp.minimum(d, cp.float32(2.0 * math.pi) - d)


def build_starburst_kernel(
    radius_px: float,
    blades: int = 6,
    dispersion: float = 0.12,
    rotation_deg: float = 15.0,
    micro_strength: float = 0.0,
    micro_radius_px: float | None = None,
) -> list[cp.ndarray]:
    """Build per-channel polygonal diffraction / micro-scatter kernels."""

    n_blades = int(blades)
    if n_blades < 3:
        raise ValueError("blades must be >= 3")
    n_spikes = n_blades if n_blades % 2 == 0 else 2 * n_blades
    half = max(2, int(math.ceil(float(radius_px) + 1.0)))
    size = 2 * half + 1
    yy, xx = cp.mgrid[0:size, 0:size].astype(cp.float32)
    u = xx - half
    v = yy - half
    r = cp.hypot(u, v)
    phi = cp.arctan2(v, u)
    base_rotation = math.radians(float(rotation_deg))
    micro_radius = (
        float(micro_radius_px)
        if micro_radius_px is not None
        else max(1.0, 0.72 * float(radius_px))
    )
    kernels: list[cp.ndarray] = []
    for channel in range(3):
        dispersion_offset = float(dispersion) * float(channel - 1)
        channel_radius = max(1.0, float(radius_px) * (1.0 + 0.10 * dispersion_offset))
        channel_rotation = base_rotation + 0.18 * dispersion_offset
        angular = cp.zeros_like(r)
        for index in range(n_spikes):
            angle = channel_rotation + 2.0 * math.pi * index / float(n_spikes)
            delta = _angular_delta(phi, angle)
            angular += cp.exp(-0.5 * (delta / cp.float32(0.055)) ** 2)
        radial = cp.exp(-r / max(1.0, 0.40 * channel_radius))
        core = cp.exp(-0.5 * (r / max(0.7, 0.06 * channel_radius)) ** 2)
        kernel = 0.55 * angular * radial + 0.20 * core
        if micro_strength > 0.0:
            # Deterministic four-fold micro-scatter streaks: no random state, so
            # the result is exactly rotationally equivariant on a square grid.
            micro_angular = 0.5 + 0.5 * cp.cos(4.0 * phi + 0.5 * channel)
            micro_radial = cp.exp(-r / max(1.0, 0.75 * micro_radius))
            kernel = kernel + float(micro_strength) * micro_angular * micro_radial
        kernels.append(_normalise_kernel(kernel))
    return kernels


# ---------------------------------------------------------------------------
# Diagnostic container and public entry point
# ---------------------------------------------------------------------------


@dataclass
class GlareHaloDiagnostics:
    """Low-resolution diagnostic layers from the glare/halo stage."""

    glare_only_ds: cp.ndarray
    scale: int
    sa_halo_ds: cp.ndarray | None = None
    veiling_glare_ds: cp.ndarray | None = None
    starburst_ds: cp.ndarray | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(v) for v in self.glare_only_ds.shape)

    @property
    def glare_layer_ds(self) -> cp.ndarray:
        """Alias used by pipeline diagnostics."""

        return self.glare_only_ds

    def __getitem__(self, item):
        return self.glare_only_ds[item]

    @property
    def dtype(self) -> cp.dtype:
        return self.glare_only_ds.dtype

    @property
    def ndim(self) -> int:
        return int(self.glare_only_ds.ndim)

    def __array__(self, dtype=None):
        array = cp.asnumpy(self.glare_only_ds)
        return array.astype(dtype) if dtype is not None else array

    def min(self):
        return self.glare_only_ds.min()

    def max(self):
        return self.glare_only_ds.max()

    def mean(self):
        return self.glare_only_ds.mean()

    def sum(self, axis=None):
        return self.glare_only_ds.sum(axis=axis)

    def get(self):
        return cp.asnumpy(self.glare_only_ds)

    def astype(self, dtype):
        return self.glare_only_ds.astype(dtype)

    def copy(self):
        return cp.array(self.glare_only_ds, copy=True)


def apply_glare_halo(
    img_rgb: cp.ndarray,
    cfg: GlareHaloConfig | None = None,
    light_field: LightSourceField | None = None,
    optical_center: tuple[float, float] = (0.5, 0.5),
    *,
    center: tuple[float, float] | None = None,
    light_source: LightSourceField | None = None,
    return_diagnostics: bool = False,
):
    """Apply multi-scale veiling glare, SA halo, starburst and corona.

    Returns ``rgb_out`` by default, or ``(rgb_out, diagnostics)`` when
    ``return_diagnostics`` is true.  ``diagnostics.glare_only_ds`` is the additive
    low-resolution glare layer (SA halo + veiling glare + starburst).
    """

    if center is not None:
        optical_center = center
    if light_source is not None:
        light_field = light_source

    config = cfg if cfg is not None else GlareHaloConfig()
    img = _as_rgb(img_rgb)
    if not bool(config.enabled):
        out = cp.array(img, copy=True)
        if return_diagnostics:
            diag = GlareHaloDiagnostics(
                glare_only_ds=cp.zeros((1, 1, 3), dtype=cp.float32), scale=1
            )
            return out, diag
        return out

    height, width = int(img.shape[0]), int(img.shape[1])
    diagonal = float(math.hypot(float(width), float(height)))
    r0 = float(max(half_diagonal(height, width), 1.0))
    max_dim = max(height, width)
    if max_dim <= 1024:
        diag_ds = 1
    elif max_dim <= 2560:
        diag_ds = 2
    else:
        diag_ds = 8
    diag_h = max(1, height // diag_ds)
    diag_w = max(1, width // diag_ds)

    out = cp.array(img, copy=True)
    diag_glare = cp.zeros((diag_h, diag_w, 3), dtype=cp.float32)
    sa_halo_diag: cp.ndarray | None = None

    # ------------------------------------------------------------------
    # 1. Spherical-aberration pearly halo + LoCA.
    # ------------------------------------------------------------------
    if float(config.sa_halo_strength) > 1e-6:
        r_sa_full = max(1.0, float(config.sa_halo_radius_frac) * diagonal)
        sa_ds = max(1, int(math.ceil(r_sa_full / 48.0)))
        if sa_ds > 1:
            sa_ds = 1 << int(math.ceil(math.log2(float(sa_ds))))
        sa_h = max(1, height // sa_ds)
        sa_w = max(1, width // sa_ds)
        img_sa = _resize_rgb(img, sa_h, sa_w, area=True)
        kernels = build_sa_halo_kernel(
            r_sa_full / float(sa_ds),
            float(config.sa_ring_prominence),
            tuple(config.loca_rgb_scale),
        )
        sa_blur_ds = tiled_fft_convolve_rgb(
            img_sa, kernels, tile_size=2048, pad_mode="reflect"
        )
        sa_blur = _resize_rgb(sa_blur_ds, height, width, area=False)
        strength = float(config.sa_halo_strength)
        # Energy-conserving spherical-aberration mix: the sharp image and the
        # SA-blurred image are blended with weights summing to one.  The separate
        # positive halo layer is retained only for diagnostic inspection.
        sa_halo_diag = _resize_rgb(
            cp.maximum(sa_blur - img, 0.0), diag_h, diag_w, area=True
        ) * cp.float32(strength)
        out *= cp.float32(1.0) - cp.float32(strength)
        sa_blur *= cp.float32(strength)
        out += sa_blur
        diag_glare += sa_halo_diag
        del img_sa, sa_blur_ds, sa_blur
        free_gpu_memory()

    # ------------------------------------------------------------------
    # 2. Multi-scale veiling glare GSF.
    # ------------------------------------------------------------------
    vgi = float(min(max(config.veiling_glare_vgi, 0.0), 1.0))
    glare_field: cp.ndarray | None = None
    if vgi > 1e-6:
        glare_field = build_veiling_glare_field(img, config, target_ds=diag_ds)
        tint = cp.asarray(config.veiling_glare_tint, dtype=cp.float32)
        tint = tint / cp.mean(tint)
        glare_tinted = glare_field * tint[None, None, :]
        glare_full = _resize_rgb(glare_tinted, height, width, area=False)
        out *= cp.float32(1.0) - cp.float32(vgi)
        glare_full *= cp.float32(vgi)
        out += glare_full
        diag_glare += glare_field * tint[None, None, :] * cp.float32(vgi)
        del glare_tinted, glare_full
        free_gpu_memory()

    # ------------------------------------------------------------------
    # 3. Polygonal diffraction starburst and micro-scatter corona.
    # ------------------------------------------------------------------
    starburst_layer_ds: cp.ndarray | None = None
    if float(config.starburst_strength) > 1e-6 or float(config.micro_scatter_strength) > 1e-6:
        if max_dim <= 1024:
            star_ds = 1
        elif max_dim <= 2560:
            star_ds = 2
        else:
            star_ds = 4
        star_h = max(1, height // star_ds)
        star_w = max(1, width // star_ds)
        img_star = _resize_rgb(img, star_h, star_w, area=True)
        excess_star = _excess_spatial_map(
            light_field,
            height,
            width,
            star_h,
            star_w,
            optical_center,
            star_ds,
        )
        highlight = cp.maximum(img_star - cp.float32(0.75), 0.0)
        highlight += cp.float32(config.excess_radiance_boost) * excess_star
        radius = max(1.0, float(config.starburst_radius_frac) * r0 / float(star_ds))
        kernels = build_starburst_kernel(
            radius,
            int(config.starburst_blades),
            float(config.starburst_dispersion),
            float(config.starburst_rotation_deg),
            micro_strength=float(config.micro_scatter_strength),
            micro_radius_px=float(config.micro_scatter_radius_frac) * r0 / float(star_ds),
        )
        star_layer_ds = tiled_fft_convolve_rgb(
            highlight, kernels, tile_size=2048, pad_mode="reflect"
        )
        star_scale = cp.float32(float(config.starburst_strength))
        micro_scale = cp.float32(float(config.micro_scatter_strength))
        star_layer_ds = star_layer_ds * (star_scale + micro_scale)
        star_full = _resize_rgb(star_layer_ds, height, width, area=False)
        out += star_full
        diag_glare += _resize_rgb(star_layer_ds, diag_h, diag_w, area=True)
        starburst_layer_ds = star_layer_ds
        del img_star, excess_star, highlight, star_full
        free_gpu_memory()

    cp.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    cp.maximum(out, 0.0, out=out)
    if float(cp.max(out)) > 1e12:
        out = cp.minimum(out, cp.float32(1e12))
    diag_glare = cp.nan_to_num(diag_glare, nan=0.0, posinf=0.0, neginf=0.0)
    cp.maximum(diag_glare, 0.0, out=diag_glare)

    if return_diagnostics:
        diagnostics = GlareHaloDiagnostics(
            glare_only_ds=diag_glare,
            scale=int(diag_ds),
            sa_halo_ds=sa_halo_diag,
            veiling_glare_ds=(
                glare_field * cp.asarray(config.veiling_glare_tint, dtype=cp.float32)[None, None, :]
                if glare_field is not None
                else None
            ),
            starburst_ds=starburst_layer_ds,
        )
        return out, diagnostics
    return out
