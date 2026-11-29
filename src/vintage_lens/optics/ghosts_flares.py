"""Multi-path chromatic ghosts, arc flares, cover-glass halo and flare wash.

Ghosts are rendered as homothetic copies of a high-energy source canvas around
the optical centre.  For a path with axial scale ``m`` a source at ``s`` appears at
``c + m (s - c)``; negative ``m`` places the ghost on the opposite side of the
centre, positive ``m`` on the same side.  Each path is convolved with a non-uniform
iris / FrFT-ringed aperture kernel and tinted by an AR-coating colour.

The entire ghost pass runs on a compact downsampled canvas (1x for small images,
2x for medium, 4x for 61 MP), keeping the working set far below the 12 GB limit.
Arc flares and the directional wash are driven directly by the pluggable
:class:`~vintage_lens.light_source.LightSourceField` source list.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cupy as cp
import cupyx.scipy.ndimage as cndi

from ..config import ArcFlareSpec, GhostPathSpec, GhostsFlaresConfig
from ..light_source import LightSourceField
from ..utils.fft_utils import (
    downsample_area_rgb,
    fft_convolve_2d,
    upsample_bilinear_rgb,
)
from ..utils.vram import free_gpu_memory
from .caustic_flares import render_caustic_flares
from .coords import half_diagonal, optical_center_px

__all__ = [
    "GhostsFlaresDiagnostics",
    "apply_ghosts_flares",
    "apply_ghosts_and_flares",
    "build_ghost_kernel",
    "effective_ds_scale",
    "homothetic_warp",
]


# ---------------------------------------------------------------------------
# Helpers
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
    arr = _as_rgb(img_rgb)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h == out_h and w == out_w:
        return cp.array(arr, copy=True)
    if area and h % out_h == 0 and w % out_w == 0 and h >= out_h and w >= out_w:
        scale_y, scale_x = h // out_h, w // out_w
        if scale_y == scale_x:
            return downsample_area_rgb(arr, scale_y)
        return downsample_area_rgb(downsample_area_rgb(arr, scale_y), scale_x)
    return upsample_bilinear_rgb(arr, (int(out_h), int(out_w)))


def _normalise_kernel(kernel: cp.ndarray) -> cp.ndarray:
    arr = cp.asarray(kernel, dtype=cp.float32)
    arr = cp.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    cp.maximum(arr, 0.0, out=arr)
    total = float(cp.sum(arr))
    if not math.isfinite(total) or total <= 1e-12:
        arr = cp.zeros_like(arr)
        arr[arr.shape[0] // 2, arr.shape[1] // 2] = 1.0
        return arr
    return cp.ascontiguousarray(arr / cp.float32(total), dtype=cp.float32)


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
    arr = cp.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    cp.maximum(arr, 0.0, out=arr)
    return _resize_rgb(arr, out_h, out_w, area=False)


def effective_ds_scale(
    render_ds_scale: int,
    height: int,
    width: int,
) -> int:
    """Auto-cap the ghost canvas scale for small / medium frames."""

    max_dim = max(int(height), int(width))
    if max_dim <= 1024:
        cap = 1
    elif max_dim <= 2560:
        cap = 2
    else:
        cap = 4
    return max(1, min(int(render_ds_scale), int(cap)))


# ---------------------------------------------------------------------------
# Ghost aperture kernels
# ---------------------------------------------------------------------------


def _polygon_mask(
    u: cp.ndarray,
    v: cp.ndarray,
    radius: float,
    blades: int,
    rotation: float,
    softness: float,
) -> cp.ndarray:
    n = int(max(3, blades))
    phi = cp.arctan2(v, u)
    # Distance to a regular polygon: apothem / cos of the sector-local angle.
    sector = (phi - rotation + math.pi / float(n)) % (2.0 * math.pi / float(n))
    sector -= math.pi / float(n)
    r_poly = float(radius) * math.cos(math.pi / float(n)) / cp.maximum(
        cp.cos(sector), cp.float32(1e-4)
    )
    rr = cp.hypot(u, v)
    edge = r_poly - rr
    soft = max(float(softness), 1e-3)
    # Smooth logistic edge; the approximation is stable and has no infinities.
    return 1.0 / (1.0 + cp.exp(-edge / soft))


def _ring_mask(
    u: cp.ndarray,
    v: cp.ndarray,
    radius: float,
    ring_width: float,
    softness: float,
) -> cp.ndarray:
    rr = cp.hypot(u, v)
    width = max(0.35, float(ring_width) * float(radius))
    inner = max(0.0, float(radius) - 0.5 * width)
    outer = float(radius) + 0.5 * width
    soft = max(float(softness), 1e-3)
    left = 1.0 / (1.0 + cp.exp(-(rr - inner) / soft))
    right = 1.0 / (1.0 + cp.exp((rr - outer) / soft))
    return left * right


def build_ghost_kernel(
    spec: GhostPathSpec,
    radius_px: float | None = None,
    *,
    half_diagonal_px: float | None = None,
    radius_frac: float | None = None,
    channel: int = 1,
) -> cp.ndarray:
    """Build one non-uniform ghost aperture PSF.

    ``shape`` may be ``polygon``, ``ring``, ``frft_ring``, ``disc`` or
    ``soft_halo``.  The FrFT variant adds concentric diffraction rings inside
    and at the aperture rim, matching Hullin 2011's aperture-image ringing.

    ``radius_px`` is the ghost aperture radius in downsampled pixels.  When it is
    omitted, ``half_diagonal_px * spec.radius_frac`` is used.  A large positional
    radius (more than 100 px) without ``half_diagonal_px`` is interpreted as the
    full-frame half-diagonal, which is convenient for callers that only know the
    lens's field scale.
    """

    if radius_frac is not None:
        radius = float(radius_frac) * float(
            half_diagonal_px if half_diagonal_px is not None else 512.0
        )
    elif half_diagonal_px is not None:
        radius = float(spec.radius_frac) * float(half_diagonal_px)
    elif radius_px is None:
        radius = float(spec.radius_frac) * 512.0
    else:
        radius = float(radius_px)
        if radius > 100.0 and float(spec.radius_frac) < 0.2:
            radius *= float(spec.radius_frac)
    radius = float(max(radius, 1.0))
    half = max(2, int(math.ceil(1.65 * radius + 1.0)))
    size = 2 * half + 1
    yy, xx = cp.mgrid[0:size, 0:size].astype(cp.float32)
    u = xx - half
    v = yy - half
    r = cp.hypot(u, v)
    rotation = math.radians(0.0)
    softness = max(0.55, 0.055 * radius)
    shape = str(spec.shape).lower()

    if shape == "polygon":
        kernel = _polygon_mask(
            u, v, radius, int(spec.aperture_blades), rotation, softness
        )
    elif shape == "ring":
        kernel = _ring_mask(u, v, radius, float(spec.ring_width), softness)
    elif shape == "frft_ring":
        base = _polygon_mask(
            u, v, radius, int(spec.aperture_blades), rotation, softness
        )
        rim = _ring_mask(u, v, radius, float(spec.ring_width), softness)
        # Concentric Fresnel / FrFT rings inside and just outside the aperture.
        ring_count = max(0.0, float(spec.frft_rings))
        ring_phase = 2.0 * math.pi * ring_count * (r / max(radius, 1.0))
        ringing = 0.5 + 0.5 * cp.cos(ring_phase)
        kernel = base * (0.55 + 0.45 * ringing) + 0.35 * rim * ringing
    elif shape == "disc":
        soft = max(0.65, 0.10 * radius)
        kernel = 1.0 / (1.0 + cp.exp((r - radius) / soft))
    else:  # soft_halo
        core = cp.exp(-0.5 * (r / max(0.65, 0.30 * radius)) ** 2)
        halo = cp.exp(-0.5 * (r / max(0.9, 0.62 * radius)) ** 2)
        kernel = 0.35 * core + 0.65 * halo

    # Off-axis mechanical cat's-eye envelope.  It is radial, hence centrally
    # symmetric, and only reduces the outer rim.
    cats = float(min(max(spec.cats_eye_strength, 0.0), 1.0))
    if cats > 0.0:
        envelope = 1.0 - cats * cp.clip((r / max(radius, 1.0)) ** 2, 0.0, 1.0)
        kernel = kernel * envelope

    # Optional deterministic chromatic phase offset so R/G/B rims do not perfectly
    # coincide; it remains a non-negative modulation.
    if channel != 1:
        offset = 0.045 * float(channel - 1)
        kernel = kernel * (
            1.0
            + offset
            * cp.cos(4.0 * cp.arctan2(v, u) + 0.7 * r / max(radius, 1.0))
        )
        cp.maximum(kernel, 0.0, out=kernel)
    return _normalise_kernel(kernel)


# ---------------------------------------------------------------------------
# Homothetic warp
# ---------------------------------------------------------------------------


def homothetic_warp(
    plane: cp.ndarray,
    center: tuple[float, float],
    m: float,
) -> cp.ndarray:
    """Homothetic warp of a single plane around ``center``.

    Output ``p`` samples source ``c + (p - c) / m``.  The exact pixel centre is
    used, so a 90 degree rotation of the source produces the rotated ghost.
    """

    arr = cp.asarray(plane, dtype=cp.float32)
    if arr.ndim != 2:
        raise ValueError("plane must be 2-D")
    scale = float(m)
    if not math.isfinite(scale) or abs(scale) < 1e-4:
        scale = 1e-4 if scale >= 0.0 else -1e-4
    h, w = int(arr.shape[0]), int(arr.shape[1])
    cx, cy = float(center[0]), float(center[1])
    yy, xx = cp.mgrid[0:h, 0:w].astype(cp.float32)
    sx = cx + (xx - cp.float32(cx)) / cp.float32(scale)
    sy = cy + (yy - cp.float32(cy)) / cp.float32(scale)
    coords = cp.stack((sy.ravel(), sx.ravel()), axis=0)
    warped = cndi.map_coordinates(
        arr,
        coords,
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )
    return cp.ascontiguousarray(warped.reshape(h, w), dtype=cp.float32)


# ---------------------------------------------------------------------------
# Arc and wash rendering
# ---------------------------------------------------------------------------


def _source_flux_weight(source) -> float:
    """Proportional calibrated flare weight for one source.

    ``flare_strength`` is the physically calibrated ``[0, 1]`` driving weight.
    Legacy synthetic sources that predate the calibrated estimator carry the
    dataclass default ``0.0``; only those fall back to a soft linear flux
    response.  The old ``sqrt(flux / 1000)`` response is deliberately gone:
    it made weak highlights (flux ~ 10) look half as strong as the sun
    (flux ~ 15000).
    """

    flare = float(getattr(source, "flare_strength", 0.0))
    if math.isfinite(flare) and flare > 0.0:
        return float(min(1.0, max(0.0, flare)))
    flux = float(max(0.0, float(getattr(source, "estimated_flux", 0.0))))
    if not math.isfinite(flux) or flux <= 0.0:
        return 0.0
    return float(min(1.0, flux / 1000.0))


def _source_rho_phi(
    source,
    height: int,
    width: int,
    optical_center: tuple[float, float],
    full_height: int | None = None,
    full_width: int | None = None,
) -> tuple[float, float, float]:
    fh = int(full_height) if full_height is not None else int(height)
    fw = int(full_width) if full_width is not None else int(width)
    r0 = float(max(half_diagonal(fh, fw), 1.0))
    nx = float(getattr(source, "nx", 0.0))
    ny = float(getattr(source, "ny", 0.0))
    rho = float(math.hypot(nx, ny))
    if rho > 1e-9:
        return rho, float(math.atan2(ny, nx)), r0
    cx, cy = optical_center_px(fh, fw, optical_center)
    x = float(getattr(source, "x", cx))
    y = float(getattr(source, "y", cy))
    dx = x - cx
    dy = y - cy
    rho = float(math.hypot(dx, dy) / r0)
    return rho, float(math.atan2(dy, dx)), r0


def _arc_layer(
    spec: ArcFlareSpec,
    sources,
    height: int,
    width: int,
    optical_center: tuple[float, float],
    full_height: int | None = None,
    full_width: int | None = None,
) -> cp.ndarray:
    h, w = int(height), int(width)
    layer = cp.zeros((h, w, 3), dtype=cp.float32)
    yy, xx = cp.mgrid[0:h, 0:w].astype(cp.float32)
    cx, cy = optical_center_px(h, w, optical_center)
    dx = xx - cp.float32(cx)
    dy = yy - cp.float32(cy)
    r = cp.hypot(dx, dy)
    phi = cp.arctan2(dy, dx)
    for source in sources:
        rho_s, phi_s, r0 = _source_rho_phi(
            source, height, width, optical_center, full_height, full_width
        )
        if rho_s < float(spec.min_source_rho):
            continue
        ramp = float(
            min(
                1.0,
                max(
                    0.0,
                    (rho_s - float(spec.min_source_rho))
                    / max(0.05, 1.0 - float(spec.min_source_rho)),
                ),
            )
        )
        ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        flux = _source_flux_weight(source)
        if flux <= 0.0 or ramp <= 0.0:
            continue
        color = cp.asarray(getattr(source, "color_rgb", (1.0, 1.0, 1.0)), dtype=cp.float32)
        color = color / cp.maximum(cp.mean(color), cp.float32(1e-6))
        angle_center = phi_s + (math.pi if spec.opposite_side else 0.0)
        sigma_ang = max(0.02, math.radians(float(spec.angular_span_deg)) / 4.0)
        delta_ang = cp.arctan2(cp.sin(phi - angle_center), cp.cos(phi - angle_center))
        angular = cp.exp(-0.5 * (delta_ang / cp.float32(sigma_ang)) ** 2)
        base_radius = max(1.0, float(spec.radius_frac) * r0)
        sigma_rad = max(0.65, float(spec.thickness_frac) * r0)
        for channel in range(3):
            rainbow = float(spec.rainbow_dispersion) * float(channel - 1)
            radius_c = base_radius * (1.0 - 0.65 * rainbow)
            radial = cp.exp(-0.5 * ((r - cp.float32(radius_c)) / cp.float32(sigma_rad)) ** 2)
            layer[..., channel] += (
                angular
                * radial
                * cp.float32(float(spec.intensity) * flux * ramp)
                * color[channel]
                * cp.float32(float(spec.tint_rgb[channel]))
            )
    return layer


def _directional_wash(
    sources,
    height: int,
    width: int,
    optical_center: tuple[float, float],
    strength: float,
    full_height: int | None = None,
    full_width: int | None = None,
) -> cp.ndarray:
    h, w = int(height), int(width)
    layer = cp.zeros((h, w, 3), dtype=cp.float32)
    if strength <= 0.0:
        return layer
    yy, xx = cp.mgrid[0:h, 0:w].astype(cp.float32)
    cx, cy = optical_center_px(h, w, optical_center)
    dx = xx - cp.float32(cx)
    dy = yy - cp.float32(cy)
    r0 = float(max(half_diagonal(h, w), 1.0))
    for source in sources:
        rho_s, phi_s, _ = _source_rho_phi(
            source, h, w, optical_center, full_height, full_width
        )
        flux = _source_flux_weight(source)
        if flux <= 0.0:
            continue
        color = cp.asarray(getattr(source, "color_rgb", (1.0, 1.0, 1.0)), dtype=cp.float32)
        color = color / cp.maximum(cp.mean(color), cp.float32(1e-6))
        cos_p = math.cos(phi_s)
        sin_p = math.sin(phi_s)
        along = dx * cp.float32(cos_p) + dy * cp.float32(sin_p)
        perp = -dx * cp.float32(sin_p) + dy * cp.float32(cos_p)
        center_along = 0.25 * rho_s * r0
        sigma_along = max(4.0, 0.30 * r0)
        sigma_perp = max(3.0, 0.16 * r0)
        lobe = cp.exp(
            -0.5 * ((along - cp.float32(center_along)) / cp.float32(sigma_along)) ** 2
            -0.5 * (perp / cp.float32(sigma_perp)) ** 2
        )
        layer += lobe[..., None] * color[None, None, :] * cp.float32(strength * flux)
    return layer


# ---------------------------------------------------------------------------
# Diagnostic container and public entry point
# ---------------------------------------------------------------------------


@dataclass
class GhostsFlaresDiagnostics:
    """Low-resolution diagnostic layers from the ghost/flare stage."""

    flare_only_ds: cp.ndarray
    scale: int
    ghost_layer_ds: cp.ndarray | None = None
    arc_layer_ds: cp.ndarray | None = None
    cover_glass_ds: cp.ndarray | None = None
    directional_wash_ds: cp.ndarray | None = None
    caustic_layer_ds: cp.ndarray | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(v) for v in self.flare_only_ds.shape)

    @property
    def flare_layer_ds(self) -> cp.ndarray:
        """Alias for the additive low-resolution flare layer."""

        return self.flare_only_ds

    def __getitem__(self, item):
        return self.flare_only_ds[item]

    @property
    def dtype(self) -> cp.dtype:
        return self.flare_only_ds.dtype

    @property
    def ndim(self) -> int:
        return int(self.flare_only_ds.ndim)

    def __array__(self, dtype=None):
        array = cp.asnumpy(self.flare_only_ds)
        return array.astype(dtype) if dtype is not None else array

    def min(self):
        return self.flare_only_ds.min()

    def max(self):
        return self.flare_only_ds.max()

    def mean(self):
        return self.flare_only_ds.mean()

    def sum(self, axis=None):
        return self.flare_only_ds.sum(axis=axis)

    def get(self):
        return cp.asnumpy(self.flare_only_ds)

    def astype(self, dtype):
        return self.flare_only_ds.astype(dtype)

    def copy(self):
        return cp.array(self.flare_only_ds, copy=True)


def apply_ghosts_flares(
    img_rgb: cp.ndarray,
    cfg: GhostsFlaresConfig | None = None,
    light_field: LightSourceField | None = None,
    optical_center: tuple[float, float] = (0.5, 0.5),
    *,
    center: tuple[float, float] | None = None,
    light_source: LightSourceField | None = None,
    return_diagnostics: bool = False,
):
    """Apply ghosts, arc flares, cover-glass halo and directional wash.

    Returns ``rgb_out`` or ``(rgb_out, diagnostics)``.  The ghost pass runs at
    ``effective_ds_scale``; all full-resolution work is one smooth bilinear
    upsample plus the final linear addition.
    """

    if center is not None:
        optical_center = center
    if light_source is not None:
        light_field = light_source

    config = cfg if cfg is not None else GhostsFlaresConfig()
    img = _as_rgb(img_rgb)
    if not bool(config.enabled):
        out = cp.array(img, copy=True)
        if return_diagnostics:
            diag = GhostsFlaresDiagnostics(
                flare_only_ds=cp.zeros((1, 1, 3), dtype=cp.float32), scale=1
            )
            return out, diag
        return out

    height, width = int(img.shape[0]), int(img.shape[1])
    r0 = float(max(half_diagonal(height, width), 1.0))
    ds = effective_ds_scale(int(config.render_ds_scale), height, width)
    ds_h = max(1, height // ds)
    ds_w = max(1, width // ds)
    cx_ds, cy_ds = optical_center_px(ds_h, ds_w, optical_center)

    img_ds = _resize_rgb(img, ds_h, ds_w, area=True)
    excess_ds = _excess_rgb(light_field, ds_h, ds_w)
    # Gentle super-linear gating: a mildly clipped 1.0 wall / cloud no longer
    # floods the ghost paths, while a truly bright source (2.0+ plus its
    # calibrated excess map) still drives crisp optical ghosts.
    continuous = cp.maximum(
        img_ds - cp.float32(config.source_threshold), 0.0
    ) ** cp.float32(1.4)
    source_canvas = continuous + cp.float32(config.excess_weight) * excess_ds
    source_canvas = cp.nan_to_num(
        source_canvas, nan=0.0, posinf=0.0, neginf=0.0
    )
    cp.maximum(source_canvas, 0.0, out=source_canvas)

    flare_ds = cp.zeros((ds_h, ds_w, 3), dtype=cp.float32)
    ghost_layer = cp.zeros((ds_h, ds_w, 3), dtype=cp.float32)
    cover_layer = cp.zeros((ds_h, ds_w, 3), dtype=cp.float32)
    arc_layer = cp.zeros((ds_h, ds_w, 3), dtype=cp.float32)
    wash_layer = cp.zeros((ds_h, ds_w, 3), dtype=cp.float32)
    caustic_layer = cp.zeros((ds_h, ds_w, 3), dtype=cp.float32)

    yy_ds, xx_ds = cp.mgrid[0:ds_h, 0:ds_w].astype(cp.float32)
    rho_out = cp.hypot(xx_ds - cp.float32(cx_ds), yy_ds - cp.float32(cy_ds)) / cp.float32(
        max(0.5 * math.hypot(float(ds_w - 1), float(ds_h - 1)), 1.0)
    )

    # ------------------------------------------------------------------
    # 1. Multi-path homothetic ghosts.
    # ------------------------------------------------------------------
    for path in config.ghost_paths:
        radius_full = max(1.0, float(path.radius_frac) * r0)
        radius_ds = max(1.0, radius_full / float(ds))
        kernels = [
            build_ghost_kernel(path, radius_ds, channel=channel)
            for channel in range(3)
        ]
        for channel in range(3):
            m = float(path.axial_scale) * float(path.chromatic_scale_rgb[channel])
            if abs(m) < 0.25:
                m = 0.25 if m >= 0.0 else -0.25
            warped = homothetic_warp(
                source_canvas[..., channel],
                (cx_ds, cy_ds),
                m,
            )
            convolved = fft_convolve_2d(warped, kernels[channel], pad_mode="reflect")
            flux_scale = 1.0 / max(float(m) * float(m), 0.25)
            envelope = cp.exp(
                -cp.float32(float(path.field_falloff)) * rho_out * rho_out
            )
            envelope *= cp.clip(
                1.0 - cp.float32(float(path.cats_eye_strength)) * rho_out * rho_out,
                0.0,
                1.0,
            )
            tint = float(path.tint_rgb[channel])
            contribution = (
                convolved
                * envelope
                * cp.float32(float(path.intensity) * tint * flux_scale)
            )
            ghost_layer[..., channel] += contribution
            del warped, convolved, contribution
        del kernels
        free_gpu_memory()

    # ------------------------------------------------------------------
    # 2. Cover-glass wide localized halo.
    # ------------------------------------------------------------------
    if float(config.cover_glass_halo_strength) > 1e-6:
        radius = max(2.0, float(config.cover_glass_halo_radius_frac) * r0 / float(ds))
        half = max(2, int(math.ceil(1.8 * radius + 1.0)))
        size = 2 * half + 1
        yy, xx = cp.mgrid[0:size, 0:size].astype(cp.float32)
        rr = cp.hypot(xx - half, yy - half)
        profile = cp.exp(-0.5 * (rr / max(1.0, 0.55 * radius)) ** 2)
        profile += 0.45 * cp.exp(-0.5 * (rr / max(1.0, 0.22 * radius)) ** 2)
        kernel = _normalise_kernel(profile)
        cover = cp.empty_like(source_canvas)
        for channel in range(3):
            cover[..., channel] = fft_convolve_2d(
                source_canvas[..., channel], kernel, pad_mode="reflect"
            )
        cover_layer = cover * cp.float32(float(config.cover_glass_halo_strength))
        del cover
        free_gpu_memory()

    # ------------------------------------------------------------------
    # 3. Source-driven arc / crescent flares and directional wash.
    # ------------------------------------------------------------------
    sources = list(getattr(light_field, "sources", []) or [])
    if sources:
        for spec in config.arc_flares:
            if not bool(spec.enabled):
                continue
            arc_layer += _arc_layer(
                spec, sources, ds_h, ds_w, optical_center, height, width
            )
        wash_layer = _directional_wash(
            sources,
            ds_h,
            ds_w,
            optical_center,
            float(config.directional_wash_strength),
            height,
            width,
        )

    # ------------------------------------------------------------------
    # 4. Off-axis caustic rainbow flares (continuous 9-wavelength
    #    dispersion, strictly rotationally equivariant, no starburst).
    # ------------------------------------------------------------------
    if bool(config.caustic_flares.enabled) and sources:
        caustic_layer = render_caustic_flares(
            light_field,
            ds_h,
            ds_w,
            config.caustic_flares,
            optical_center,
            full_height=height,
            full_width=width,
            sources=sources,
        )

    flare_ds = (
        ghost_layer + cover_layer + arc_layer + wash_layer + caustic_layer
    )
    flare_ds = cp.nan_to_num(flare_ds, nan=0.0, posinf=0.0, neginf=0.0)
    cp.maximum(flare_ds, 0.0, out=flare_ds)
    cp.maximum(ghost_layer, 0.0, out=ghost_layer)
    cp.maximum(cover_layer, 0.0, out=cover_layer)
    cp.maximum(arc_layer, 0.0, out=arc_layer)
    cp.maximum(wash_layer, 0.0, out=wash_layer)
    cp.maximum(caustic_layer, 0.0, out=caustic_layer)
    if float(cp.max(flare_ds)) > 1e12:
        flare_ds = cp.minimum(flare_ds, cp.float32(1e12))

    flare_full = _resize_rgb(flare_ds, height, width, area=False)
    out = img + flare_full
    cp.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    cp.maximum(out, 0.0, out=out)

    if return_diagnostics:
        diagnostics = GhostsFlaresDiagnostics(
            flare_only_ds=flare_ds,
            scale=int(ds),
            ghost_layer_ds=ghost_layer,
            arc_layer_ds=arc_layer + wash_layer,
            cover_glass_ds=cover_layer,
            directional_wash_ds=wash_layer,
            caustic_layer_ds=caustic_layer,
        )
        return out, diagnostics
    return out


def apply_ghosts_and_flares(
    img_rgb: cp.ndarray,
    cfg: GhostsFlaresConfig | None = None,
    light_field: LightSourceField | None = None,
    optical_center: tuple[float, float] = (0.5, 0.5),
    **kwargs,
):
    """Alias for :func:`apply_ghosts_flares`."""

    return apply_ghosts_flares(
        img_rgb, cfg, light_field, optical_center, **kwargs
    )
