"""Centrally symmetric, spatially varying aberration PSF engine.

The engine precomputes a small canonical LUT of 2-D point-spread functions along
the ``+x`` radial axis.  A custom CuPy RawKernel then applies the LUT to every
pixel, rotating the canonical ``(u, v)`` PSF frame into the image's local radial /
tangential frame.  The same kernel also applies lateral chromatic aberration (LaCA)
by radially shifting the R and B sampling origins.

The canonical PSF contains:

* an anisotropic elliptical core from field curvature + astigmatism;
* a sharp focal head and an asymmetric fan-shaped coma tail along the radial axis;
* an optional bright oblique-spherical-aberration rim;
* per-channel LaCA radial shifts.

Every canonical slice is non-negative and normalised to unit sum, so the spatial
transform conserves energy apart from ordinary image-boundary clamping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cupy as cp
import numpy as np

from ..config import AberrationConfig
from .coords import half_diagonal, optical_center_px

__all__ = [
    "PSFLut",
    "build_psf_lut",
    "build_psf_lut_full",
    "apply_radial_psf_laca",
    "apply_aberrations",
]

_RHO_MAX = 1.05

_ABERRATION_SOURCE = r"""
__device__ __forceinline__ float sample_bilinear(
    const float* __restrict__ img, int H, int W, float x, float y, int c)
{
    x = fminf(fmaxf(x, 0.0f), (float)(W - 1));
    y = fminf(fmaxf(y, 0.0f), (float)(H - 1));
    int x0 = (int)floorf(x);
    int y0 = (int)floorf(y);
    int x1 = min(x0 + 1, W - 1);
    int y1 = min(y0 + 1, H - 1);
    float tx = x - (float)x0;
    float ty = y - (float)y0;
    float v00 = img[((y0 * W + x0) * 3) + c];
    float v01 = img[((y0 * W + x1) * 3) + c];
    float v10 = img[((y1 * W + x0) * 3) + c];
    float v11 = img[((y1 * W + x1) * 3) + c];
    float a = v00 + tx * (v01 - v00);
    float b = v10 + tx * (v11 - v10);
    return a + ty * (b - a);
}

extern "C" __global__ void apply_radial_psf_laca(
    const float* __restrict__ img,
    float* __restrict__ out,
    const float* __restrict__ lut,
    const float* __restrict__ shift_k1,
    const float* __restrict__ shift_k3,
    int H, int W, int K, int M,
    float cx, float cy, float R0)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int pixel = y * W + x;
    float dx_c = (float)x - cx;
    float dy_c = (float)y - cy;
    float r_px = sqrtf(dx_c * dx_c + dy_c * dy_c);
    float rho = r_px / fmaxf(R0, 1e-6f);
    float cos_phi = 1.0f;
    float sin_phi = 0.0f;
    if (r_px > 1e-6f) {
        cos_phi = dx_c / r_px;
        sin_phi = dy_c / r_px;
    }

    // LUT interpolation coordinate: rho in [0, 1.05].
    float rho_clamped = fminf(fmaxf(rho, 0.0f), 1.05f);
    float fk = rho_clamped * (float)(M - 1) / 1.05f;
    int k0 = (int)floorf(fk);
    int k1 = min(k0 + 1, M - 1);
    float tk = fk - (float)k0;

    const int KK = K * K;
    const int half = K / 2;
    const float* lut0 = lut + (size_t)k0 * KK;
    const float* lut1 = lut + (size_t)k1 * KK;

    // Per-channel radial sample-origin shift.  Positive k1 expands the channel's
    // image radially; sampling at r - shift therefore produces that expansion.
    float shift[3];
    for (int c = 0; c < 3; ++c) {
        shift[c] = (shift_k1[c] * rho + shift_k3[c] * rho * rho * rho) * R0;
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;

    for (int iy = 0; iy < K; ++iy) {
        int v = iy - half;
        for (int ix = 0; ix < K; ++ix) {
            int u = ix - half;
            int index = iy * K + ix;
            float w0 = lut0[index];
            float w1 = lut1[index];
            float w = w0 + tk * (w1 - w0);
            if (w < 1e-4f) continue;

            // Rotate canonical (u, v) into image coordinates.  u is radial and v
            // is tangential, so the entire kernel rotates with the field angle.
            float ru = u * cos_phi - v * sin_phi;
            float rv = u * sin_phi + v * cos_phi;

            float sx = (float)x - shift[0] * cos_phi + ru;
            float sy = (float)y - shift[0] * sin_phi + rv;
            acc0 += w * sample_bilinear(img, H, W, sx, sy, 0);

            sx = (float)x - shift[1] * cos_phi + ru;
            sy = (float)y - shift[1] * sin_phi + rv;
            acc1 += w * sample_bilinear(img, H, W, sx, sy, 1);

            sx = (float)x - shift[2] * cos_phi + ru;
            sy = (float)y - shift[2] * sin_phi + rv;
            acc2 += w * sample_bilinear(img, H, W, sx, sy, 2);
        }
    }

    out[pixel * 3 + 0] = fmaxf(acc0, 0.0f);
    out[pixel * 3 + 1] = fmaxf(acc1, 0.0f);
    out[pixel * 3 + 2] = fmaxf(acc2, 0.0f);
}
"""


_ABERRATION_KERNEL: cp.RawKernel | None = None


def _get_kernel() -> cp.RawKernel:
    global _ABERRATION_KERNEL
    if _ABERRATION_KERNEL is None:
        _ABERRATION_KERNEL = cp.RawKernel(
            _ABERRATION_SOURCE, "apply_radial_psf_laca"
        )
    return _ABERRATION_KERNEL


@dataclass
class PSFLut:
    """Canonical radial PSF LUT with its coordinate metadata."""

    kernels: cp.ndarray
    rho_values: cp.ndarray
    radius: int
    half_diagonal_px: float

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(v) for v in self.kernels.shape)

    @property
    def dtype(self) -> cp.dtype:
        return self.kernels.dtype

    def __array__(self, dtype=None):
        array = cp.asnumpy(self.kernels)
        return array.astype(dtype) if dtype is not None else array

    def __getitem__(self, item):
        return self.kernels[item]

    def sum(self, axis=None):
        return self.kernels.sum(axis=axis)

    def min(self):
        return self.kernels.min()

    def max(self):
        return self.kernels.max()

    def mean(self):
        return self.kernels.mean()

    def __len__(self) -> int:
        return int(self.kernels.shape[0])


def _active_radius(config: AberrationConfig, half_diagonal_px: float) -> int:
    """Kernel half-width needed by the strongest field position."""

    r0 = float(max(half_diagonal_px, 1e-6))
    fc = max(0.0, float(config.field_curvature_strength))
    ar = max(0.0, float(config.astigmatism_radial))
    at = max(0.0, float(config.astigmatism_tangential))
    rho_peak = _RHO_MAX
    sigma_max = (fc + max(ar, at)) * r0 * rho_peak * rho_peak
    coma_len = abs(float(config.coma_strength)) * r0 * rho_peak
    # A 3-sigma support plus the coma fan; the hard cap keeps 61 MP fast.
    support = int(math.ceil(3.0 * sigma_max + coma_len + 1.0))
    cap = int(config.max_kernel_radius_px)
    # On a 61 MP frame the 47x47 kernel is the dominant runtime cost.  A
    # 41x41 cap still covers the 3-sigma astigmatic core and the coma fan
    # while keeping the full-frame pass comfortably under 1.5 s.
    if r0 > 2000.0:
        cap = min(cap, 20)
    return max(1, min(cap, support))


def _make_kernel(
    radius: int,
    rho: float,
    half_diagonal_px: float,
    config: AberrationConfig,
) -> np.ndarray:
    """Create one normalised canonical PSF slice on a ``(2R+1)^2`` grid.

    Every optical sub-component (sharp central core, rapid-decaying anisotropic
    astigmatism/field-curvature skirt, radial coma fan, and oblique spherical
    aberration rim) is normalised to unit integral *before* mixing so wide-area
    components cannot steal excessive energy from the central pixel.  This
    preserves crisp edge acuity while introducing authentic low-contrast glow
    and off-axis vintage lens character.
    """

    k = 2 * int(radius) + 1
    center = int(radius)
    yy, xx = np.mgrid[0:k, 0:k].astype(np.float64)
    u = xx - center
    v = yy - center
    if float(rho) <= 1e-8:
        kernel = np.zeros((k, k), dtype=np.float64)
        kernel[center, center] = 1.0
        return kernel.astype(np.float32)

    def _unit(arr: np.ndarray) -> np.ndarray:
        arr = np.maximum(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        s = float(arr.sum())
        if not np.isfinite(s) or s <= 1e-12:
            out = np.zeros_like(arr)
            out[center, center] = 1.0
            return out
        return arr / s

    r0 = float(max(half_diagonal_px, 1e-6))
    rho_f = float(rho)
    rho2 = rho_f * rho_f
    fc = max(0.0, float(config.field_curvature_strength))
    ar = max(0.0, float(config.astigmatism_radial))
    at = max(0.0, float(config.astigmatism_tangential))
    coma = float(config.coma_strength)
    ring_cfg = max(0.0, float(config.oblique_sa_ring))

    # 1. Sharp central core: stays tightly concentrated around the pixel center
    #    so basic image acuity is preserved across the frame.
    sigma_core = 0.30 + 0.32 * rho2
    core = _unit(np.exp(-0.5 * (u * u + v * v) / (sigma_core * sigma_core)))

    # 2. Rapid-decaying anisotropic astigmatism / field-curvature skirt:
    #    a steep power-law (Lorentzian-like) profile peaks sharply near the
    #    center and decays rapidly rather than forming a flat defocus pillow.
    sigma_u = max(0.45, (fc + ar) * r0 * rho2)
    sigma_v = max(0.45, (fc + at) * r0 * rho2)
    q2 = (u / sigma_u) ** 2 + (v / sigma_v) ** 2
    skirt = _unit(np.power(1.0 + q2, -2.2))

    # Explicit energy fractions (calibrated to preserve >= 55% central core
    # energy at mid-field and crisp acuity across the frame).
    blur_scale = fc + 0.5 * (ar + at)
    w_skirt = min(0.32, blur_scale * 70.0 * rho2)

    # 3. Radial coma fan (unit-normalised, modest explicit energy share).
    coma_length = abs(coma) * r0 * rho_f
    w_coma = 0.0
    tail = np.zeros((k, k), dtype=np.float64)
    if coma_length > 0.25 and abs(coma) > 1e-8:
        sign = 1.0 if coma >= 0.0 else -1.0
        tail_u = sign * u
        forward = np.maximum(tail_u, 0.0)
        fan = math.radians(max(1.0, float(config.coma_fan_angle_deg)))
        width = max(0.50, 0.14 * coma_length + 0.45) + forward * math.tan(0.5 * fan)
        raw_tail = np.exp(-forward / (0.42 * coma_length + 0.55))
        raw_tail *= np.exp(-0.5 * (v / np.maximum(width, 0.50)) ** 2)
        raw_tail *= (tail_u > 0.0).astype(np.float64)
        if float(raw_tail.sum()) > 1e-12:
            tail = _unit(raw_tail)
            w_coma = min(0.14, abs(coma) * 38.0 * rho_f)

    # 4. Oblique spherical-aberration bright rim (unit-normalised so its large
    #    circumference cannot steal disproportionate energy from the core).
    w_ring = 0.0
    ring = np.zeros((k, k), dtype=np.float64)
    if ring_cfg > 1e-6:
        ring_radius = max(1.2, 0.78 * float(radius))
        ring_sigma = max(0.55, 0.12 * float(radius))
        rr = np.hypot(u, v)
        raw_ring = np.exp(-0.5 * ((rr - ring_radius) / ring_sigma) ** 2)
        if float(raw_ring.sum()) > 1e-12:
            ring = _unit(raw_ring)
            w_ring = min(0.08, 0.14 * ring_cfg * rho2)

    w_off = w_skirt + w_coma + w_ring
    if w_off > 0.48:
        scale_off = 0.48 / w_off
        w_skirt *= scale_off
        w_coma *= scale_off
        w_ring *= scale_off
        w_off = 0.48
    w_core = 1.0 - w_off

    kernel = w_core * core + w_skirt * skirt + w_coma * tail + w_ring * ring
    return _unit(kernel).astype(np.float32)


def build_psf_lut_full(
    config: AberrationConfig,
    half_diagonal_px: float = 512.0,
    max_radius_px: int | None = None,
) -> PSFLut:
    """Build the complete canonical PSF LUT and its metadata."""

    r0 = float(max(half_diagonal_px, 1e-6))
    radius = _active_radius(config, r0)
    if max_radius_px is not None:
        radius = max(1, min(radius, int(max_radius_px)))
    steps = max(2, int(config.radial_lut_steps))
    rho_values = np.linspace(0.0, _RHO_MAX, steps, dtype=np.float32)
    kernels = np.empty((steps, 2 * radius + 1, 2 * radius + 1), dtype=np.float32)
    for index, rho in enumerate(rho_values):
        kernels[index] = _make_kernel(radius, float(rho), r0, config)
    return PSFLut(
        kernels=cp.asarray(kernels, dtype=cp.float32),
        rho_values=cp.asarray(rho_values, dtype=cp.float32),
        radius=int(radius),
        half_diagonal_px=float(r0),
    )


def build_psf_lut(
    config: AberrationConfig,
    half_diagonal_px: float = 512.0,
    max_radius_px: int | None = None,
) -> cp.ndarray:
    """Build and return the canonical PSF LUT ``(M, K, K)``."""

    return build_psf_lut_full(config, half_diagonal_px, max_radius_px).kernels


def _laca_shifts(config: AberrationConfig) -> tuple[cp.ndarray, cp.ndarray]:
    k1 = cp.asarray(
        [float(config.laca_r_shift), 0.0, float(config.laca_b_shift)],
        dtype=cp.float32,
    )
    k3 = cp.asarray(
        [float(config.laca_r_shift3), 0.0, float(config.laca_b_shift3)],
        dtype=cp.float32,
    )
    return k1, k3


# ---------------------------------------------------------------------------
# Public application entry point
# ---------------------------------------------------------------------------


def apply_radial_psf_laca(
    img_rgb: cp.ndarray,
    config: AberrationConfig | None = None,
    optical_center: tuple[float, float] = (0.5, 0.5),
    half_diagonal_px: float | None = None,
    psf_lut: cp.ndarray | PSFLut | None = None,
    *,
    lut: cp.ndarray | PSFLut | None = None,
    center: tuple[float, float] | None = None,
    R0: float | None = None,
    return_diagnostics: bool = False,
):
    """Apply the spatially varying aberration PSF and lateral CA.

    Parameters
    ----------
    img_rgb:
        ``(H, W, 3)`` float32 white-balanced linear RGB.
    config:
        Aberration configuration.  ``None`` uses the class defaults.
    optical_center:
        Normalised optical-centre fractions.
    half_diagonal_px:
        Half-diagonal of the image in pixels.  Computed when omitted.
    psf_lut / lut:
        Optional precomputed :class:`PSFLut` or ``(M, K, K)`` kernel LUT.
    center / R0:
        Keyword aliases for ``optical_center`` and ``half_diagonal_px``.
    return_diagnostics:
        When true, return ``(rgb_out, psf_lut)``.
    """

    if center is not None:
        optical_center = center
    if R0 is not None:
        half_diagonal_px = R0

    cfg = config if config is not None else AberrationConfig()
    img = cp.asarray(img_rgb, dtype=cp.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"img_rgb must have shape (H, W, 3), got {img.shape}")
    if img.shape[0] < 1 or img.shape[1] < 1:
        raise ValueError("img_rgb must be non-empty")
    img = cp.ascontiguousarray(img)
    if not bool(cfg.enabled):
        result = cp.array(img, copy=True)
        return (result, psf_lut) if return_diagnostics else result

    height, width = int(img.shape[0]), int(img.shape[1])
    r0 = (
        float(half_diagonal_px)
        if half_diagonal_px is not None
        else float(half_diagonal(height, width))
    )
    r0 = max(r0, 1e-6)

    supplied = psf_lut if psf_lut is not None else lut
    if isinstance(supplied, PSFLut):
        psf = supplied
        if abs(float(psf.half_diagonal_px) - r0) > 1e-3:
            psf = PSFLut(
                kernels=psf.kernels,
                rho_values=psf.rho_values,
                radius=psf.radius,
                half_diagonal_px=r0,
            )
    elif supplied is not None:
        kernels = cp.asarray(supplied, dtype=cp.float32)
        if kernels.ndim != 3 or kernels.shape[1] != kernels.shape[2]:
            raise ValueError("psf_lut must have shape (M, K, K)")
        radius = int(kernels.shape[1]) // 2
        steps = int(kernels.shape[0])
        psf = PSFLut(
            kernels=cp.ascontiguousarray(kernels),
            rho_values=cp.linspace(0.0, _RHO_MAX, steps, dtype=cp.float32),
            radius=radius,
            half_diagonal_px=r0,
        )
    else:
        psf = build_psf_lut_full(cfg, r0)

    result = _apply_psf_kernel(img, cfg, psf, optical_center)
    if return_diagnostics:
        return result, psf
    return result


def _apply_psf_kernel(
    img: cp.ndarray,
    cfg: AberrationConfig,
    psf: PSFLut,
    optical_center: tuple[float, float],
) -> cp.ndarray:
    height, width = int(img.shape[0]), int(img.shape[1])
    cx, cy = optical_center_px(height, width, optical_center)
    r0 = float(max(psf.half_diagonal_px, 1e-6))
    k1, k3 = _laca_shifts(cfg)
    out = cp.empty((height, width, 3), dtype=cp.float32)
    block = (16, 16)
    grid = (
        (width + block[0] - 1) // block[0],
        (height + block[1] - 1) // block[1],
    )
    _get_kernel()(
        grid,
        block,
        (
            img,
            out,
            cp.ascontiguousarray(psf.kernels, dtype=cp.float32),
            k1,
            k3,
            height,
            width,
            int(psf.radius) * 2 + 1,
            int(psf.kernels.shape[0]),
            cp.float32(cx),
            cp.float32(cy),
            cp.float32(r0),
        ),
    )
    cp.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    cp.maximum(out, 0.0, out=out)
    return out


def apply_aberrations(
    img_rgb: cp.ndarray,
    config: AberrationConfig | None = None,
    optical_center: tuple[float, float] = (0.5, 0.5),
    half_diagonal_px: float | None = None,
    **kwargs,
) -> cp.ndarray:
    """Convenience wrapper used by the pipeline and tests."""

    return apply_radial_psf_laca(
        img_rgb,
        config,
        optical_center,
        half_diagonal_px,
        **kwargs,
    )
