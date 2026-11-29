"""GPU demosaicing backends.

The default backend is a CuPy implementation of Ratio Corrected Demosaicing (RCD),
the modern directional Bayer demosaicer used by RawTherapee/darktable.  It follows
Luis Sanz Rodríguez's RCD 2.3 formulation: directional vertical/horizontal
discrimination, ratio-corrected green interpolation, diagonal P/Q discrimination,
and colour-difference red/blue interpolation.

The implementation is deliberately plane-based (float32, one full-resolution plane per
intermediate) and frees each intermediate as soon as it is no longer needed, keeping
61 MP peak GPU memory well below the 12 GB project ceiling.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import cupy as cp

_PAD = 8

_RCD_SOURCE = r"""
__device__ __forceinline__ int cfa_color(
    int y, int x, int p0, int p1, int p2, int p3)
{
    int i = ((y & 1) << 1) | (x & 1);
    return i == 0 ? p0 : (i == 1 ? p1 : (i == 2 ? p2 : p3));
}

__device__ __forceinline__ float vhpf(
    const float* __restrict__ c, int y, int x, int W)
{
    int i = y * W + x;
    return (c[i - 3 * W] - c[i - W] - c[i + W] + c[i + 3 * W])
         - 3.0f * (c[i - 2 * W] + c[i + 2 * W])
         + 6.0f * c[i];
}

__device__ __forceinline__ float hhpf(
    const float* __restrict__ c, int y, int x, int W)
{
    int i = y * W + x;
    return (c[i - 3] - c[i - 1] - c[i + 1] + c[i + 3])
         - 3.0f * (c[i - 2] + c[i + 2])
         + 6.0f * c[i];
}

__device__ __forceinline__ float pcd_hpf(
    const float* __restrict__ c, int y, int x, int W)
{
    int i = y * W + x;
    return (c[i - 3 * W - 3] - c[i - W - 1] - c[i + W + 1] + c[i + 3 * W + 3])
         - 3.0f * (c[i - 2 * W - 2] + c[i + 2 * W + 2])
         + 6.0f * c[i];
}

__device__ __forceinline__ float qcd_hpf(
    const float* __restrict__ c, int y, int x, int W)
{
    int i = y * W + x;
    return (c[i - 3 * W + 3] - c[i - W + 1] - c[i + W - 1] + c[i + 3 * W - 3])
         - 3.0f * (c[i - 2 * W + 2] + c[i + 2 * W - 2])
         + 6.0f * c[i];
}

extern "C" __global__ void rcd_vh_dir(
    const float* __restrict__ cfa, float* __restrict__ vh,
    int H, int W, int p0, int p1, int p2, int p3)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int i = y * W + x;
    if (x < 4 || x >= W - 4 || y < 4 || y >= H - 4) {
        vh[i] = 0.5f;
        return;
    }
    float v0 = vhpf(cfa, y - 1, x, W);
    float v1 = vhpf(cfa, y, x, W);
    float v2 = vhpf(cfa, y + 1, x, W);
    float h0 = hhpf(cfa, y, x - 1, W);
    float h1 = hhpf(cfa, y, x, W);
    float h2 = hhpf(cfa, y, x + 1, W);
    float v = fmaxf(v0 * v0 + v1 * v1 + v2 * v2, 1e-10f);
    float h = fmaxf(h0 * h0 + h1 * h1 + h2 * h2, 1e-10f);
    vh[i] = v / (v + h);
}

extern "C" __global__ void rcd_lpf(
    const float* __restrict__ cfa, float* __restrict__ lpf,
    int H, int W, int p0, int p1, int p2, int p3)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    if (cfa_color(y, x, p0, p1, p2, p3) == 1) return;
    if (x < 2 || x >= W - 2 || y < 2 || y >= H - 2) return;
    int i = y * W + x;
    lpf[i] = 0.25f * cfa[i]
           + 0.125f * (cfa[i - W] + cfa[i + W] + cfa[i - 1] + cfa[i + 1])
           + 0.0625f * (cfa[i - W - 1] + cfa[i - W + 1]
                       + cfa[i + W - 1] + cfa[i + W + 1]);
}

extern "C" __global__ void rcd_green(
    const float* __restrict__ cfa, const float* __restrict__ lpf,
    const float* __restrict__ vh, float* __restrict__ green,
    int H, int W, int p0, int p1, int p2, int p3)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    if (cfa_color(y, x, p0, p1, p2, p3) == 1) return;
    if (x < 4 || x >= W - 4 || y < 4 || y >= H - 4) return;
    int i = y * W + x;

    float vh_c = vh[i];
    float vh_n = 0.25f * (vh[i - W - 1] + vh[i - W + 1]
                         + vh[i + W - 1] + vh[i + W + 1]);
    float vh_disc = fabsf(0.5f - vh_c) < fabsf(0.5f - vh_n) ? vh_n : vh_c;

    float n_grad = 1e-5f + fabsf(cfa[i - W] - cfa[i + W])
                 + fabsf(cfa[i] - cfa[i - 2 * W])
                 + fabsf(cfa[i - W] - cfa[i - 3 * W])
                 + fabsf(cfa[i - 2 * W] - cfa[i - 4 * W]);
    float s_grad = 1e-5f + fabsf(cfa[i + W] - cfa[i - W])
                 + fabsf(cfa[i] - cfa[i + 2 * W])
                 + fabsf(cfa[i + W] - cfa[i + 3 * W])
                 + fabsf(cfa[i + 2 * W] - cfa[i + 4 * W]);
    float w_grad = 1e-5f + fabsf(cfa[i - 1] - cfa[i + 1])
                 + fabsf(cfa[i] - cfa[i - 2])
                 + fabsf(cfa[i - 1] - cfa[i - 3])
                 + fabsf(cfa[i - 2] - cfa[i - 4]);
    float e_grad = 1e-5f + fabsf(cfa[i + 1] - cfa[i - 1])
                 + fabsf(cfa[i] - cfa[i + 2])
                 + fabsf(cfa[i + 1] - cfa[i + 3])
                 + fabsf(cfa[i + 2] - cfa[i + 4]);

    float lpfi = lpf[i];
    float n_est = cfa[i - W] * (1.0f + (lpfi - lpf[i - 2 * W])
                               / (1e-5f + lpfi + lpf[i - 2 * W]));
    float s_est = cfa[i + W] * (1.0f + (lpfi - lpf[i + 2 * W])
                               / (1e-5f + lpfi + lpf[i + 2 * W]));
    float w_est = cfa[i - 1] * (1.0f + (lpfi - lpf[i - 2])
                               / (1e-5f + lpfi + lpf[i - 2]));
    float e_est = cfa[i + 1] * (1.0f + (lpfi - lpf[i + 2])
                               / (1e-5f + lpfi + lpf[i + 2]));

    float v_est = (s_grad * n_est + n_grad * s_est) / (n_grad + s_grad);
    float h_est = (w_grad * e_est + e_grad * w_est) / (e_grad + w_grad);
    green[i] = fmaxf(vh_disc * h_est + (1.0f - vh_disc) * v_est, 0.0f);
}

extern "C" __global__ void rcd_pq_dir(
    const float* __restrict__ cfa, float* __restrict__ pq,
    int H, int W, int p0, int p1, int p2, int p3)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int i = y * W + x;
    if (cfa_color(y, x, p0, p1, p2, p3) == 1) {
        pq[i] = 0.5f;
        return;
    }
    if (x < 4 || x >= W - 4 || y < 4 || y >= H - 4) {
        pq[i] = 0.5f;
        return;
    }
    float pv0 = pcd_hpf(cfa, y - 1, x - 1, W);
    float pv1 = pcd_hpf(cfa, y, x, W);
    float pv2 = pcd_hpf(cfa, y + 1, x + 1, W);
    float qv0 = qcd_hpf(cfa, y - 1, x + 1, W);
    float qv1 = qcd_hpf(cfa, y, x, W);
    float qv2 = qcd_hpf(cfa, y + 1, x - 1, W);
    float p = fmaxf(pv0 * pv0 + pv1 * pv1 + pv2 * pv2, 1e-10f);
    float q = fmaxf(qv0 * qv0 + qv1 * qv1 + qv2 * qv2, 1e-10f);
    pq[i] = p / (p + q);
}

extern "C" __global__ void rcd_rb(
    const float* __restrict__ cfa, const float* __restrict__ green,
    const float* __restrict__ pq, float* __restrict__ r,
    float* __restrict__ b, int H, int W, int p0, int p1, int p2, int p3)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int own = cfa_color(y, x, p0, p1, p2, p3);
    if (own == 1) return;
    if (x < 4 || x >= W - 4 || y < 4 || y >= H - 4) return;
    int i = y * W + x;
    int c = 2 - own;
    float* __restrict__ out = (c == 0) ? r : b;
    const float* __restrict__ plane = out;

    float pq_c = pq[i];
    float pq_n = 0.25f * (pq[i - W - 1] + pq[i - W + 1]
                          + pq[i + W - 1] + pq[i + W + 1]);
    float pq_disc = fabsf(0.5f - pq_c) < fabsf(0.5f - pq_n) ? pq_n : pq_c;

    float nw_grad = 1e-5f + fabsf(plane[i - W - 1] - plane[i + W + 1])
                  + fabsf(plane[i - W - 1] - plane[i - 3 * W - 3])
                  + fabsf(green[i] - green[i - 2 * W - 2]);
    float ne_grad = 1e-5f + fabsf(plane[i - W + 1] - plane[i + W - 1])
                  + fabsf(plane[i - W + 1] - plane[i - 3 * W + 3])
                  + fabsf(green[i] - green[i - 2 * W + 2]);
    float sw_grad = 1e-5f + fabsf(plane[i + W - 1] - plane[i - W + 1])
                  + fabsf(plane[i + W - 1] - plane[i + 3 * W - 3])
                  + fabsf(green[i] - green[i + 2 * W - 2]);
    float se_grad = 1e-5f + fabsf(plane[i + W + 1] - plane[i - W - 1])
                  + fabsf(plane[i + W + 1] - plane[i + 3 * W + 3])
                  + fabsf(green[i] - green[i + 2 * W + 2]);

    float nw_est = plane[i - W - 1] - green[i - W - 1];
    float ne_est = plane[i - W + 1] - green[i - W + 1];
    float sw_est = plane[i + W - 1] - green[i + W - 1];
    float se_est = plane[i + W + 1] - green[i + W + 1];

    float p_est = (nw_grad * se_est + se_grad * nw_est) / (nw_grad + se_grad);
    float q_est = (ne_grad * sw_est + sw_grad * ne_est) / (ne_grad + sw_grad);
    out[i] = fmaxf(green[i] + (1.0f - pq_disc) * p_est + pq_disc * q_est, 0.0f);
}

extern "C" __global__ void rcd_rb_at_green(
    const float* __restrict__ cfa, const float* __restrict__ green,
    const float* __restrict__ vh, float* __restrict__ r,
    float* __restrict__ b, int H, int W, int p0, int p1, int p2, int p3)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    if (cfa_color(y, x, p0, p1, p2, p3) != 1) return;
    if (x < 4 || x >= W - 4 || y < 4 || y >= H - 4) return;
    int i = y * W + x;

    float vh_c = vh[i];
    float vh_n = 0.25f * (vh[i - W - 1] + vh[i - W + 1]
                          + vh[i + W - 1] + vh[i + W + 1]);
    float vh_disc = fabsf(0.5f - vh_c) < fabsf(0.5f - vh_n) ? vh_n : vh_c;
    float g = green[i];

    for (int c = 0; c <= 2; c += 2) {
        const float* __restrict__ plane = (c == 0) ? r : b;
        float n_grad = 1e-5f + fabsf(g - green[i - 2 * W])
                     + fabsf(plane[i - W] - plane[i + W])
                     + fabsf(plane[i - W] - plane[i - 3 * W]);
        float s_grad = 1e-5f + fabsf(g - green[i + 2 * W])
                     + fabsf(plane[i + W] - plane[i - W])
                     + fabsf(plane[i + W] - plane[i + 3 * W]);
        float w_grad = 1e-5f + fabsf(g - green[i - 2])
                     + fabsf(plane[i - 1] - plane[i + 1])
                     + fabsf(plane[i - 1] - plane[i - 3]);
        float e_grad = 1e-5f + fabsf(g - green[i + 2])
                     + fabsf(plane[i + 1] - plane[i - 1])
                     + fabsf(plane[i + 1] - plane[i + 3]);

        float n_est = plane[i - W] - green[i - W];
        float s_est = plane[i + W] - green[i + W];
        float w_est = plane[i - 1] - green[i - 1];
        float e_est = plane[i + 1] - green[i + 1];

        float v_est = (n_grad * s_est + s_grad * n_est) / (n_grad + s_grad);
        float h_est = (e_grad * w_est + w_grad * e_est) / (e_grad + w_grad);
        float* __restrict__ out = (c == 0) ? r : b;
        out[i] = fmaxf(g + (1.0f - vh_disc) * v_est + vh_disc * h_est, 0.0f);
    }
}

extern "C" __global__ void rcd_clip_mask_rgb(
    const unsigned char* __restrict__ clip_cfa,
    unsigned char* __restrict__ clip_rgb,
    int H, int W, int p0, int p1, int p2, int p3)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    unsigned char m0 = 0, m1 = 0, m2 = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        int yy = y + dy;
        if (yy < 0 || yy >= H) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            int xx = x + dx;
            if (xx < 0 || xx >= W) continue;
            if (!clip_cfa[yy * W + xx]) continue;
            int c = cfa_color(yy, xx, p0, p1, p2, p3);
            if (c == 0) m0 = 1;
            else if (c == 1) m1 = 1;
            else m2 = 1;
        }
    }
    int j = (y * W + x) * 3;
    clip_rgb[j] = m0;
    clip_rgb[j + 1] = m1;
    clip_rgb[j + 2] = m2;
}
"""

_BILINEAR_SOURCE = r"""
__device__ __forceinline__ int cfa_color(
    int y, int x, int p0, int p1, int p2, int p3)
{
    int i = ((y & 1) << 1) | (x & 1);
    return i == 0 ? p0 : (i == 1 ? p1 : (i == 2 ? p2 : p3));
}

extern "C" __global__ void bilinear(
    const float* __restrict__ cfa, float* __restrict__ out,
    int H, int W, int p0, int p1, int p2, int p3)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int i = y * W + x;
    int own = cfa_color(y, x, p0, p1, p2, p3);
    int j = i * 3;
    float c = cfa[i];
    out[j] = c; out[j + 1] = c; out[j + 2] = c;

    if (x < 1 || x >= W - 1 || y < 1 || y >= H - 1) return;

    if (own != 1) {
        out[j + 1] = 0.25f * (cfa[i - W] + cfa[i + W] + cfa[i - 1] + cfa[i + 1]);
        int oc = 2 - own;
        out[j + oc] = 0.25f * (cfa[i - W - 1] + cfa[i - W + 1]
                              + cfa[i + W - 1] + cfa[i + W + 1]);
    } else {
        int hc = cfa_color(y, x - 1, p0, p1, p2, p3);
        int vc = cfa_color(y - 1, x, p0, p1, p2, p3);
        out[j + hc] = 0.5f * (cfa[i - 1] + cfa[i + 1]);
        out[j + vc] = 0.5f * (cfa[i - W] + cfa[i + W]);
    }
}
"""


@runtime_checkable
class BaseDemosaicer(Protocol):
    """Common interface for all demosaic backends."""

    def demosaic(
        self,
        raw_bayer: cp.ndarray,
        cfa_pattern: tuple[int, int, int, int],
        clip_mask_cfa: cp.ndarray | None = None,
    ) -> tuple[cp.ndarray, cp.ndarray]:
        """Return ``(rgb, clip_mask_rgb)`` on the GPU."""


def _validate_pattern(cfa_pattern: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    pattern = tuple(int(v) for v in cfa_pattern)
    if len(pattern) != 4 or any(v not in (0, 1, 2) for v in pattern):
        raise ValueError(f"invalid Bayer CFA pattern: {cfa_pattern!r}")
    return pattern  # type: ignore[return-value]


def _validate_input(
    raw_bayer: cp.ndarray, cfa_pattern: tuple[int, int, int, int]
) -> tuple[cp.ndarray, tuple[int, int, int, int]]:
    pattern = _validate_pattern(cfa_pattern)
    raw = cp.asarray(raw_bayer, dtype=cp.float32)
    if raw.ndim != 2:
        raise ValueError(f"raw_bayer must be 2-D, got shape {raw.shape}")
    if raw.shape[0] < 16 or raw.shape[1] < 16:
        raise ValueError("raw_bayer must be at least 16x16")
    if not bool(cp.isfinite(raw).all()):
        raise ValueError("raw_bayer contains NaN or Inf")
    return cp.ascontiguousarray(raw), pattern


def _grid(shape: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    block = (16, 16)
    rows, cols = shape
    return (
        (cols + block[0] - 1) // block[0],
        (rows + block[1] - 1) // block[1],
    ), block


class RcdCupyDemosaicer:
    """CuPy RCD demosaicer with a compact plane-based pipeline."""

    _kernels: tuple[cp.RawKernel, ...] | None = None

    @classmethod
    def _get_kernels(cls) -> tuple[cp.RawKernel, ...]:
        if cls._kernels is None:
            names = (
                "rcd_vh_dir",
                "rcd_lpf",
                "rcd_green",
                "rcd_pq_dir",
                "rcd_rb",
                "rcd_rb_at_green",
                "rcd_clip_mask_rgb",
            )
            cls._kernels = tuple(cp.RawKernel(_RCD_SOURCE, name) for name in names)
        return cls._kernels

    def demosaic(
        self,
        raw_bayer: cp.ndarray,
        cfa_pattern: tuple[int, int, int, int],
        clip_mask_cfa: cp.ndarray | None = None,
    ) -> tuple[cp.ndarray, cp.ndarray]:
        raw, pattern = _validate_input(raw_bayer, cfa_pattern)
        H, W = int(raw.shape[0]), int(raw.shape[1])
        p0, p1, p2, p3 = pattern

        if clip_mask_cfa is None:
            clip_cfa = cp.zeros((H, W), dtype=cp.bool_)
        else:
            clip_cfa = cp.asarray(clip_mask_cfa, dtype=cp.bool_)
            if clip_cfa.shape != (H, W):
                raise ValueError(
                    f"clip_mask_cfa must have shape {(H, W)}, got {clip_cfa.shape}"
                )

        cfa = cp.pad(raw, ((_PAD, _PAD), (_PAD, _PAD)), mode="edge")
        cfa = cp.ascontiguousarray(cfa, dtype=cp.float32)
        Hp, Wp = int(cfa.shape[0]), int(cfa.shape[1])
        del raw

        vh = cp.empty((Hp, Wp), dtype=cp.float32)
        lpf = cp.empty((Hp, Wp), dtype=cp.float32)
        pq = cp.full((Hp, Wp), 0.5, dtype=cp.float32)
        green = cp.array(cfa, copy=True)
        red = cp.array(cfa, copy=True)
        blue = cp.array(cfa, copy=True)

        grid, block = _grid((Hp, Wp))
        kernels = self._get_kernels()

        kernels[0](grid, block, (cfa, vh, Hp, Wp, p0, p1, p2, p3))
        kernels[1](grid, block, (cfa, lpf, Hp, Wp, p0, p1, p2, p3))
        kernels[2](grid, block, (cfa, lpf, vh, green, Hp, Wp, p0, p1, p2, p3))
        del lpf
        kernels[3](grid, block, (cfa, pq, Hp, Wp, p0, p1, p2, p3))
        kernels[4](grid, block, (cfa, green, pq, red, blue, Hp, Wp, p0, p1, p2, p3))
        kernels[5](grid, block, (cfa, green, vh, red, blue, Hp, Wp, p0, p1, p2, p3))
        del cfa, vh, pq
        cp.get_default_memory_pool().free_all_blocks()

        clip_rgb = cp.empty((H, W, 3), dtype=cp.bool_)
        kernels[6](grid, block, (clip_cfa, clip_rgb, H, W, p0, p1, p2, p3))

        rgb = cp.empty((H, W, 3), dtype=cp.float32)
        rgb[..., 0] = red[_PAD : _PAD + H, _PAD : _PAD + W]
        rgb[..., 1] = green[_PAD : _PAD + H, _PAD : _PAD + W]
        rgb[..., 2] = blue[_PAD : _PAD + H, _PAD : _PAD + W]
        del red, green, blue
        cp.get_default_memory_pool().free_all_blocks()
        return rgb, clip_rgb


class BilinearCupyDemosaicer:
    """Fast reference bilinear demosaicer (useful for tests/fallbacks)."""

    _kernel: cp.RawKernel | None = None

    @classmethod
    def _get_kernel(cls) -> cp.RawKernel:
        if cls._kernel is None:
            cls._kernel = cp.RawKernel(_BILINEAR_SOURCE, "bilinear")
        return cls._kernel

    def demosaic(
        self,
        raw_bayer: cp.ndarray,
        cfa_pattern: tuple[int, int, int, int],
        clip_mask_cfa: cp.ndarray | None = None,
    ) -> tuple[cp.ndarray, cp.ndarray]:
        raw, pattern = _validate_input(raw_bayer, cfa_pattern)
        H, W = int(raw.shape[0]), int(raw.shape[1])
        p0, p1, p2, p3 = pattern
        out = cp.empty((H, W, 3), dtype=cp.float32)
        grid, block = _grid((H, W))
        self._get_kernel()(grid, block, (raw, out, H, W, p0, p1, p2, p3))

        if clip_mask_cfa is None:
            clip_cfa = cp.zeros((H, W), dtype=cp.bool_)
        else:
            clip_cfa = cp.asarray(clip_mask_cfa, dtype=cp.bool_)
            if clip_cfa.shape != (H, W):
                raise ValueError(
                    f"clip_mask_cfa must have shape {(H, W)}, got {clip_cfa.shape}"
                )
        clip_rgb = cp.empty((H, W, 3), dtype=cp.bool_)
        RcdCupyDemosaicer._get_kernels()[6](
            grid, block, (clip_cfa, clip_rgb, H, W, p0, p1, p2, p3)
        )
        return out, clip_rgb


class RawpyDemosaicer:
    """Optional rawpy adapter.

    rawpy is not part of the project environment.  Importing this adapter without
    rawpy raises a helpful :class:`ImportError` rather than a bare ModuleNotFound.
    """

    def __init__(self) -> None:
        try:
            import rawpy  # noqa: F401
        except ImportError as exc:  # pragma: no cover - environment-specific
            raise ImportError(
                "RawpyDemosaicer requires the optional 'rawpy' package. "
                "Install rawpy or use backend='rcd_cupy' / 'bilinear_cupy'."
            ) from exc
        self._rawpy = rawpy

    def demosaic(
        self,
        raw_bayer: cp.ndarray,
        cfa_pattern: tuple[int, int, int, int],
        clip_mask_cfa: cp.ndarray | None = None,
    ) -> tuple[cp.ndarray, cp.ndarray]:
        raise NotImplementedError(
            "RawpyDemosaicer works on DNG files, not in-memory Bayer arrays. "
            "Use rawpy.imread(path).postprocess(...) directly."
        )


_BACKENDS = {
    "rcd_cupy": RcdCupyDemosaicer,
    "bilinear_cupy": BilinearCupyDemosaicer,
}


def demosaic_bayer(
    raw_bayer: cp.ndarray,
    cfa_pattern: tuple[int, int, int, int],
    clip_mask_cfa: cp.ndarray | None = None,
    backend: str = "rcd_cupy",
) -> tuple[cp.ndarray, cp.ndarray]:
    """Demosaic a normalized float32 Bayer plane on the GPU.

    Parameters
    ----------
    raw_bayer:
        ``(H, W)`` float32 CuPy array in ``[0, 1]``.
    cfa_pattern:
        Row-major 2x2 RGB indices, e.g. ``(0, 1, 1, 2)`` for RGGB.
    clip_mask_cfa:
        Optional ``(H, W)`` bool array at CFA sites.
    backend:
        ``"rcd_cupy"`` (default) or ``"bilinear_cupy"``.
    """

    key = str(backend).lower()
    if key not in _BACKENDS:
        raise ValueError(
            f"unknown demosaic backend {backend!r}; expected one of {sorted(_BACKENDS)}"
        )
    return _BACKENDS[key]().demosaic(raw_bayer, cfa_pattern, clip_mask_cfa)
