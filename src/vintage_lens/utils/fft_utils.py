"""Memory-conscious CuPy FFT convolution and resampling primitives.

The large optical kernels in this project are almost always low-frequency.  Running
one full-resolution three-channel complex FFT would cost several gigabytes, so this
module provides:

* :func:`fft_convolve_2d` for one plane at a time, with correct kernel-centre
  handling (a centred delta kernel is an exact identity);
* :func:`tiled_fft_convolve_rgb` for spatially varying / near-field kernels,
  using overlap-save tiles and one channel at a time;
* exact area downsampling and centre-aligned bilinear upsampling helpers used by
  the large-radius glare and ghost stages.

All functions return ``float32`` arrays and release temporary complex arrays as soon
as possible.  They never allocate a full-resolution three-channel complex FFT.
"""

from __future__ import annotations

import math
from typing import Sequence

import cupy as cp
import cupyx.scipy.ndimage as cndi
from scipy.fft import next_fast_len

__all__ = [
    "fft_convolve_2d",
    "tiled_fft_convolve_rgb",
    "downsample_area_rgb",
    "upsample_bilinear_rgb",
]


# ---------------------------------------------------------------------------
# Validation / small helpers
# ---------------------------------------------------------------------------


def _as_plane(plane: cp.ndarray, name: str = "plane") -> cp.ndarray:
    arr = cp.asarray(plane, dtype=cp.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty")
    return cp.ascontiguousarray(arr)


def _as_rgb(img_rgb: cp.ndarray, name: str = "img_rgb") -> cp.ndarray:
    arr = cp.asarray(img_rgb, dtype=cp.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"{name} must have shape (H, W, 3), got {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty")
    return cp.ascontiguousarray(arr)


def _is_delta_kernel(kernel: cp.ndarray, center_y: int, center_x: int) -> bool:
    """True when the kernel is a unit delta at its centre."""

    if float(kernel[center_y, center_x]) != 1.0:
        return False
    count = int(cp.count_nonzero(kernel))
    return count == 1


def _next_fast_len_2d(height: int, width: int) -> tuple[int, int]:
    return (int(next_fast_len(int(height))), int(next_fast_len(int(width))))


def _pad_mode_name(pad_mode: str) -> str:
    mode = str(pad_mode).lower()
    if mode not in {"reflect", "constant", "edge", "symmetric", "wrap"}:
        raise ValueError(
            "pad_mode must be one of 'reflect', 'constant', 'edge', 'symmetric', 'wrap'"
        )
    return mode


# ---------------------------------------------------------------------------
# Single-plane FFT convolution
# ---------------------------------------------------------------------------


def fft_convolve_2d(
    plane: cp.ndarray,
    kernel: cp.ndarray,
    pad_mode: str = "reflect",
    *,
    mode: str | None = None,
) -> cp.ndarray:
    """Convolve a single 2-D plane with a small kernel, returning the same shape.

    Kernel indices are interpreted with their centre at ``(K_h // 2, K_w // 2)``.
    This makes a centred delta kernel an exact, bit-accurate identity (and it also
    gives a stable convention for even-sized kernels).
    """

    if mode is not None:
        pad_mode = mode

    src = _as_plane(plane, "plane")
    ker = _as_plane(kernel, "kernel")
    mode = _pad_mode_name(pad_mode)
    height, width = int(src.shape[0]), int(src.shape[1])
    kh, kw = int(ker.shape[0]), int(ker.shape[1])
    center_y, center_x = kh // 2, kw // 2

    if _is_delta_kernel(ker, center_y, center_x):
        return cp.array(src, copy=True)

    if kh == 1 and kw == 1:
        out = src * ker[0, 0]
        return cp.ascontiguousarray(out, dtype=cp.float32)

    pad_top, pad_left = center_y, center_x
    pad_bottom, pad_right = kh - 1 - center_y, kw - 1 - center_x
    padded = cp.pad(
        src,
        ((pad_top, pad_bottom), (pad_left, pad_right)),
        mode=mode,
    )
    ph, pw = int(padded.shape[0]), int(padded.shape[1])

    # A full linear convolution needs ``Hp + Kh - 1`` samples; using the next fast
    # length keeps the RFFT shape efficient without changing the result.
    fft_shape = _next_fast_len_2d(ph + kh - 1, pw + kw - 1)
    f_plane = cp.fft.rfft2(padded, s=fft_shape)
    f_kernel = cp.fft.rfft2(ker, s=fft_shape)
    f_plane *= f_kernel
    del f_kernel
    conv = cp.fft.irfft2(f_plane, s=fft_shape)
    del f_plane, padded

    out = conv[
        2 * center_y : 2 * center_y + height,
        2 * center_x : 2 * center_x + width,
    ]
    out = cp.ascontiguousarray(out, dtype=cp.float32)
    del conv
    return out


# ---------------------------------------------------------------------------
# Tiled RGB FFT convolution
# ---------------------------------------------------------------------------


def _normalise_kernels(
    kernels_rgb: Sequence[cp.ndarray] | cp.ndarray,
) -> list[cp.ndarray]:
    if isinstance(kernels_rgb, cp.ndarray) and kernels_rgb.ndim == 2:
        kernel = _as_plane(kernels_rgb, "kernels_rgb")
        return [kernel, kernel, kernel]
    if not isinstance(kernels_rgb, (list, tuple)):
        raise TypeError("kernels_rgb must be a sequence of three 2-D kernels")
    if len(kernels_rgb) != 3:
        raise ValueError("kernels_rgb must contain exactly three kernels")
    return [_as_plane(kernel, f"kernels_rgb[{index}]") for index, kernel in enumerate(kernels_rgb)]


def tiled_fft_convolve_rgb(
    img_rgb: cp.ndarray,
    kernels_rgb: Sequence[cp.ndarray] | cp.ndarray,
    tile_size: int = 2048,
    pad_mode: str = "reflect",
    *,
    mode: str | None = None,
) -> cp.ndarray:
    """Channel-wise tiled FFT convolution for large RGB planes.

    The implementation pads one channel at a time and processes overlap-save tiles.
    A ``tile_size`` of 2048 keeps the per-tile FFT complex working set small even
    on a 61 MP frame; the only unavoidable full-resolution allocations are the
    input and output images themselves.
    """

    if mode is not None:
        pad_mode = mode

    img = _as_rgb(img_rgb, "img_rgb")
    kernels = _normalise_kernels(kernels_rgb)
    mode = _pad_mode_name(pad_mode)
    tile = int(tile_size)
    if tile < 64:
        raise ValueError("tile_size must be >= 64")

    height, width = int(img.shape[0]), int(img.shape[1])
    all_delta = all(
        _is_delta_kernel(k, int(k.shape[0]) // 2, int(k.shape[1]) // 2)
        for k in kernels
    )
    if all_delta:
        return cp.array(img, copy=True)

    out = cp.empty_like(img)
    for channel in range(3):
        kernel = kernels[channel]
        kh, kw = int(kernel.shape[0]), int(kernel.shape[1])
        center_y, center_x = kh // 2, kw // 2

        if _is_delta_kernel(kernel, center_y, center_x):
            out[..., channel] = img[..., channel]
            continue

        if kh == 1 and kw == 1:
            out[..., channel] = img[..., channel] * kernel[0, 0]
            continue

        # One padded channel at a time: 0.24 GB at 61 MP rather than 0.73 GB.
        padded = cp.pad(
            img[..., channel],
            ((center_y, kh - 1 - center_y), (center_x, kw - 1 - center_x)),
            mode=mode,
        )
        ph, pw = int(padded.shape[0]), int(padded.shape[1])

        for y0 in range(0, height, tile):
            y1 = min(height, y0 + tile)
            core_h = y1 - y0
            for x0 in range(0, width, tile):
                x1 = min(width, x0 + tile)
                core_w = x1 - x0
                region = padded[
                    y0 : y1 + 2 * center_y,
                    x0 : x1 + 2 * center_x,
                ]
                # The region already contains the halo.  Constant zero padding
                # outside the region does not influence the valid core.
                conv = fft_convolve_2d(region, kernel, pad_mode="constant")
                out[y0:y1, x0:x1, channel] = conv[
                    center_y : center_y + core_h,
                    center_x : center_x + core_w,
                ]
                del region, conv
        del padded

    return cp.ascontiguousarray(out, dtype=cp.float32)


# ---------------------------------------------------------------------------
# Down / up sampling
# ---------------------------------------------------------------------------


def downsample_area_rgb(img_rgb: cp.ndarray, scale: int) -> cp.ndarray:
    """Downsample an RGB image by exact area averaging.

    For shapes divisible by ``scale`` the result is a literal block mean.  For other
    shapes a centre-aligned bilinear resample is used (the result still maps the
    exact pixel centre ``(W-1)/2, (H-1)/2`` to the corresponding centre), which
    is the right compromise for large, non-divisible camera frames.
    """

    img = _as_rgb(img_rgb, "img_rgb")
    factor = int(scale)
    if factor < 1:
        raise ValueError("scale must be >= 1")
    if factor == 1:
        return cp.array(img, copy=True)

    height, width = int(img.shape[0]), int(img.shape[1])
    out_h = max(1, int(round(float(height) / float(factor))))
    out_w = max(1, int(round(float(width) / float(factor))))

    if height % factor == 0 and width % factor == 0:
        h_ds, w_ds = height // factor, width // factor
        blocks = img.reshape(h_ds, factor, w_ds, factor, 3)
        out = blocks.mean(axis=(1, 3))
        return cp.ascontiguousarray(out, dtype=cp.float32)

    out = cp.empty((out_h, out_w, 3), dtype=cp.float32)
    zoom = (float(out_h) / float(height), float(out_w) / float(width))
    for channel in range(3):
        plane = cndi.zoom(
            img[..., channel],
            zoom,
            order=1,
            mode="nearest",
            prefilter=False,
            grid_mode=True,
        )
        if int(plane.shape[0]) < out_h or int(plane.shape[1]) < out_w:
            plane = cp.pad(
                plane,
                (
                    (0, max(0, out_h - int(plane.shape[0]))),
                    (0, max(0, out_w - int(plane.shape[1]))),
                ),
                mode="edge",
            )
        out[..., channel] = plane[:out_h, :out_w]
        del plane
    return out


def upsample_bilinear_rgb(
    img_ds: cp.ndarray,
    out_shape: tuple[int, int],
) -> cp.ndarray:
    """Centre-aligned bilinear upsample to ``out_shape = (H, W)``.

    ``cupyx.scipy.ndimage.zoom(..., grid_mode=True)`` maps output pixel centres
    to input pixel centres, so the exact optical centre ``(W_ds - 1) / 2`` maps to
    ``(W - 1) / 2``.  This preserves rotational symmetry.
    """

    if len(out_shape) != 2:
        raise ValueError("out_shape must be (height, width)")
    out_h, out_w = int(out_shape[0]), int(out_shape[1])
    if out_h < 1 or out_w < 1:
        raise ValueError("out_shape dimensions must be positive")

    arr = cp.asarray(img_ds, dtype=cp.float32)
    if arr.ndim not in (2, 3):
        raise ValueError("img_ds must be 2-D or (H, W, 3)")
    if arr.ndim == 3 and arr.shape[2] != 3:
        raise ValueError("img_ds must have three channels")
    h_ds, w_ds = int(arr.shape[0]), int(arr.shape[1])
    if h_ds < 1 or w_ds < 1:
        raise ValueError("img_ds must be non-empty")
    if h_ds == out_h and w_ds == out_w:
        return cp.array(arr, copy=True)

    zoom = (float(out_h) / float(h_ds), float(out_w) / float(w_ds))
    if arr.ndim == 2:
        out = cndi.zoom(
            arr,
            zoom,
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

    out = cp.empty((out_h, out_w, 3), dtype=cp.float32)
    for channel in range(3):
        plane = cndi.zoom(
            arr[..., channel],
            zoom,
            order=1,
            mode="nearest",
            prefilter=False,
            grid_mode=True,
        )
        if int(plane.shape[0]) < out_h or int(plane.shape[1]) < out_w:
            plane = cp.pad(
                plane,
                (
                    (0, max(0, out_h - int(plane.shape[0]))),
                    (0, max(0, out_w - int(plane.shape[1]))),
                ),
                mode="edge",
            )
        out[..., channel] = plane[:out_h, :out_w]
        del plane
    return out
