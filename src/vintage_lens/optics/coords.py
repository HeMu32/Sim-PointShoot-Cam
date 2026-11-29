"""Centrally symmetric coordinate helpers.

All optical coordinates are defined relative to the exact pixel centre of symmetry
``((W - 1) / 2, (H - 1) / 2)``.  Using ``W - 1`` rather than ``W`` is what
makes a 90 degree rotation of an odd-sized canvas map the optical centre onto
itself exactly; it is also the convention used by every kernel in the optics
package.
"""

from __future__ import annotations

from typing import NamedTuple

import cupy as cp

__all__ = [
    "PolarGrid",
    "optical_center_px",
    "half_diagonal",
    "make_polar_grid",
    "make_polar_components",
    "normalized_radius",
    "radial_distance_px",
]


class PolarGrid(NamedTuple):
    """Normalized radius and azimuth angle grids."""

    rho: cp.ndarray
    phi: cp.ndarray


def optical_center_px(
    height: int,
    width: int,
    optical_center: tuple[float, float] = (0.5, 0.5),
) -> tuple[float, float]:
    """Return the optical centre in pixel coordinates.

    ``optical_center`` is expressed as a fraction of the image width/height.  The
    returned centre is the *exact* centre of symmetry for a discrete square grid,
    so a 90 degree rotation maps it to itself.
    """

    if int(height) < 1 or int(width) < 1:
        raise ValueError("height and width must be positive")
    cx_frac, cy_frac = float(optical_center[0]), float(optical_center[1])
    return (cx_frac * float(int(width) - 1), cy_frac * float(int(height) - 1))


def half_diagonal(height: int, width: int) -> float:
    """Half the image diagonal measured between pixel centres."""

    if int(height) < 1 or int(width) < 1:
        raise ValueError("height and width must be positive")
    return 0.5 * float(cp.hypot(float(int(width) - 1), float(int(height) - 1)))


def make_polar_grid(
    height: int,
    width: int,
    optical_center: tuple[float, float] = (0.5, 0.5),
) -> PolarGrid:
    """Return ``(rho, phi)`` grids for the image.

    ``rho = r_px / R0`` is zero at the optical centre and one at the corners of
    the pixel-centre bounding box.  ``phi`` is the azimuth measured from ``+x``
    towards ``+y`` (the image's row direction); it is defined to be zero at the
    exact centre.
    """

    if int(height) < 1 or int(width) < 1:
        raise ValueError("height and width must be positive")
    cx, cy = optical_center_px(height, width, optical_center)
    y = cp.arange(int(height), dtype=cp.float32)[:, None]
    x = cp.arange(int(width), dtype=cp.float32)[None, :]
    dx = x - cp.float32(cx)
    dy = y - cp.float32(cy)
    r_px = cp.hypot(dx, dy)
    r0 = cp.float32(max(half_diagonal(height, width), 1e-6))
    rho = r_px / r0
    phi = cp.arctan2(dy, dx)
    phi = cp.where(r_px > cp.float32(1e-7), phi, cp.float32(0.0))
    return PolarGrid(rho.astype(cp.float32, copy=False), phi.astype(cp.float32, copy=False))


def make_polar_components(
    height: int,
    width: int,
    optical_center: tuple[float, float] = (0.5, 0.5),
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    """Return ``(r_px, rho, phi, cos_phi, sin_phi)`` grids.

    This is the form consumed by the RawKernel aberration pass.  The arrays are
    contiguous float32 and the azimuth is regularised at the centre.
    """

    if int(height) < 1 or int(width) < 1:
        raise ValueError("height and width must be positive")
    cx, cy = optical_center_px(height, width, optical_center)
    y = cp.arange(int(height), dtype=cp.float32)[:, None]
    x = cp.arange(int(width), dtype=cp.float32)[None, :]
    dx = x - cp.float32(cx)
    dy = y - cp.float32(cy)
    r_px = cp.hypot(dx, dy).astype(cp.float32, copy=False)
    r0 = cp.float32(max(half_diagonal(height, width), 1e-6))
    rho = (r_px / r0).astype(cp.float32, copy=False)
    safe = cp.maximum(r_px, cp.float32(1e-6))
    cos_phi = cp.where(r_px > cp.float32(1e-7), dx / safe, cp.float32(1.0))
    sin_phi = cp.where(r_px > cp.float32(1e-7), dy / safe, cp.float32(0.0))
    phi = cp.arctan2(sin_phi, cos_phi).astype(cp.float32, copy=False)
    return (
        r_px,
        rho,
        phi,
        cos_phi.astype(cp.float32, copy=False),
        sin_phi.astype(cp.float32, copy=False),
    )


def radial_distance_px(
    height: int,
    width: int,
    optical_center: tuple[float, float] = (0.5, 0.5),
) -> cp.ndarray:
    """Return the pixel radial-distance grid ``(H, W)``."""

    grid = make_polar_grid(height, width, optical_center)
    return (grid.rho * cp.float32(max(half_diagonal(height, width), 1e-6))).astype(
        cp.float32, copy=False
    )


def normalized_radius(
    height: int,
    width: int,
    optical_center: tuple[float, float] = (0.5, 0.5),
) -> cp.ndarray:
    """Return the normalized radial coordinate ``rho``."""

    return make_polar_grid(height, width, optical_center).rho
