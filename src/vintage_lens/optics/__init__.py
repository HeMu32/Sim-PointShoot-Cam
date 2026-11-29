"""Composable, centrally symmetric vintage lens optics.

The public entry point is :class:`OpticalPipeline`; individual stages can also be
used independently for tests and experiments.
"""

from __future__ import annotations

from .aberrations import (
    PSFLut,
    apply_aberrations,
    apply_radial_psf_laca,
    build_psf_lut,
    build_psf_lut_full,
)
from .coords import (
    PolarGrid,
    half_diagonal,
    make_polar_components,
    make_polar_grid,
    normalized_radius,
    optical_center_px,
    radial_distance_px,
)
from .caustic_flares import render_caustic_flares, spectral_response
from .ghosts_flares import (
    GhostsFlaresDiagnostics,
    apply_ghosts_and_flares,
    apply_ghosts_flares,
    build_ghost_kernel,
    effective_ds_scale,
    homothetic_warp,
)
from .glare_halo import (
    GlareHaloDiagnostics,
    apply_glare_halo,
    build_sa_halo_kernel,
    build_starburst_kernel,
    build_veiling_glare_field,
)
from .pipeline import OpticalDiagnostics, OpticalPipeline
from .presets import PRESET_NAMES, get_preset, list_presets
from .vignetting import apply_vignetting, vignetting_map

__all__ = [
    "PSFLut",
    "PolarGrid",
    "GlareHaloDiagnostics",
    "GhostsFlaresDiagnostics",
    "OpticalDiagnostics",
    "OpticalPipeline",
    "PRESET_NAMES",
    "apply_aberrations",
    "apply_ghosts_and_flares",
    "apply_ghosts_flares",
    "apply_glare_halo",
    "apply_radial_psf_laca",
    "apply_vignetting",
    "build_ghost_kernel",
    "build_psf_lut",
    "build_psf_lut_full",
    "build_sa_halo_kernel",
    "build_starburst_kernel",
    "build_veiling_glare_field",
    "effective_ds_scale",
    "get_preset",
    "half_diagonal",
    "homothetic_warp",
    "list_presets",
    "make_polar_components",
    "make_polar_grid",
    "normalized_radius",
    "optical_center_px",
    "radial_distance_px",
    "render_caustic_flares",
    "spectral_response",
    "vignetting_map",
]
