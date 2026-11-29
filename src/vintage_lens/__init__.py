"""vintage_lens: GPU-accelerated vintage lens simulation in linear RAW space.

The package exposes the high-level processing API, the optical pipeline and the
pluggable light-source estimators.  Individual submodules can still be imported
directly when a caller wants to avoid the heavier CLI/optics imports.
"""

from __future__ import annotations

from .cli import process_dng
from .config import LensProfile
from .light_source import (
    BaseLightSourceEstimator,
    DefaultLightSourceEstimator,
    LightSource,
    LightSourceField,
    ManualLightSourceEstimator,
)
from .optics.pipeline import OpticalDiagnostics, OpticalPipeline
from .optics.presets import PRESET_NAMES, get_preset, list_presets

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "process_dng",
    "LensProfile",
    "get_preset",
    "list_presets",
    "PRESET_NAMES",
    "OpticalPipeline",
    "OpticalDiagnostics",
    "BaseLightSourceEstimator",
    "DefaultLightSourceEstimator",
    "ManualLightSourceEstimator",
    "LightSource",
    "LightSourceField",
]
