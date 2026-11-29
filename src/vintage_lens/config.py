"""Typed, YAML-serialisable configuration for the vintage lens engine.

The optical engine is deliberately configuration driven.  Every defect group has a
small dataclass with stable defaults, and :class:`LensProfile` composes those groups
into a complete lens prescription.  ``to_dict`` / ``from_dict`` use plain Python
containers (tuples become lists in YAML) while the dataclasses themselves keep
immutable tuple-valued colour/shape parameters.

Only the Python standard library and PyYAML are required to import this module; the
heavy CuPy dependency is confined to the optical processing modules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
import math
from pathlib import Path
from typing import Any, Mapping, get_args, get_origin, get_type_hints

import yaml

__all__ = [
    "AberrationConfig",
    "GlareHaloConfig",
    "GhostPathSpec",
    "ArcFlareSpec",
    "CausticFlareConfig",
    "GhostsFlaresConfig",
    "VignettingConfig",
    "LensProfile",
]


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _plain(value: Any) -> Any:
    """Recursively convert dataclasses / tuples into YAML-friendly containers."""

    if is_dataclass(value):
        return {key: _plain(item) for key, item in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _coerce_typed(value: Any, annotation: Any) -> Any:
    """Coerce nested dataclasses from dictionaries using type hints."""

    if value is None:
        return None
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (list, tuple) and args:
        item_type = args[0]
        if is_dataclass(item_type) and isinstance(value, (list, tuple)):
            return [
                item if isinstance(item, item_type) else item_type.from_dict(item)
                for item in value
            ]
        if origin is tuple:
            return tuple(value)
        return list(value)
    if is_dataclass(annotation) and isinstance(value, Mapping):
        return annotation.from_dict(value)
    return value


class _ConfigBase:
    """Common serialisation behaviour for all configuration dataclasses."""

    def to_dict(self) -> dict[str, Any]:
        """Return a recursive, YAML-safe dictionary representation."""

        return _plain(self)

    def to_yaml(self) -> str:
        """Serialise the configuration to a YAML string."""

        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    def save_yaml(self, path: str | Path) -> Path:
        """Write the configuration to ``path`` and return the resolved path."""

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.to_yaml(), encoding="utf-8")
        return out_path

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None):
        """Build a configuration from a dictionary, ignoring unknown keys."""

        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise TypeError(f"{cls.__name__}.from_dict expects a mapping")
        try:
            hints = get_type_hints(cls)
        except Exception:  # pragma: no cover - forward-reference fallback
            hints = {}
        kwargs: dict[str, Any] = {}
        for item in fields(cls):
            if item.name not in data:
                continue
            value = data[item.name]
            kwargs[item.name] = _coerce_typed(value, hints.get(item.name, Any))
        return cls(**kwargs)

    @classmethod
    def load_yaml(cls, path: str | Path):
        """Load a configuration from a YAML file."""

        with Path(path).open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if data is None:
            data = {}
        return cls.from_dict(data)


def _as_tuple3(value: Any, name: str) -> tuple[float, float, float]:
    try:
        result = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a sequence of three numbers") from exc
    if len(result) != 3:
        raise ValueError(f"{name} must have exactly three elements")
    if any(not _finite(v) for v in result):
        raise ValueError(f"{name} must be finite")
    return result


def _finite(value: Any) -> bool:
    try:
        return bool(math.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _require_finite(value: Any, name: str) -> float:
    if not _finite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


# ---------------------------------------------------------------------------
# Aberrations
# ---------------------------------------------------------------------------


@dataclass
class AberrationConfig(_ConfigBase):
    """Spatially varying, centrally symmetric lens aberration controls."""

    enabled: bool = True
    field_curvature_strength: float = 0.0018
    astigmatism_radial: float = 0.0012
    astigmatism_tangential: float = 0.0028
    coma_strength: float = 0.0025
    coma_fan_angle_deg: float = 48.0
    oblique_sa_ring: float = 0.25
    laca_r_shift: float = 0.0014
    laca_b_shift: float = -0.0012
    laca_r_shift3: float = 0.0006
    laca_b_shift3: float = -0.0005
    max_kernel_radius_px: int = 23
    radial_lut_steps: int = 16

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        for name in (
            "field_curvature_strength",
            "astigmatism_radial",
            "astigmatism_tangential",
            "coma_strength",
            "coma_fan_angle_deg",
            "oblique_sa_ring",
            "laca_r_shift",
            "laca_b_shift",
            "laca_r_shift3",
            "laca_b_shift3",
        ):
            _require_finite(getattr(self, name), name)
        if float(self.field_curvature_strength) < 0.0:
            raise ValueError("field_curvature_strength must be >= 0")
        if float(self.astigmatism_radial) < 0.0 or float(self.astigmatism_tangential) < 0.0:
            raise ValueError("astigmatism sigmas must be >= 0")
        if not (0.0 <= float(self.oblique_sa_ring) <= 1.0):
            raise ValueError("oblique_sa_ring must be in [0, 1]")
        if not (0.0 < float(self.coma_fan_angle_deg) <= 180.0):
            raise ValueError("coma_fan_angle_deg must be in (0, 180]")
        self.max_kernel_radius_px = int(self.max_kernel_radius_px)
        self.radial_lut_steps = int(self.radial_lut_steps)
        if self.max_kernel_radius_px < 1:
            raise ValueError("max_kernel_radius_px must be >= 1")
        if self.radial_lut_steps < 2:
            raise ValueError("radial_lut_steps must be >= 2")


# ---------------------------------------------------------------------------
# Glare / halo
# ---------------------------------------------------------------------------


@dataclass
class GlareHaloConfig(_ConfigBase):
    """Large-radius veiling glare, SA halo, starburst and micro-scatter."""

    enabled: bool = True
    veiling_glare_vgi: float = 0.04
    veiling_glare_tint: tuple[float, float, float] = (1.03, 1.0, 0.96)
    gsf_sigma_fracs: tuple[float, float, float] = (0.008, 0.045, 0.22)
    gsf_weights: tuple[float, float, float] = (0.30, 0.35, 0.35)
    uniform_floor_fraction: float = 0.20
    sa_halo_strength: float = 0.12
    sa_halo_radius_frac: float = 0.009
    sa_ring_prominence: float = 0.45
    loca_rgb_scale: tuple[float, float, float] = (1.08, 1.00, 1.15)
    starburst_strength: float = 0.015
    starburst_blades: int = 6
    starburst_radius_frac: float = 0.035
    starburst_dispersion: float = 0.12
    starburst_rotation_deg: float = 15.0
    micro_scatter_strength: float = 0.012
    micro_scatter_radius_frac: float = 0.025
    excess_radiance_boost: float = 0.55

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.veiling_glare_vgi = float(self.veiling_glare_vgi)
        self.uniform_floor_fraction = float(self.uniform_floor_fraction)
        self.sa_halo_strength = float(self.sa_halo_strength)
        self.sa_halo_radius_frac = float(self.sa_halo_radius_frac)
        self.sa_ring_prominence = float(self.sa_ring_prominence)
        self.starburst_strength = float(self.starburst_strength)
        self.starburst_radius_frac = float(self.starburst_radius_frac)
        self.starburst_dispersion = float(self.starburst_dispersion)
        self.starburst_rotation_deg = float(self.starburst_rotation_deg)
        self.micro_scatter_strength = float(self.micro_scatter_strength)
        self.micro_scatter_radius_frac = float(self.micro_scatter_radius_frac)
        self.excess_radiance_boost = float(self.excess_radiance_boost)
        self.starburst_blades = int(self.starburst_blades)

        if not (0.0 <= self.veiling_glare_vgi <= 0.25):
            raise ValueError("veiling_glare_vgi must be in [0, 0.25]")
        if not (0.0 <= self.uniform_floor_fraction <= 1.0):
            raise ValueError("uniform_floor_fraction must be in [0, 1]")
        if not (0.0 <= self.sa_ring_prominence <= 1.0):
            raise ValueError("sa_ring_prominence must be in [0, 1]")
        if self.sa_halo_strength < 0.0 or self.sa_halo_radius_frac < 0.0:
            raise ValueError("SA halo strength/radius must be >= 0")
        if self.starburst_blades < 3:
            raise ValueError("starburst_blades must be >= 3")
        if self.starburst_strength < 0.0 or self.starburst_radius_frac < 0.0:
            raise ValueError("starburst parameters must be >= 0")
        if self.micro_scatter_strength < 0.0 or self.micro_scatter_radius_frac < 0.0:
            raise ValueError("micro-scatter parameters must be >= 0")
        if self.excess_radiance_boost < 0.0:
            raise ValueError("excess_radiance_boost must be >= 0")

        self.veiling_glare_tint = _as_tuple3(
            self.veiling_glare_tint, "veiling_glare_tint"
        )
        self.gsf_sigma_fracs = _as_tuple3(self.gsf_sigma_fracs, "gsf_sigma_fracs")
        self.gsf_weights = _as_tuple3(self.gsf_weights, "gsf_weights")
        self.loca_rgb_scale = _as_tuple3(self.loca_rgb_scale, "loca_rgb_scale")
        if any(v < 0.0 for v in self.gsf_sigma_fracs):
            raise ValueError("gsf_sigma_fracs must be >= 0")
        if any(v < 0.0 for v in self.gsf_weights):
            raise ValueError("gsf_weights must be >= 0")
        if any(v <= 0.0 for v in self.loca_rgb_scale):
            raise ValueError("loca_rgb_scale must be > 0")


# ---------------------------------------------------------------------------
# Ghosts and flares
# ---------------------------------------------------------------------------


_GHOST_SHAPES = {"polygon", "ring", "frft_ring", "disc", "soft_halo"}


@dataclass
class GhostPathSpec(_ConfigBase):
    """One double-reflection ghost path."""

    axial_scale: float
    radius_frac: float
    intensity: float
    tint_rgb: tuple[float, float, float]
    chromatic_scale_rgb: tuple[float, float, float] = (1.03, 1.0, 0.97)
    shape: str = "frft_ring"
    aperture_blades: int = 6
    ring_width: float = 0.22
    frft_rings: float = 2.5
    cats_eye_strength: float = 0.45
    field_falloff: float = 0.35

    def __post_init__(self) -> None:
        self.axial_scale = float(self.axial_scale)
        self.radius_frac = float(self.radius_frac)
        self.intensity = float(self.intensity)
        self.chromatic_scale_rgb = _as_tuple3(
            self.chromatic_scale_rgb, "chromatic_scale_rgb"
        )
        self.tint_rgb = _as_tuple3(self.tint_rgb, "tint_rgb")
        self.shape = str(self.shape).lower()
        self.aperture_blades = int(self.aperture_blades)
        self.ring_width = float(self.ring_width)
        self.frft_rings = float(self.frft_rings)
        self.cats_eye_strength = float(self.cats_eye_strength)
        self.field_falloff = float(self.field_falloff)
        _require_finite(self.axial_scale, "axial_scale")
        if not (-2.2 <= self.axial_scale <= 1.5):
            raise ValueError("axial_scale must be in [-2.2, 1.5]")
        if self.radius_frac < 0.0 or self.intensity < 0.0:
            raise ValueError("ghost radius/intensity must be >= 0")
        if self.shape not in _GHOST_SHAPES:
            raise ValueError(f"shape must be one of {sorted(_GHOST_SHAPES)}")
        if self.aperture_blades < 3:
            raise ValueError("aperture_blades must be >= 3")
        if self.ring_width < 0.0 or self.frft_rings < 0.0:
            raise ValueError("ring_width/frft_rings must be >= 0")
        if not (0.0 <= self.cats_eye_strength <= 1.0):
            raise ValueError("cats_eye_strength must be in [0, 1]")
        if self.field_falloff < 0.0:
            raise ValueError("field_falloff must be >= 0")


@dataclass
class ArcFlareSpec(_ConfigBase):
    """Source-driven off-axis hoop / crescent flare."""

    enabled: bool = True
    radius_frac: float = 0.65
    angular_span_deg: float = 75.0
    thickness_frac: float = 0.045
    intensity: float = 0.025
    tint_rgb: tuple[float, float, float] = (1.1, 0.95, 0.85)
    rainbow_dispersion: float = 0.06
    min_source_rho: float = 0.25
    opposite_side: bool = True

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.radius_frac = float(self.radius_frac)
        self.angular_span_deg = float(self.angular_span_deg)
        self.thickness_frac = float(self.thickness_frac)
        self.intensity = float(self.intensity)
        self.rainbow_dispersion = float(self.rainbow_dispersion)
        self.min_source_rho = float(self.min_source_rho)
        self.opposite_side = bool(self.opposite_side)
        self.tint_rgb = _as_tuple3(self.tint_rgb, "tint_rgb")
        if self.radius_frac < 0.0 or self.thickness_frac < 0.0 or self.intensity < 0.0:
            raise ValueError("arc radius/thickness/intensity must be >= 0")
        if not (0.0 < self.angular_span_deg <= 360.0):
            raise ValueError("angular_span_deg must be in (0, 360]")
        if self.rainbow_dispersion < 0.0:
            raise ValueError("rainbow_dispersion must be >= 0")
        if not (0.0 <= self.min_source_rho <= 2.0):
            raise ValueError("min_source_rho must be in [0, 2]")


@dataclass
class CausticFlareConfig(_ConfigBase):
    """Continuous-spectrum off-axis caustic rainbow flare model.

    The model is deliberately built from rotationally equivariant polar
    quantities only.  Every component is evaluated as a function of the source
    azimuth ``phi_s`` and the relative angle ``phi - phi_s`` around the optical
    centre, so rotating a source around the centre produces the identically
    rotated optical response.

    The primary caustic crescent, the giant outer rainbow hoop, the ribbed
    near-source shell, the sweeping diagonal curtain and the warm opposite-edge
    barrel veil are all integrated over ``n_wavelengths`` spectral samples.  A
    normalised smooth tristimulus response maps those samples to camera-WB RGB,
    which is what produces a genuine violet -> blue -> cyan -> green -> yellow ->
    orange -> red prismatic progression rather than a crude three-band rainbow.
    """

    enabled: bool = False

    # -- spectral integration ------------------------------------------------
    n_wavelengths: int = 17
    wavelength_min_nm: float = 425.0
    wavelength_max_nm: float = 665.0
    dispersion_strength: float = 1.0
    intensity: float = 0.34
    max_sources: int = 8

    # -- radial zone gates ---------------------------------------------------
    zone1_rho_start: float = 0.12
    zone1_rho_full: float = 0.20
    zone2_rho_start: float = 0.12
    zone2_rho_full: float = 0.26
    far_rho_fade_start: float = 0.86
    far_rho_fade_end: float = 1.15

    # -- Zone 0: compact axial / near-axial violet ghost orb ------------------
    axial_orb_intensity: float = 0.070
    axial_orb_radius_frac: float = 0.020
    axial_orb_offset_frac: float = 0.30
    axial_orb_tint_rgb: tuple[float, float, float] = (0.58, 0.34, 1.00)
    axial_glow_intensity: float = 0.015
    axial_glow_radius_frac: float = 0.060

    # -- Zone 1: primary caustic crescent ("ring of fire") --------------------
    primary_rim_intensity: float = 0.30
    primary_interior_intensity: float = 0.38
    primary_center_scale: float = 0.13
    primary_radius_gain: float = 1.02
    primary_radial_dispersion: float = 0.45
    primary_rim_radial_dispersion: float = 0.08
    primary_rim_thickness_frac: float = 0.018
    primary_inner_decay_frac: float = 0.18
    primary_inner_eps_frac: float = 0.035
    primary_angular_span_deg: float = 170.0
    primary_angular_softness: float = 0.60
    primary_striation_strength: float = 0.42
    primary_striation_freqs: tuple[float, float, float] = (6.0, 11.0, 17.0)
    primary_striation_phase_dispersion: float = 1.4
    primary_striation_radial_freq: float = 3.0
    primary_rim_mottle: float = 0.28

    # -- Additive radial chromatic streaks radiating outward from source -----
    radial_streaks_intensity: float = 0.34
    radial_streaks_radius_frac: float = 0.74
    radial_streaks_span_deg: float = 220.0
    radial_streaks_density: float = 13.0
    radial_streaks_dispersion: float = 0.85
    radial_streaks_breakup: float = 0.74
    radial_streaks_min_rho: float = 0.12

    # -- Zone 2: gossamer partial outer rainbow arc --------------------------
    outer_hoop_intensity: float = 0.040
    outer_hoop_center_scale: float = 0.18
    outer_hoop_radius_base: float = 0.50
    outer_hoop_radius_slope: float = 0.30
    outer_hoop_thickness_frac: float = 0.140
    outer_hoop_radial_dispersion: float = 0.65
    outer_hoop_angular_span_deg: float = 100.0
    outer_hoop_angular_softness: float = 0.80

    # -- Zone 2: near-source ribbed chromatic shell / fan ---------------------
    shell_intensity: float = 0.14
    shell_radius_frac: float = 0.40
    shell_rib_count: int = 14
    shell_angular_span_deg: float = 150.0
    shell_rib_sharpness: float = 1.15
    shell_dispersion: float = 0.50
    shell_inner_arc_frac: float = 0.18
    shell_min_rho: float = 0.28

    # -- Zone 2: broad soft fanning rainbow ribbons --------------------------
    curtain_intensity: float = 0.030
    curtain_ribbon_count: int = 5
    curtain_ribbon_softness: float = 1.6
    curtain_radial_fade_rho: float = 0.12
    curtain_along_freq: float = 2.0
    curtain_angular_span_deg: float = 150.0
    curtain_dispersion: float = 0.60
    curtain_length_frac: float = 0.95
    curtain_min_rho: float = 0.24

    # -- Zone 2: opposite-edge warm barrel-bounce veil ------------------------
    barrel_veil_intensity: float = 0.035
    barrel_veil_tint_rgb: tuple[float, float, float] = (1.00, 0.30, 0.12)
    barrel_veil_radius_frac: float = 0.88
    barrel_veil_sigma_radial_frac: float = 0.12
    barrel_veil_sigma_angular_deg: float = 40.0
    barrel_veil_min_rho: float = 0.32

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.n_wavelengths = int(self.n_wavelengths)
        self.wavelength_min_nm = float(self.wavelength_min_nm)
        self.wavelength_max_nm = float(self.wavelength_max_nm)
        self.dispersion_strength = float(self.dispersion_strength)
        self.intensity = float(self.intensity)
        self.max_sources = int(self.max_sources)

        for name in (
            "zone1_rho_start",
            "zone1_rho_full",
            "zone2_rho_start",
            "zone2_rho_full",
            "far_rho_fade_start",
            "far_rho_fade_end",
            "axial_orb_intensity",
            "axial_orb_radius_frac",
            "axial_orb_offset_frac",
            "axial_glow_intensity",
            "axial_glow_radius_frac",
            "primary_rim_intensity",
            "primary_interior_intensity",
            "primary_center_scale",
            "primary_radius_gain",
            "primary_radial_dispersion",
            "primary_rim_radial_dispersion",
            "primary_rim_thickness_frac",
            "primary_inner_decay_frac",
            "primary_inner_eps_frac",
            "primary_angular_span_deg",
            "primary_angular_softness",
            "primary_striation_strength",
            "primary_striation_phase_dispersion",
            "primary_striation_radial_freq",
            "primary_rim_mottle",
            "radial_streaks_intensity",
            "radial_streaks_radius_frac",
            "radial_streaks_span_deg",
            "radial_streaks_density",
            "radial_streaks_dispersion",
            "radial_streaks_breakup",
            "radial_streaks_min_rho",
            "outer_hoop_intensity",
            "outer_hoop_center_scale",
            "outer_hoop_radius_base",
            "outer_hoop_radius_slope",
            "outer_hoop_thickness_frac",
            "outer_hoop_radial_dispersion",
            "outer_hoop_angular_span_deg",
            "outer_hoop_angular_softness",
            "shell_intensity",
            "shell_radius_frac",
            "shell_angular_span_deg",
            "shell_rib_sharpness",
            "shell_dispersion",
            "shell_inner_arc_frac",
            "shell_min_rho",
            "curtain_intensity",
            "curtain_ribbon_softness",
            "curtain_radial_fade_rho",
            "curtain_along_freq",
            "curtain_angular_span_deg",
            "curtain_dispersion",
            "curtain_length_frac",
            "curtain_min_rho",
            "barrel_veil_intensity",
            "barrel_veil_radius_frac",
            "barrel_veil_sigma_radial_frac",
            "barrel_veil_sigma_angular_deg",
            "barrel_veil_min_rho",
        ):
            _require_finite(getattr(self, name), name)

        if self.n_wavelengths < 3:
            raise ValueError("n_wavelengths must be >= 3")
        if self.max_sources < 1:
            raise ValueError("max_sources must be >= 1")
        if self.wavelength_min_nm < 380.0 or self.wavelength_max_nm > 720.0:
            raise ValueError("wavelength range must lie inside 380..720 nm")
        if self.wavelength_max_nm <= self.wavelength_min_nm:
            raise ValueError("wavelength_max_nm must exceed wavelength_min_nm")
        if self.dispersion_strength < 0.0:
            raise ValueError("dispersion_strength must be >= 0")
        if self.intensity < 0.0:
            raise ValueError("intensity must be >= 0")
        if not (0.0 <= self.zone1_rho_start < self.zone1_rho_full):
            raise ValueError("zone1 rho gates must satisfy 0 <= start < full")
        if not (0.0 <= self.zone2_rho_start < self.zone2_rho_full):
            raise ValueError("zone2 rho gates must satisfy 0 <= start < full")
        if not (self.far_rho_fade_start < self.far_rho_fade_end):
            raise ValueError("far rho fade gates must increase")
        if self.primary_center_scale < 0.0 or self.primary_center_scale > 0.30:
            raise ValueError("primary_center_scale must be in [0, 0.30]")
        if self.primary_radius_gain <= 0.0:
            raise ValueError("primary_radius_gain must be > 0")
        if not (0.0 < self.primary_angular_span_deg <= 360.0):
            raise ValueError("primary_angular_span_deg must be in (0, 360]")
        if not (0.0 <= self.primary_striation_strength <= 1.0):
            raise ValueError("primary_striation_strength must be in [0, 1]")
        if not (0.0 < self.outer_hoop_angular_span_deg <= 360.0):
            raise ValueError("outer_hoop_angular_span_deg must be in (0, 360]")
        if self.shell_rib_count < 3:
            raise ValueError("shell_rib_count must be >= 3")
        if self.curtain_ribbon_count < 1:
            raise ValueError("curtain_ribbon_count must be >= 1")
        if self.outer_hoop_thickness_frac < 0.0:
            raise ValueError("outer_hoop_thickness_frac must be >= 0")
        if not (0.0 <= self.primary_rim_mottle <= 1.0):
            raise ValueError("primary_rim_mottle must be in [0, 1]")
        if self.radial_streaks_intensity < 0.0 or self.radial_streaks_radius_frac <= 0.0:
            raise ValueError("radial_streaks intensity must be >= 0 and radius > 0")
        if not (0.0 < self.radial_streaks_span_deg <= 360.0):
            raise ValueError("radial_streaks_span_deg must be in (0, 360]")
        if self.radial_streaks_density <= 0.0 or self.radial_streaks_dispersion < 0.0:
            raise ValueError("radial_streaks density must be > 0 and dispersion >= 0")
        if not (0.0 <= self.radial_streaks_breakup <= 1.0):
            raise ValueError("radial_streaks_breakup must be in [0, 1]")
        if self.radial_streaks_min_rho < 0.0:
            raise ValueError("radial_streaks_min_rho must be >= 0")

        self.axial_orb_tint_rgb = _as_tuple3(
            self.axial_orb_tint_rgb, "axial_orb_tint_rgb"
        )
        self.primary_striation_freqs = _as_tuple3(
            self.primary_striation_freqs, "primary_striation_freqs"
        )
        self.barrel_veil_tint_rgb = _as_tuple3(
            self.barrel_veil_tint_rgb, "barrel_veil_tint_rgb"
        )
        if any(v < 0.0 for v in self.axial_orb_tint_rgb):
            raise ValueError("axial_orb_tint_rgb must be >= 0")
        if any(v <= 0.0 for v in self.barrel_veil_tint_rgb):
            raise ValueError("barrel_veil_tint_rgb must be > 0")
        if any(v <= 0.0 for v in self.primary_striation_freqs):
            raise ValueError("primary_striation_freqs must be > 0")


@dataclass
class GhostsFlaresConfig(_ConfigBase):
    """Multi-path ghost and flare configuration."""

    enabled: bool = True
    render_ds_scale: int = 4
    source_threshold: float = 0.85
    excess_weight: float = 1.0
    ghost_paths: list[GhostPathSpec] = field(default_factory=list)
    arc_flares: list[ArcFlareSpec] = field(default_factory=list)
    cover_glass_halo_strength: float = 0.018
    cover_glass_halo_radius_frac: float = 0.14
    directional_wash_strength: float = 0.020
    caustic_flares: CausticFlareConfig = field(default_factory=CausticFlareConfig)

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.render_ds_scale = int(self.render_ds_scale)
        self.source_threshold = float(self.source_threshold)
        self.excess_weight = float(self.excess_weight)
        self.cover_glass_halo_strength = float(self.cover_glass_halo_strength)
        self.cover_glass_halo_radius_frac = float(self.cover_glass_halo_radius_frac)
        self.directional_wash_strength = float(self.directional_wash_strength)
        if self.render_ds_scale < 1:
            raise ValueError("render_ds_scale must be >= 1")
        if not (0.0 <= self.source_threshold <= 1.0):
            raise ValueError("source_threshold must be in [0, 1]")
        if self.excess_weight < 0.0:
            raise ValueError("excess_weight must be >= 0")
        if self.cover_glass_halo_strength < 0.0 or self.cover_glass_halo_radius_frac < 0.0:
            raise ValueError("cover-glass halo parameters must be >= 0")
        if self.directional_wash_strength < 0.0:
            raise ValueError("directional_wash_strength must be >= 0")
        self.ghost_paths = [
            path if isinstance(path, GhostPathSpec) else GhostPathSpec.from_dict(path)
            for path in self.ghost_paths
        ]
        self.arc_flares = [
            flare if isinstance(flare, ArcFlareSpec) else ArcFlareSpec.from_dict(flare)
            for flare in self.arc_flares
        ]
        if not isinstance(self.caustic_flares, CausticFlareConfig):
            self.caustic_flares = CausticFlareConfig.from_dict(self.caustic_flares)


# ---------------------------------------------------------------------------
# Vignetting
# ---------------------------------------------------------------------------


@dataclass
class VignettingConfig(_ConfigBase):
    """Centrally symmetric cos^4 + mechanical vignetting."""

    enabled: bool = True
    cos4_power: float = 2.4
    fov_half_angle_deg: float = 28.0
    mechanical_v2: float = 0.12
    mechanical_v4: float = 0.08
    edge_tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.cos4_power = float(self.cos4_power)
        self.fov_half_angle_deg = float(self.fov_half_angle_deg)
        self.mechanical_v2 = float(self.mechanical_v2)
        self.mechanical_v4 = float(self.mechanical_v4)
        self.edge_tint_rgb = _as_tuple3(self.edge_tint_rgb, "edge_tint_rgb")
        if self.cos4_power < 0.0:
            raise ValueError("cos4_power must be >= 0")
        if not (0.0 <= self.fov_half_angle_deg < 90.0):
            raise ValueError("fov_half_angle_deg must be in [0, 90)")
        if self.mechanical_v2 < 0.0 or self.mechanical_v4 < 0.0:
            raise ValueError("mechanical vignetting coefficients must be >= 0")
        if any(v <= 0.0 for v in self.edge_tint_rgb):
            raise ValueError("edge_tint_rgb must be > 0")


# ---------------------------------------------------------------------------
# Complete lens profile
# ---------------------------------------------------------------------------


_HIGHLIGHT_MODES = {"reconstruct_color", "clip_desaturate"}


@dataclass
class LensProfile(_ConfigBase):
    """A complete vintage lens prescription."""

    name: str = "custom"
    description: str = ""
    optical_center: tuple[float, float] = (0.5, 0.5)
    highlight_recovery_mode: str = "reconstruct_color"
    aberrations: AberrationConfig = field(default_factory=AberrationConfig)
    glare_halo: GlareHaloConfig = field(default_factory=GlareHaloConfig)
    ghosts_flares: GhostsFlaresConfig = field(default_factory=GhostsFlaresConfig)
    vignetting: VignettingConfig = field(default_factory=VignettingConfig)

    def __post_init__(self) -> None:
        self.name = str(self.name)
        self.description = str(self.description)
        self.optical_center = tuple(float(v) for v in self.optical_center)
        if len(self.optical_center) != 2 or any(
            not _finite(v) for v in self.optical_center
        ):
            raise ValueError("optical_center must be two finite numbers")
        if not (0.0 <= self.optical_center[0] <= 1.0 and 0.0 <= self.optical_center[1] <= 1.0):
            raise ValueError("optical_center fractions must be in [0, 1]")
        self.highlight_recovery_mode = str(self.highlight_recovery_mode)
        if self.highlight_recovery_mode not in _HIGHLIGHT_MODES:
            raise ValueError(
                f"highlight_recovery_mode must be one of {sorted(_HIGHLIGHT_MODES)}"
            )
        if not isinstance(self.aberrations, AberrationConfig):
            self.aberrations = AberrationConfig.from_dict(self.aberrations)
        if not isinstance(self.glare_halo, GlareHaloConfig):
            self.glare_halo = GlareHaloConfig.from_dict(self.glare_halo)
        if not isinstance(self.ghosts_flares, GhostsFlaresConfig):
            self.ghosts_flares = GhostsFlaresConfig.from_dict(self.ghosts_flares)
        if not isinstance(self.vignetting, VignettingConfig):
            self.vignetting = VignettingConfig.from_dict(self.vignetting)
