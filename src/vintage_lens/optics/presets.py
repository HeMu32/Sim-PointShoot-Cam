"""Built-in vintage lens presets.

Five complete prescriptions are provided:

``vintage_compact_1990s``
    A 1990s point-and-shoot compact zoom: moderate VGI, pearly SA halo with
    subtle LoCA, corner astigmatism / coma / LaCA, six-blade starburst, eight
    simultaneous ghosts and an off-axis rainbow arc.
``uncoated_1950s_triplet``
    An uncoated Cooke-triplet-inspired lens: heavy veiling glare, strong
    under-corrected SA, strong field curvature and coma, six warm / cyan /
    magenta ghosts and a heavy crescent flare.
``hazy_night_point_shoot``
    A night-scene point-and-shoot: vivid chromatic starburst, micro-scatter
    corona, ten crisp FrFT-ringed / polygonal ghosts, a strong cover-glass halo
    and moderate veiling glare.
``vintage_caustic_rainbow``
    A classic wide-angle / compact retrofocus prescription: **no starburst**,
    subtle veiling glare and SA halo, a compact violet axial orb plus small
    cyan/green coating ghosts, and the full continuous-spectrum off-axis caustic
    rainbow engine (crescent, outer hoop, ribbed shell, diagonal curtains and
    warm barrel veil).
``identity_passthrough``
    Every optical stage disabled; this is the pure debayer + highlight recovery
    baseline used for round-trip validation.

The functions return fresh :class:`LensProfile` objects, so callers may freely
mutate a preset without contaminating later calls.
"""

from __future__ import annotations

from ..config import (
    AberrationConfig,
    ArcFlareSpec,
    CausticFlareConfig,
    GhostPathSpec,
    GhostsFlaresConfig,
    GlareHaloConfig,
    LensProfile,
    VignettingConfig,
)

__all__ = ["PRESET_NAMES", "list_presets", "get_preset"]


def _ghost(
    axial_scale: float,
    radius_frac: float,
    intensity: float,
    tint_rgb: tuple[float, float, float],
    shape: str,
    blades: int = 6,
    *,
    chromatic_scale_rgb: tuple[float, float, float] = (1.03, 1.0, 0.97),
    ring_width: float = 0.22,
    frft_rings: float = 2.5,
    cats_eye_strength: float = 0.45,
    field_falloff: float = 0.35,
) -> GhostPathSpec:
    return GhostPathSpec(
        axial_scale=float(axial_scale),
        radius_frac=float(radius_frac),
        intensity=float(intensity),
        tint_rgb=tuple(float(v) for v in tint_rgb),
        chromatic_scale_rgb=tuple(float(v) for v in chromatic_scale_rgb),
        shape=str(shape),
        aperture_blades=int(blades),
        ring_width=float(ring_width),
        frft_rings=float(frft_rings),
        cats_eye_strength=float(cats_eye_strength),
        field_falloff=float(field_falloff),
    )


def _arc(
    *,
    radius_frac: float,
    angular_span_deg: float,
    thickness_frac: float,
    intensity: float,
    tint_rgb: tuple[float, float, float],
    rainbow_dispersion: float,
    min_source_rho: float,
    opposite_side: bool = True,
) -> ArcFlareSpec:
    return ArcFlareSpec(
        enabled=True,
        radius_frac=float(radius_frac),
        angular_span_deg=float(angular_span_deg),
        thickness_frac=float(thickness_frac),
        intensity=float(intensity),
        tint_rgb=tuple(float(v) for v in tint_rgb),
        rainbow_dispersion=float(rainbow_dispersion),
        min_source_rho=float(min_source_rho),
        opposite_side=bool(opposite_side),
    )


def _vintage_compact_1990s() -> LensProfile:
    ghosts = [
        _ghost(-1.62, 0.034, 0.011, (0.55, 0.95, 0.62), "frft_ring", 6, ring_width=0.26, frft_rings=2.7),
        _ghost(-1.18, 0.022, 0.008, (0.95, 0.52, 0.82), "polygon", 6, ring_width=0.18),
        _ghost(-0.74, 0.046, 0.006, (0.55, 0.82, 1.05), "soft_halo", 6, ring_width=0.32),
        _ghost(0.38, 0.017, 0.010, (1.05, 0.78, 0.46), "ring", 6, ring_width=0.30),
        _ghost(0.72, 0.039, 0.007, (0.78, 0.56, 1.08), "frft_ring", 6, frft_rings=3.2),
        _ghost(1.02, 0.060, 0.005, (0.50, 1.05, 0.88), "disc", 6, ring_width=0.24),
        _ghost(1.28, 0.028, 0.004, (1.10, 0.58, 0.42), "polygon", 6, ring_width=0.20),
        _ghost(-2.05, 0.070, 0.003, (0.68, 0.72, 1.10), "ring", 6, ring_width=0.36),
    ]
    arcs = [
        _arc(
            radius_frac=0.65,
            angular_span_deg=75.0,
            thickness_frac=0.045,
            intensity=0.025,
            tint_rgb=(1.10, 0.95, 0.85),
            rainbow_dispersion=0.06,
            min_source_rho=0.25,
            opposite_side=True,
        )
    ]
    return LensProfile(
        name="vintage_compact_1990s",
        description=(
            "1990s point-and-shoot compact zoom: 4% VGI, pearly SA halo with "
            "subtle purple/green LoCA, corner astigmatism + outward coma + LaCA, "
            "6-blade starburst, eight multi-coloured ghosts, rainbow arc and mild "
            "vignetting."
        ),
        optical_center=(0.5, 0.5),
        highlight_recovery_mode="reconstruct_color",
        aberrations=AberrationConfig(
            enabled=True,
            field_curvature_strength=0.0018,
            astigmatism_radial=0.0012,
            astigmatism_tangential=0.0028,
            coma_strength=0.0025,
            coma_fan_angle_deg=48.0,
            oblique_sa_ring=0.25,
            laca_r_shift=0.0014,
            laca_b_shift=-0.0012,
            laca_r_shift3=0.0006,
            laca_b_shift3=-0.0005,
            max_kernel_radius_px=23,
            radial_lut_steps=16,
        ),
        glare_halo=GlareHaloConfig(
            enabled=True,
            veiling_glare_vgi=0.04,
            veiling_glare_tint=(1.03, 1.0, 0.96),
            gsf_sigma_fracs=(0.008, 0.045, 0.22),
            gsf_weights=(0.30, 0.35, 0.35),
            uniform_floor_fraction=0.12,
            sa_halo_strength=0.12,
            sa_halo_radius_frac=0.009,
            sa_ring_prominence=0.45,
            loca_rgb_scale=(1.08, 1.00, 1.15),
            starburst_strength=0.015,
            starburst_blades=6,
            starburst_radius_frac=0.035,
            starburst_dispersion=0.12,
            starburst_rotation_deg=15.0,
            micro_scatter_strength=0.012,
            micro_scatter_radius_frac=0.025,
            excess_radiance_boost=0.55,
        ),
        ghosts_flares=GhostsFlaresConfig(
            enabled=True,
            render_ds_scale=4,
            source_threshold=0.85,
            excess_weight=1.0,
            ghost_paths=ghosts,
            arc_flares=arcs,
            cover_glass_halo_strength=0.018,
            cover_glass_halo_radius_frac=0.14,
            directional_wash_strength=0.020,
        ),
        vignetting=VignettingConfig(
            enabled=True,
            cos4_power=2.4,
            fov_half_angle_deg=28.0,
            mechanical_v2=0.10,
            mechanical_v4=0.055,
            edge_tint_rgb=(1.015, 1.0, 0.985),
        ),
    )


def _uncoated_1950s_triplet() -> LensProfile:
    ghosts = [
        _ghost(-1.95, 0.052, 0.028, (1.10, 0.56, 0.30), "frft_ring", 6, ring_width=0.28, frft_rings=3.8),
        _ghost(-1.35, 0.030, 0.022, (0.45, 0.92, 1.12), "polygon", 6, ring_width=0.22),
        _ghost(-0.68, 0.066, 0.018, (0.96, 0.45, 0.88), "soft_halo", 6, ring_width=0.30),
        _ghost(0.52, 0.024, 0.020, (1.12, 0.82, 0.40), "frft_ring", 6, frft_rings=4.2),
        _ghost(0.94, 0.058, 0.012, (0.58, 0.88, 1.08), "ring", 6, ring_width=0.34),
        _ghost(1.40, 0.080, 0.009, (0.92, 0.50, 0.95), "polygon", 6, ring_width=0.25),
    ]
    arcs = [
        _arc(
            radius_frac=0.56,
            angular_span_deg=105.0,
            thickness_frac=0.060,
            intensity=0.050,
            tint_rgb=(1.16, 0.86, 0.66),
            rainbow_dispersion=0.12,
            min_source_rho=0.18,
            opposite_side=True,
        )
    ]
    return LensProfile(
        name="uncoated_1950s_triplet",
        description=(
            "Uncoated / single-coated 1950s Cooke triplet: heavy 8.5% veiling "
            "glare, dreamy under-corrected SA ring, strong field curvature and "
            "radial coma, six warm/cyan/magenta ghosts, strong crescent flare "
            "and heavier vignetting."
        ),
        optical_center=(0.5, 0.5),
        highlight_recovery_mode="reconstruct_color",
        aberrations=AberrationConfig(
            enabled=True,
            field_curvature_strength=0.0030,
            astigmatism_radial=0.0017,
            astigmatism_tangential=0.0040,
            coma_strength=0.0038,
            coma_fan_angle_deg=55.0,
            oblique_sa_ring=0.42,
            laca_r_shift=0.0022,
            laca_b_shift=-0.0019,
            laca_r_shift3=0.0009,
            laca_b_shift3=-0.0008,
            max_kernel_radius_px=23,
            radial_lut_steps=16,
        ),
        glare_halo=GlareHaloConfig(
            enabled=True,
            veiling_glare_vgi=0.085,
            veiling_glare_tint=(1.06, 1.0, 0.92),
            gsf_sigma_fracs=(0.009, 0.052, 0.25),
            gsf_weights=(0.28, 0.34, 0.38),
            uniform_floor_fraction=0.16,
            sa_halo_strength=0.28,
            sa_halo_radius_frac=0.014,
            sa_ring_prominence=0.70,
            loca_rgb_scale=(1.12, 1.0, 1.20),
            starburst_strength=0.008,
            starburst_blades=6,
            starburst_radius_frac=0.030,
            starburst_dispersion=0.10,
            starburst_rotation_deg=10.0,
            micro_scatter_strength=0.024,
            micro_scatter_radius_frac=0.030,
            excess_radiance_boost=0.65,
        ),
        ghosts_flares=GhostsFlaresConfig(
            enabled=True,
            render_ds_scale=4,
            source_threshold=0.80,
            excess_weight=1.2,
            ghost_paths=ghosts,
            arc_flares=arcs,
            cover_glass_halo_strength=0.030,
            cover_glass_halo_radius_frac=0.18,
            directional_wash_strength=0.045,
        ),
        vignetting=VignettingConfig(
            enabled=True,
            cos4_power=2.8,
            fov_half_angle_deg=30.0,
            mechanical_v2=0.16,
            mechanical_v4=0.11,
            edge_tint_rgb=(1.025, 1.0, 0.975),
        ),
    )


def _hazy_night_point_shoot() -> LensProfile:
    ghosts = [
        _ghost(-2.10, 0.042, 0.016, (0.45, 0.90, 1.15), "frft_ring", 6, frft_rings=4.5),
        _ghost(-1.72, 0.022, 0.012, (1.18, 0.58, 0.42), "polygon", 6, ring_width=0.18),
        _ghost(-1.30, 0.060, 0.009, (0.62, 1.12, 0.72), "frft_ring", 6, frft_rings=3.8),
        _ghost(-0.88, 0.034, 0.007, (1.12, 0.52, 1.10), "ring", 6, ring_width=0.40),
        _ghost(-0.42, 0.076, 0.005, (0.52, 0.72, 1.16), "soft_halo", 6, ring_width=0.30),
        _ghost(0.44, 0.018, 0.011, (1.16, 0.76, 0.38), "polygon", 6, ring_width=0.20),
        _ghost(0.78, 0.050, 0.008, (0.48, 1.14, 0.72), "frft_ring", 6, frft_rings=5.0),
        _ghost(1.12, 0.028, 0.006, (1.10, 0.48, 0.98), "ring", 6, ring_width=0.34),
        _ghost(1.34, 0.064, 0.004, (0.58, 0.86, 1.14), "disc", 6, ring_width=0.26),
        _ghost(-2.05, 0.088, 0.003, (1.02, 0.66, 0.48), "frft_ring", 6, frft_rings=3.0),
    ]
    arcs = [
        _arc(
            radius_frac=0.60,
            angular_span_deg=58.0,
            thickness_frac=0.032,
            intensity=0.020,
            tint_rgb=(0.82, 0.94, 1.16),
            rainbow_dispersion=0.10,
            min_source_rho=0.20,
            opposite_side=True,
        ),
        _arc(
            radius_frac=0.78,
            angular_span_deg=34.0,
            thickness_frac=0.020,
            intensity=0.012,
            tint_rgb=(1.16, 0.82, 0.92),
            rainbow_dispersion=0.08,
            min_source_rho=0.40,
            opposite_side=False,
        ),
    ]
    return LensProfile(
        name="hazy_night_point_shoot",
        description=(
            "Night-scene point-and-shoot: vivid six-blade chromatic starburst, "
            "radial micro-scatter corona, ten crisp FrFT-ringed / polygonal "
            "multi-colour ghosts, strong cover-glass halo and moderate VGI."
        ),
        optical_center=(0.5, 0.5),
        highlight_recovery_mode="reconstruct_color",
        aberrations=AberrationConfig(
            enabled=True,
            field_curvature_strength=0.0024,
            astigmatism_radial=0.0015,
            astigmatism_tangential=0.0034,
            coma_strength=0.0030,
            coma_fan_angle_deg=52.0,
            oblique_sa_ring=0.32,
            laca_r_shift=0.0018,
            laca_b_shift=-0.0016,
            laca_r_shift3=0.0007,
            laca_b_shift3=-0.0006,
            max_kernel_radius_px=23,
            radial_lut_steps=16,
        ),
        glare_halo=GlareHaloConfig(
            enabled=True,
            veiling_glare_vgi=0.055,
            veiling_glare_tint=(1.02, 1.0, 0.98),
            gsf_sigma_fracs=(0.008, 0.045, 0.22),
            gsf_weights=(0.30, 0.35, 0.35),
            uniform_floor_fraction=0.10,
            sa_halo_strength=0.18,
            sa_halo_radius_frac=0.011,
            sa_ring_prominence=0.55,
            loca_rgb_scale=(1.10, 1.0, 1.18),
            starburst_strength=0.028,
            starburst_blades=6,
            starburst_radius_frac=0.050,
            starburst_dispersion=0.18,
            starburst_rotation_deg=15.0,
            micro_scatter_strength=0.030,
            micro_scatter_radius_frac=0.035,
            excess_radiance_boost=0.75,
        ),
        ghosts_flares=GhostsFlaresConfig(
            enabled=True,
            render_ds_scale=4,
            source_threshold=0.82,
            excess_weight=1.35,
            ghost_paths=ghosts,
            arc_flares=arcs,
            cover_glass_halo_strength=0.035,
            cover_glass_halo_radius_frac=0.16,
            directional_wash_strength=0.025,
        ),
        vignetting=VignettingConfig(
            enabled=True,
            cos4_power=2.5,
            fov_half_angle_deg=28.0,
            mechanical_v2=0.11,
            mechanical_v4=0.065,
            edge_tint_rgb=(1.01, 1.0, 1.015),
        ),
    )


def _vintage_caustic_rainbow() -> LensProfile:
    ghosts = [
        _ghost(
            -0.92, 0.012, 0.0030, (0.72, 0.45, 1.05), "frft_ring", 8,
            ring_width=0.30, frft_rings=2.8,
            cats_eye_strength=0.35, field_falloff=0.25,
        ),
        _ghost(
            -1.55, 0.018, 0.0015, (0.45, 1.00, 0.72), "soft_halo", 8,
            ring_width=0.28, frft_rings=2.0,
            cats_eye_strength=0.30, field_falloff=0.30,
        ),
        _ghost(
            0.62, 0.010, 0.00125, (0.55, 0.90, 1.05), "ring", 8,
            ring_width=0.26, frft_rings=2.0,
            cats_eye_strength=0.35, field_falloff=0.25,
        ),
        _ghost(
            -2.00, 0.028, 0.00075, (1.00, 0.55, 0.75), "polygon", 8,
            ring_width=0.22, frft_rings=1.5,
            cats_eye_strength=0.40, field_falloff=0.40,
        ),
    ]
    caustics = CausticFlareConfig(
        enabled=True,
        n_wavelengths=17,
        wavelength_min_nm=425.0,
        wavelength_max_nm=665.0,
        dispersion_strength=1.0,
        intensity=0.34,
        max_sources=6,
        zone1_rho_start=0.12,
        zone1_rho_full=0.20,
        zone2_rho_start=0.12,
        zone2_rho_full=0.26,
        far_rho_fade_start=0.86,
        far_rho_fade_end=1.15,
        axial_orb_intensity=0.070,
        axial_orb_radius_frac=0.018,
        axial_orb_offset_frac=0.30,
        axial_orb_tint_rgb=(0.58, 0.34, 1.00),
        axial_glow_intensity=0.015,
        axial_glow_radius_frac=0.060,
        primary_rim_intensity=0.30,
        primary_interior_intensity=0.38,
        primary_center_scale=0.13,
        primary_radius_gain=1.02,
        primary_radial_dispersion=0.45,
        primary_rim_radial_dispersion=0.08,
        primary_rim_thickness_frac=0.018,
        primary_inner_decay_frac=0.18,
        primary_inner_eps_frac=0.035,
        primary_angular_span_deg=170.0,
        primary_angular_softness=0.60,
        primary_striation_strength=0.42,
        primary_striation_freqs=(6.0, 11.0, 17.0),
        primary_striation_phase_dispersion=1.4,
        primary_striation_radial_freq=3.0,
        primary_rim_mottle=0.30,
        radial_streaks_intensity=0.36,
        radial_streaks_radius_frac=0.74,
        radial_streaks_span_deg=220.0,
        radial_streaks_density=13.0,
        radial_streaks_dispersion=0.88,
        radial_streaks_breakup=0.76,
        radial_streaks_min_rho=0.12,
        outer_hoop_intensity=0.040,
        outer_hoop_center_scale=0.18,
        outer_hoop_radius_base=0.50,
        outer_hoop_radius_slope=0.30,
        outer_hoop_thickness_frac=0.140,
        outer_hoop_radial_dispersion=0.65,
        outer_hoop_angular_span_deg=100.0,
        outer_hoop_angular_softness=0.80,
        shell_intensity=0.14,
        shell_radius_frac=0.40,
        shell_rib_count=14,
        shell_angular_span_deg=150.0,
        shell_rib_sharpness=1.15,
        shell_dispersion=0.50,
        shell_inner_arc_frac=0.18,
        shell_min_rho=0.28,
        curtain_intensity=0.030,
        curtain_ribbon_count=5,
        curtain_ribbon_softness=1.6,
        curtain_radial_fade_rho=0.12,
        curtain_along_freq=2.0,
        curtain_angular_span_deg=150.0,
        curtain_dispersion=0.60,
        curtain_length_frac=0.95,
        curtain_min_rho=0.24,
        barrel_veil_intensity=0.035,
        barrel_veil_tint_rgb=(1.00, 0.30, 0.12),
        barrel_veil_radius_frac=0.88,
        barrel_veil_sigma_radial_frac=0.12,
        barrel_veil_sigma_angular_deg=40.0,
        barrel_veil_min_rho=0.32,
    )
    return LensProfile(
        name="vintage_caustic_rainbow",
        description=(
            "Classic wide-angle / compact retrofocus: zero starburst and zero "
            "micro-scatter, 2.5% veiling glare, gentle SA halo, compact violet "
            "axial orb plus small cyan/green coating ghosts, and a full "
            "17-wavelength off-axis caustic rainbow engine (razor warm fold "
            "rim, dappled feathered crescent, gossamer partial outer arc, "
            "soft ribbed shell, fanning rainbow ribbons, warm barrel veil)."
        ),
        optical_center=(0.5, 0.5),
        highlight_recovery_mode="reconstruct_color",
        aberrations=AberrationConfig(
            enabled=True,
            field_curvature_strength=0.0012,
            astigmatism_radial=0.0007,
            astigmatism_tangential=0.0016,
            coma_strength=0.0014,
            coma_fan_angle_deg=46.0,
            oblique_sa_ring=0.18,
            laca_r_shift=0.0009,
            laca_b_shift=-0.0008,
            laca_r_shift3=0.0004,
            laca_b_shift3=-0.0003,
            max_kernel_radius_px=23,
            radial_lut_steps=16,
        ),
        glare_halo=GlareHaloConfig(
            enabled=True,
            veiling_glare_vgi=0.025,
            veiling_glare_tint=(1.02, 1.0, 0.97),
            gsf_sigma_fracs=(0.008, 0.045, 0.22),
            gsf_weights=(0.30, 0.35, 0.35),
            uniform_floor_fraction=0.10,
            sa_halo_strength=0.06,
            sa_halo_radius_frac=0.010,
            sa_ring_prominence=0.35,
            loca_rgb_scale=(1.06, 1.0, 1.12),
            starburst_strength=0.0,
            starburst_blades=6,
            starburst_radius_frac=0.030,
            starburst_dispersion=0.10,
            starburst_rotation_deg=12.0,
            micro_scatter_strength=0.0,
            micro_scatter_radius_frac=0.020,
            excess_radiance_boost=0.45,
        ),
        ghosts_flares=GhostsFlaresConfig(
            enabled=True,
            render_ds_scale=4,
            source_threshold=0.86,
            excess_weight=0.85,
            ghost_paths=ghosts,
            arc_flares=[],
            cover_glass_halo_strength=0.012,
            cover_glass_halo_radius_frac=0.12,
            directional_wash_strength=0.012,
            caustic_flares=caustics,
        ),
        vignetting=VignettingConfig(
            enabled=True,
            cos4_power=2.5,
            fov_half_angle_deg=27.0,
            mechanical_v2=0.10,
            mechanical_v4=0.060,
            edge_tint_rgb=(1.010, 1.0, 0.995),
        ),
    )


def _identity_passthrough() -> LensProfile:
    return LensProfile(
        name="identity_passthrough",
        description=(
            "All optical defects disabled; pure debayer + highlight recovery + "
            "Linear DNG round-trip baseline."
        ),
        optical_center=(0.5, 0.5),
        highlight_recovery_mode="reconstruct_color",
        aberrations=AberrationConfig(enabled=False),
        glare_halo=GlareHaloConfig(
            enabled=False,
            veiling_glare_vgi=0.0,
            sa_halo_strength=0.0,
            starburst_strength=0.0,
            micro_scatter_strength=0.0,
            excess_radiance_boost=0.0,
        ),
        ghosts_flares=GhostsFlaresConfig(
            enabled=False,
            ghost_paths=[],
            arc_flares=[],
            cover_glass_halo_strength=0.0,
            directional_wash_strength=0.0,
        ),
        vignetting=VignettingConfig(enabled=False),
    )


_PRESET_BUILDERS = {
    "vintage_compact_1990s": _vintage_compact_1990s,
    "uncoated_1950s_triplet": _uncoated_1950s_triplet,
    "hazy_night_point_shoot": _hazy_night_point_shoot,
    "vintage_caustic_rainbow": _vintage_caustic_rainbow,
    "identity_passthrough": _identity_passthrough,
}

PRESET_NAMES = tuple(_PRESET_BUILDERS.keys())


def list_presets() -> list[str]:
    """Return the built-in preset names in stable order."""

    return list(PRESET_NAMES)


def get_preset(name: str) -> LensProfile:
    """Return a fresh :class:`LensProfile` for a built-in preset name."""

    key = str(name).strip().lower()
    if key not in _PRESET_BUILDERS:
        raise KeyError(
            f"unknown lens preset {name!r}; available: {', '.join(PRESET_NAMES)}"
        )
    return _PRESET_BUILDERS[key]()
