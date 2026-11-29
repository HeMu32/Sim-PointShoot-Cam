"""Continuous-spectrum off-axis caustic rainbow flares (no starburst).

Classic wide-angle / compact retrofocus and Double-Gauss lenses produce a very
specific family of *off-axis caustic* flares: a luminous C-shaped "ring of fire"
around the optical centre, a giant faint outer rainbow hoop, a ribbed prismatic shell
hugging the sun, sweeping striated rainbow curtains and a warm barrel-bounce veil on
the opposite frame edge.  None of those features is a diffraction spike.

This module renders that family from first principles in normalised polar
coordinates around the optical centre:

* **Strict rotational equivariance.**  Every field is a function of
  ``rho = |p - c| / R0``, ``phi = atan2(p - c)``, the source azimuth
  ``phi_s`` and the *relative* angle ``delta = phi - phi_s``.  Rotating the source
  around the centre therefore rotates the complete response exactly.
* **Continuous broadband dispersion.**  The optical field is integrated over
  ``N_lambda = 9`` wavelengths from 425 nm to 665 nm.  Each sample is mapped to
  camera-WB linear RGB by smooth, normalised spectral tristimulus curves whose
  column sums are exactly ``(1, 1, 1)``.  A wavelength-independent field is
  therefore neutral, while a dispersed field produces a genuine violet -> blue ->
  cyan -> green -> yellow -> orange -> red prismatic progression.
* **Physically ordered radial evolution.**  A compact axial violet orb appears
  near the centre, a razor-bright caustic crescent with a feathered, striated
  interior opens in the small/medium off-axis zone, and the outer hoop, ribbed shell,
  diagonal curtains and warm barrel veil take over farther off axis.
* **No starburst.**  The model contains no radial spikes, diffraction-star
  terms or angular impulse trains; the caustic ribs are finite multi-harmonic
  caustic sheet modulations, not spikes.

The renderer works on the same compact downsampled canvas as the ghost stage
(typically 1/4 resolution for 61 MP).  It allocates only a handful of single-channel
``float32`` planes, loops over wavelength and reuses buffers, and therefore stays
well below the 200 MB extra-VRAM budget.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Sequence

import cupy as cp
import numpy as np

from ..config import CausticFlareConfig
from ..light_source import LightSource, LightSourceField
from .coords import half_diagonal, optical_center_px

__all__ = ["render_caustic_flares", "spectral_response"]


_TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# Spectral response
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _cached_spectral_response(
    n_wavelengths: int,
    wavelength_min_nm: float,
    wavelength_max_nm: float,
) -> tuple[np.ndarray, np.ndarray]:
    wavelengths = np.linspace(
        float(wavelength_min_nm),
        float(wavelength_max_nm),
        int(n_wavelengths),
        dtype=np.float64,
    )
    # Smooth, overlapping tristimulus curves.  They are deliberately broad
    # enough to represent the continuous camera response, but narrow enough that
    # the violet / blue / cyan / green / yellow / orange / red sequence is
    # clearly visible after dispersion.
    red = np.exp(-0.5 * ((wavelengths - 608.0) / 56.0) ** 2)
    green = np.exp(-0.5 * ((wavelengths - 548.0) / 44.0) ** 2)
    blue = np.exp(-0.5 * ((wavelengths - 455.0) / 40.0) ** 2)
    weights = np.stack((red, green, blue), axis=-1)
    column_sums = np.maximum(weights.sum(axis=0, keepdims=True), 1e-9)
    weights = weights / column_sums
    return (
        wavelengths.astype(np.float32),
        weights.astype(np.float32),
    )


def spectral_response(
    n_wavelengths: int = 9,
    wavelength_min_nm: float = 425.0,
    wavelength_max_nm: float = 665.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(wavelengths_nm, weights)`` with ``weights.sum(0) == 1``.

    ``weights`` has shape ``(N_lambda, 3)`` and maps each spectral sample to
    linear camera-WB RGB.  The column sums are exactly one, so a
    wavelength-independent optical field integrates to neutral white.
    """

    n = int(max(3, n_wavelengths))
    lo = float(wavelength_min_nm)
    hi = float(wavelength_max_nm)
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        raise ValueError("invalid wavelength range")
    wavelengths, weights = _cached_spectral_response(n, lo, hi)
    return wavelengths.copy(), weights.copy()


# ---------------------------------------------------------------------------
# Small vectorised helpers
# ---------------------------------------------------------------------------


def _smoothstep(edge0: float, edge1: float, value: cp.ndarray) -> cp.ndarray:
    lo = float(edge0)
    hi = float(edge1)
    if hi <= lo:
        return (value >= cp.float32(hi)).astype(cp.float32)
    t = cp.clip(
        (value - cp.float32(lo)) / cp.float32(hi - lo),
        cp.float32(0.0),
        cp.float32(1.0),
    )
    return t * t * (cp.float32(3.0) - cp.float32(2.0) * t)


def _wrap_angle(angle: cp.ndarray) -> cp.ndarray:
    return cp.arctan2(cp.sin(angle), cp.cos(angle))


def _angular_window(
    delta: cp.ndarray,
    span_deg: float,
    softness: float,
) -> cp.ndarray:
    """C1 angular window in ``[0, 1]`` centred on ``delta == 0``.

    ``span_deg`` is the full angular width.  ``softness`` in ``[0, 1]`` shapes
    the falloff; it never introduces a hard angular edge.
    """

    half = max(1.0e-4, 0.5 * math.radians(float(span_deg)))
    q = cp.clip(cp.abs(delta) / cp.float32(half), cp.float32(0.0), cp.float32(1.0))
    power = max(0.20, min(3.0, float(softness) * 2.0 + 0.20))
    w = cp.power(cp.clip(cp.float32(1.0) - q * q, cp.float32(0.0), cp.float32(1.0)), cp.float32(power))
    return w * w * (cp.float32(3.0) - cp.float32(2.0) * w)


def _source_strength(source: LightSource) -> float:
    """Return the calibrated proportional flare weight of one source."""

    flare = float(getattr(source, "flare_strength", 0.0))
    if math.isfinite(flare) and flare > 0.0:
        return float(min(1.0, max(0.0, flare)))
    # Legacy synthetic sources that predate the calibrated estimator: use a
    # soft, linear flux response rather than the old square-root boost.
    flux = float(getattr(source, "estimated_flux", 0.0))
    if math.isfinite(flux) and flux > 0.0:
        return float(min(1.0, flux / 1000.0))
    peak = float(getattr(source, "peak_excess", 0.0))
    if math.isfinite(peak) and peak > 0.0:
        return float(min(1.0, peak / 25.0))
    return 0.0


def _source_rho_phi(
    source: LightSource,
    full_height: int,
    full_width: int,
    optical_center: tuple[float, float],
) -> tuple[float, float]:
    """Return source ``(rho, phi)`` in the full-resolution frame."""

    r0 = float(max(half_diagonal(full_height, full_width), 1.0))
    nx = float(getattr(source, "nx", 0.0))
    ny = float(getattr(source, "ny", 0.0))
    rho = float(math.hypot(nx, ny))
    if rho > 1.0e-9 and math.isfinite(rho):
        return rho, float(math.atan2(ny, nx))
    cx, cy = optical_center_px(full_height, full_width, optical_center)
    x = float(getattr(source, "x", cx))
    y = float(getattr(source, "y", cy))
    dx = x - cx
    dy = y - cy
    return float(math.hypot(dx, dy) / r0), float(math.atan2(dy, dx))


# ---------------------------------------------------------------------------
# Public renderer
# ---------------------------------------------------------------------------


def _render_caustic_python(
    light_field: LightSourceField | None,
    height: int,
    width: int,
    cfg: CausticFlareConfig | None = None,
    optical_center: tuple[float, float] = (0.5, 0.5),
    *,
    full_height: int | None = None,
    full_width: int | None = None,
    sources: Sequence[LightSource] | None = None,
) -> cp.ndarray:
    """Render the off-axis caustic rainbow flare layer.

    Parameters
    ----------
    light_field:
        Pluggable light-source field.  ``sources`` may be supplied explicitly
        instead, which is convenient for unit tests and manual overrides.
    height, width:
        Output canvas size (normally the ghost stage's downsampled canvas).
    cfg:
        :class:`~vintage_lens.config.CausticFlareConfig`; defaults are used when
        omitted.  When ``cfg.enabled`` is false an all-zero layer is returned.
    optical_center:
        Normalised ``(cx, cy)`` optical centre.
    full_height, full_width:
        Full-resolution dimensions used to normalise source positions.  When
        omitted the output canvas dimensions are used, which is exact for square
        test images and still correct when the source ``nx/ny`` are supplied.
    sources:
        Optional explicit source sequence.  When omitted ``light_field.sources`` is
        used.

    Returns
    -------
    cp.ndarray
        ``(height, width, 3)`` float32, finite and non-negative.
    """

    config = cfg if cfg is not None else CausticFlareConfig()
    h = int(height)
    w = int(width)
    if h < 1 or w < 1:
        raise ValueError("height and width must be positive")
    if not bool(config.enabled):
        return cp.zeros((h, w, 3), dtype=cp.float32)

    fh = int(full_height) if full_height is not None else h
    fw = int(full_width) if full_width is not None else w
    if fh < 1 or fw < 1:
        raise ValueError("full_height and full_width must be positive")

    if sources is None:
        sources = list(getattr(light_field, "sources", []) or [])
    else:
        sources = list(sources)

    layer = cp.zeros((h, w, 3), dtype=cp.float32)
    if not sources:
        return layer

    # Rank sources by calibrated strength and keep the strongest few.  This bounds
    # the cost on a scene with dozens of tiny speculars without changing the
    # physics of the dominant caustic source.
    ranked = sorted(
        (
            (_source_strength(source), source)
            for source in sources
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    max_sources = int(max(1, min(12, int(config.max_sources))))
    ranked = [(strength, source) for strength, source in ranked if strength > 0.0]
    ranked = ranked[:max_sources]
    if not ranked:
        return layer

    wavelengths, weights = spectral_response(
        config.n_wavelengths,
        config.wavelength_min_nm,
        config.wavelength_max_nm,
    )
    n_lambda = int(wavelengths.shape[0])
    spectral_u = (
        (wavelengths - 0.5 * (config.wavelength_min_nm + config.wavelength_max_nm))
        / max(1.0e-6, 0.5 * (config.wavelength_max_nm - config.wavelength_min_nm))
    ).astype(np.float32)
    spectral_u_gpu = cp.asarray(spectral_u, dtype=cp.float32)
    weights_gpu = cp.asarray(weights, dtype=cp.float32)

    # ---- canvas polar grid ------------------------------------------------
    cx, cy = optical_center_px(h, w, optical_center)
    yy, xx = cp.mgrid[0:h, 0:w].astype(cp.float32)
    r0_canvas = cp.float32(max(half_diagonal(h, w), 1.0))
    xr = (xx - cp.float32(cx)) / r0_canvas
    yr = (yy - cp.float32(cy)) / r0_canvas
    rho = cp.hypot(xr, yr)
    phi = cp.arctan2(yr, xr)

    global_intensity = float(max(0.0, config.intensity))
    if global_intensity <= 0.0:
        return layer

    for strength, source in ranked:
        rho_s, phi_s = _source_rho_phi(source, fh, fw, optical_center)
        if not (math.isfinite(rho_s) and math.isfinite(phi_s)):
            continue
        if rho_s <= 1.0e-6:
            # A source exactly on the optical axis has no off-axis caustic.
            continue

        sx = float(rho_s * math.cos(phi_s))
        sy = float(rho_s * math.sin(phi_s))
        cos_s = float(math.cos(phi_s))
        sin_s = float(math.sin(phi_s))
        source_weight = cp.float32(
            global_intensity * float(strength)
        )

        # Zone gates -------------------------------------------------------
        gate_primary = _smoothstep(
            config.zone1_rho_start, config.zone1_rho_full, cp.float32(rho_s)
        ) * (
            cp.float32(1.0)
            - _smoothstep(
                config.far_rho_fade_start,
                config.far_rho_fade_end,
                cp.float32(rho_s),
            )
        )
        gate_outer = _smoothstep(
            config.zone2_rho_start, config.zone2_rho_full, cp.float32(rho_s)
        )
        gate_shell = _smoothstep(
            config.shell_min_rho, config.shell_min_rho + 0.12, cp.float32(rho_s)
        )
        gate_curtain = _smoothstep(
            config.curtain_min_rho,
            config.curtain_min_rho + 0.12,
            cp.float32(rho_s),
        )
        gate_barrel = _smoothstep(
            config.barrel_veil_min_rho,
            config.barrel_veil_min_rho + 0.12,
            cp.float32(rho_s),
        )
        gate_axial = (
            cp.float32(1.0)
            - _smoothstep(0.10, 0.30, cp.float32(rho_s))
        )
        gate_streaks = _smoothstep(
            config.radial_streaks_min_rho,
            config.radial_streaks_min_rho + 0.14,
            cp.float32(rho_s),
        )

        # ---- primary crescent geometry (wavelength independent) ----------
        alpha1 = float(config.primary_center_scale)
        c1x = alpha1 * sx
        c1y = alpha1 * sy
        d1x = xr - cp.float32(c1x)
        d1y = yr - cp.float32(c1y)
        r1 = cp.hypot(d1x, d1y)
        delta1 = _wrap_angle(cp.arctan2(d1y, d1x) - cp.float32(phi_s))
        delta1_arc = _wrap_angle(
            cp.arctan2(d1y, d1x) - cp.float32(phi_s + math.pi)
        )
        angular1 = _angular_window(
            delta1_arc,
            config.primary_angular_span_deg,
            config.primary_angular_softness,
        )
        radius1_0 = float(
            max(1.0e-5, (1.0 - alpha1) * rho_s * config.primary_radius_gain)
        )
        eps1 = max(1.0e-6, config.primary_inner_eps_frac * radius1_0)
        inner_decay1 = max(1.0e-6, config.primary_inner_decay_frac * radius1_0)
        rim_width1 = max(
            1.0e-6, config.primary_rim_thickness_frac * radius1_0
        )
        rim_base = (
            cp.float32(config.primary_rim_intensity)
            * cp.float32(radius1_0)
            * angular1
            * cp.float32(gate_primary)
            * source_weight
        )
        interior_base = (
            cp.float32(config.primary_interior_intensity)
            * cp.float32(radius1_0)
            * angular1
            * cp.float32(gate_primary)
            * source_weight
        )
        rim_tint = cp.asarray(
            np.asarray((1.04, 1.00, 0.90), dtype=np.float32),
            dtype=cp.float32,
        )
        rim_profile = cp.exp(
            -cp.float32(0.5)
            * (
                (r1 - cp.float32(radius1_0))
                / cp.float32(rim_width1)
            )
            ** 2
        )
        rim_mottle_amp = float(config.primary_rim_mottle)
        rim_mottle_wave = cp.float32(0.5) + cp.float32(0.5) * (
            cp.float32(0.45) * cp.cos(cp.float32(9.0) * delta1 + cp.float32(0.5) * cp.sin(cp.float32(4.0) * delta1))
            + cp.float32(0.35) * cp.cos(cp.float32(17.3) * delta1 - cp.float32(0.9))
            + cp.float32(0.20) * cp.cos(cp.float32(29.7) * delta1 + cp.float32(1.4))
        )
        rim_mottle = (
            cp.float32(1.0 - rim_mottle_amp)
            + cp.float32(rim_mottle_amp)
            * (cp.float32(0.45) + cp.float32(0.55) * rim_mottle_wave)
        )
        warm_rim = (
            cp.float32(0.65)
            * rim_base
            * rim_profile
            * rim_mottle
            / cp.float32(radius1_0)
        )
        layer += warm_rim[..., None] * rim_tint[None, None, :]

        # ---- outer hoop geometry -------------------------------------
        alpha2 = float(config.outer_hoop_center_scale)
        c2x = alpha2 * sx
        c2y = alpha2 * sy
        d2x = xr - cp.float32(c2x)
        d2y = yr - cp.float32(c2y)
        r2 = cp.hypot(d2x, d2y)
        delta2 = _wrap_angle(cp.arctan2(d2y, d2x) - cp.float32(phi_s))
        angular2 = _angular_window(
            delta2,
            config.outer_hoop_angular_span_deg,
            config.outer_hoop_angular_softness,
        )
        radius2_0 = float(
            max(
                1.0e-4,
                config.outer_hoop_radius_base
                + config.outer_hoop_radius_slope * rho_s,
            )
        )
        outer_base = (
            cp.float32(config.outer_hoop_intensity)
            * cp.float32(radius2_0)
            * angular2
            * cp.float32(gate_outer)
            * source_weight
        )

        # ---- ribbed near-source shell geometry -------------------------
        d_sx = xr - cp.float32(sx)
        d_sy = yr - cp.float32(sy)
        r_shell = cp.hypot(d_sx, d_sy)
        delta_shell = _wrap_angle(
            cp.arctan2(d_sy, d_sx) - cp.float32(phi_s + math.pi)
        )
        angular_shell = _angular_window(
            delta_shell,
            config.shell_angular_span_deg,
            0.55,
        )
        shell_radius = float(
            max(1.0e-5, config.shell_radius_frac * rho_s)
        )
        shell_inner = cp.exp(
            -cp.float32(0.5)
            * (
                (r_shell - cp.float32(config.shell_inner_arc_frac * shell_radius))
                / cp.float32(max(1.0e-5, 0.10 * shell_radius))
            )
            ** 2
        )
        shell_fan = cp.exp(
            -cp.float32(0.5)
            * (
                (r_shell - cp.float32(0.62 * shell_radius))
                / cp.float32(max(1.0e-5, 0.42 * shell_radius))
            )
            ** 2
        )
        shell_inner_fade = _smoothstep(
            cp.float32(0.08 * shell_radius),
            cp.float32(0.28 * shell_radius),
            r_shell,
        )
        shell_base = (
            cp.float32(config.shell_intensity)
            * cp.float32(shell_radius)
            * angular_shell
            * shell_inner_fade
            * cp.float32(gate_shell)
            * source_weight
        )

        # ---- additive radial chromatic streaks radiating from source ----
        streak_radius = float(max(1.0e-4, config.radial_streaks_radius_frac))
        streak_ang_win = _angular_window(
            delta_shell,
            config.radial_streaks_span_deg,
            0.60,
        )
        # Organic broad angular cluster envelope so streaks fan out in natural
        # feathery sprays rather than uniform 360-degree umbrella spokes.
        streak_cluster = cp.float32(0.35) + cp.float32(0.65) * cp.power(
            cp.clip(
                cp.float32(0.5)
                + cp.float32(0.5)
                * cp.cos(
                    cp.float32(2.6) * delta_shell
                    + cp.float32(0.75) * cp.sin(cp.float32(1.9) * delta_shell)
                ),
                cp.float32(0.0),
                cp.float32(1.0),
            ),
            cp.float32(1.4),
        )
        streak_rn_geom = r_shell / cp.float32(streak_radius)
        streak_inner_fade = _smoothstep(
            cp.float32(0.10), cp.float32(0.32), streak_rn_geom
        )
        streak_decay_long = cp.exp(-cp.float32(1.35) * streak_rn_geom) * (
            cp.float32(1.0)
            - _smoothstep(cp.float32(0.72), cp.float32(1.18), streak_rn_geom)
        )
        streak_decay_short = cp.exp(-cp.float32(3.80) * streak_rn_geom)
        streak_env = (
            streak_inner_fade
            * streak_cluster
            * (
                streak_ang_win * streak_decay_long
                + cp.float32(0.14)
                * (cp.float32(1.0) - streak_ang_win)
                * streak_decay_short
            )
        )
        streaks_base = (
            cp.float32(config.radial_streaks_intensity)
            * streak_env
            * cp.float32(gate_streaks)
            * source_weight
        )

        # ---- broad soft fanning prismatic light ribbons ------------------
        theta_c = _wrap_angle(phi - cp.float32(phi_s + math.pi))
        along = rho * cp.cos(theta_c)
        across = rho * cp.sin(theta_c)
        curtain_radial_gate = _smoothstep(
            config.curtain_radial_fade_rho,
            2.5 * config.curtain_radial_fade_rho,
            rho,
        )
        curtain_env = _smoothstep(
            -rho_s - 0.15,
            -rho_s + 0.30,
            along,
        ) * (
            cp.float32(1.0)
            - _smoothstep(
                0.55 * config.curtain_length_frac,
                1.05 * config.curtain_length_frac,
                along,
            )
        )
        curtain_angular = _angular_window(
            theta_c,
            config.curtain_angular_span_deg,
            0.70,
        )
        curtain_base = (
            cp.float32(config.curtain_intensity)
            * curtain_env
            * curtain_angular
            * curtain_radial_gate
            * cp.float32(gate_curtain)
            * source_weight
        )

        # ---- opposite-edge warm barrel veil -----------------------------
        delta_opp = _wrap_angle(phi - cp.float32(phi_s + math.pi))
        veil_radial = cp.exp(
            -cp.float32(0.5)
            * (
                (rho - cp.float32(config.barrel_veil_radius_frac))
                / cp.float32(max(1.0e-4, config.barrel_veil_sigma_radial_frac))
            )
            ** 2
        )
        veil_angular = cp.exp(
            -cp.float32(0.5)
            * (
                delta_opp
                / cp.float32(
                    max(1.0e-4, math.radians(config.barrel_veil_sigma_angular_deg))
                )
            )
            ** 2
        )
        veil_rho_gate = _smoothstep(0.68, 0.82, rho)
        veil = (
            cp.float32(config.barrel_veil_intensity)
            * veil_radial
            * veil_angular
            * veil_rho_gate
            * cp.float32(gate_barrel)
            * source_weight
        )
        veil_tint = cp.asarray(
            np.asarray(config.barrel_veil_tint_rgb, dtype=np.float32)
            / max(1.0e-6, float(np.mean(config.barrel_veil_tint_rgb))),
            dtype=cp.float32,
        )
        layer += veil[..., None] * veil_tint[None, None, :]

        # ---- compact axial violet orb + soft glow -----------------------
        orb_center_x = -float(config.axial_orb_offset_frac) * sx
        orb_center_y = -float(config.axial_orb_offset_frac) * sy
        r_orb = cp.hypot(
            xr - cp.float32(orb_center_x),
            yr - cp.float32(orb_center_y),
        )
        orb_gate = gate_axial * cp.float32(strength)
        orb_tint = cp.asarray(
            np.asarray(config.axial_orb_tint_rgb, dtype=np.float32)
            / max(1.0e-6, float(np.mean(config.axial_orb_tint_rgb))),
            dtype=cp.float32,
        )
        glow_radius = max(1.0e-5, config.axial_glow_radius_frac)
        axial_glow = (
            cp.float32(config.axial_glow_intensity)
            * cp.exp(
                -cp.float32(0.5) * (rho / cp.float32(glow_radius)) ** 2
            )
            * orb_gate
        )
        layer += axial_glow[..., None] * orb_tint[None, None, :]

        # ---- wavelength integration ----------------------------------
        for index in range(n_lambda):
            u = float(spectral_u_gpu[index])
            disp = float(config.dispersion_strength) * u
            rgb_weight = weights_gpu[index]

            # Warm-white razor fold rim + subtle chromatic fringing -------
            rim_radius = radius1_0 * (
                1.0 + config.primary_rim_radial_dispersion * disp
            )
            rim_profile_l = cp.exp(
                -cp.float32(0.5)
                * (
                    (r1 - cp.float32(rim_radius))
                    / cp.float32(rim_width1)
                )
                ** 2
            )
            rim_mottle_l_wave = cp.float32(0.5) + cp.float32(0.5) * (
                cp.float32(0.55)
                * cp.cos(cp.float32(9.0) * delta1 + cp.float32(1.4 * disp))
                + cp.float32(0.45)
                * cp.cos(cp.float32(17.3) * delta1 - cp.float32(0.9) + cp.float32(2.1 * disp))
            )
            rim_mottle_l = (
                cp.float32(1.0 - rim_mottle_amp)
                + cp.float32(rim_mottle_amp)
                * (cp.float32(0.35) + cp.float32(0.65) * rim_mottle_l_wave)
            )
            rim_chroma = (
                cp.float32(0.55)
                * rim_base
                * rim_profile_l
                * rim_mottle_l
                / cp.float32(radius1_0)
            )

            # Feathered dappled rainbow caustic interior --------------------
            interior_radius = radius1_0 * (
                1.0 + config.primary_radial_dispersion * disp
            )
            inside_d = cp.maximum(
                cp.float32(interior_radius) - r1, cp.float32(0.0)
            )
            inside = cp.sqrt(
                cp.float32(eps1)
                / (inside_d + cp.float32(eps1))
            ) * cp.exp(-inside_d / cp.float32(inner_decay1))
            inside *= (
                cp.float32(1.0)
                - _smoothstep(
                    cp.float32(0.92 * interior_radius),
                    cp.float32(1.01 * interior_radius),
                    r1,
                )
            )
            radial_mod1 = cp.cos(
                cp.float32(config.primary_striation_radial_freq)
                * (r1 / cp.float32(radius1_0))
                - cp.float32(1.5) * delta1
                + cp.float32(config.primary_striation_phase_dispersion * u)
            )
            petal1 = cp.cos(
                cp.float32(config.primary_striation_freqs[0]) * delta1
            ) * cp.cos(radial_mod1)
            petal2 = cp.cos(
                cp.float32(config.primary_striation_freqs[1]) * delta1
            ) * cp.cos(cp.float32(1.7) * radial_mod1 + cp.float32(0.8))
            petal3 = cp.cos(
                cp.float32(config.primary_striation_freqs[2]) * delta1
            ) * cp.cos(cp.float32(2.3) * radial_mod1 + cp.float32(1.7))
            ribs = cp.float32(0.5) + cp.float32(0.5) * (
                cp.float32(0.50) * petal1
                + cp.float32(0.30) * petal2
                + cp.float32(0.20) * petal3
            )
            ribs = cp.clip(ribs, cp.float32(0.0), cp.float32(1.0))
            striation = (
                cp.float32(1.0)
                - cp.float32(config.primary_striation_strength)
                + cp.float32(config.primary_striation_strength) * ribs
            )
            interior = (
                interior_base
                * inside
                * striation
                / cp.float32(interior_radius)
            )
            primary = rim_chroma + interior

            # Gossamer partial outer rainbow arc -----------------------------
            radius2 = radius2_0 * (
                1.0 + config.outer_hoop_radial_dispersion * disp
            )
            radial2 = cp.exp(
                -cp.float32(0.5)
                * (
                    (r2 - cp.float32(radius2))
                    / cp.float32(
                        max(
                            1.0e-5,
                            config.outer_hoop_thickness_frac * radius2,
                        )
                    )
                )
                ** 2
            )
            outer = outer_base * radial2 / cp.float32(radius2)

            # Soft glowing ribbed near-source shell --------------------------
            shell_radius_l = shell_radius * (
                1.0 + config.shell_dispersion * disp
            )
            inner_l = cp.exp(
                -cp.float32(0.5)
                * (
                    (r_shell - cp.float32(config.shell_inner_arc_frac * shell_radius_l))
                    / cp.float32(max(1.0e-5, 0.10 * shell_radius_l))
                )
                ** 2
            )
            fan_l = cp.exp(
                -cp.float32(0.5)
                * (
                    (r_shell - cp.float32(0.62 * shell_radius_l))
                    / cp.float32(max(1.0e-5, 0.42 * shell_radius_l))
                )
                ** 2
            )
            shell_radial = cp.float32(0.65) + cp.float32(0.35) * cp.cos(
                cp.float32(2.0)
                * (r_shell / cp.float32(shell_radius_l))
                - cp.float32(0.8) * delta_shell
                + cp.float32(0.7 * config.shell_dispersion * u)
            )
            rib_phase = (
                config.shell_rib_count * delta_shell
                + 0.65 * config.shell_dispersion * u
            )
            rib = (
                cp.float32(0.50)
                + cp.float32(0.50)
                * (
                    cp.float32(0.65) * cp.cos(rib_phase)
                    + cp.float32(0.35)
                    * cp.cos(cp.float32(1.6) * rib_phase + cp.float32(0.9))
                )
            )
            rib = cp.clip(
                cp.float32(0.55) + cp.float32(0.45) * rib,
                cp.float32(0.0),
                cp.float32(1.0),
            )
            rib = cp.power(
                rib,
                cp.float32(1.0 / max(1.0, config.shell_rib_sharpness)),
            )
            shell = (
                shell_base
                * (
                    cp.float32(0.65) * inner_l
                    + cp.float32(0.50) * fan_l * rib * shell_radial
                )
                / cp.float32(shell_radius_l)
            )

            # Broad soft fanning prismatic light ribbons ---------------------
            ribbon_phase = (
                config.curtain_ribbon_count * theta_c
                + config.curtain_along_freq * along
                + 0.60 * config.curtain_dispersion * u
            )
            ribbon = (
                cp.float32(0.50)
                + cp.float32(0.50)
                * (
                    cp.float32(0.65) * cp.cos(ribbon_phase)
                    + cp.float32(0.35)
                    * cp.cos(cp.float32(1.6) * ribbon_phase + cp.float32(0.9))
                )
            )
            ribbon = cp.clip(
                cp.float32(0.55) + cp.float32(0.45) * ribbon,
                cp.float32(0.0),
                cp.float32(1.0),
            )
            ribbon = cp.power(
                ribbon,
                cp.float32(1.0 / max(1.0, config.curtain_ribbon_softness)),
            )
            curtain = curtain_base * ribbon

            # Compact axial orb (spectrally dispersed) --------------------------
            orb_radius = max(
                1.0e-6,
                config.axial_orb_radius_frac * (1.0 + 0.25 * disp),
            )
            orb = (
                cp.float32(config.axial_orb_intensity)
                * cp.exp(
                    -cp.float32(0.5)
                    * (r_orb / cp.float32(orb_radius)) ** 2
                )
                * orb_gate
            )

            # Additive radial chromatic streaks radiating from source --------
            # Strong angular + radial spectral phase dispersion ensures every
            # feathery streak separates into vivid rainbow colors rather than
            # averaging to achromatic white spokes.
            disp_s = config.radial_streaks_dispersion * disp
            theta_s = delta_shell + cp.float32(0.08 * disp_s) * cp.sin(
                cp.float32(2.0) * delta_shell
            )
            k_ang = cp.float32(config.radial_streaks_density)
            a1 = cp.cos(
                k_ang * theta_s
                + cp.float32(2.35 * disp_s)
                + cp.float32(0.40) * cp.sin(cp.float32(3.0) * theta_s)
            )
            a2 = cp.cos(
                cp.float32(1.618) * k_ang * theta_s
                + cp.float32(3.40 * disp_s + 1.15)
                + cp.float32(0.30) * cp.sin(cp.float32(5.0) * theta_s)
            )
            a3 = cp.cos(
                cp.float32(2.732) * k_ang * theta_s
                + cp.float32(4.60 * disp_s - 0.75)
            )
            a4 = cp.cos(
                cp.float32(4.170) * k_ang * theta_s
                - cp.float32(3.10 * disp_s)
                + cp.float32(2.10)
            )
            ray_raw = (
                cp.float32(0.34) * a1
                + cp.float32(0.28) * a2
                + cp.float32(0.22) * a3
                + cp.float32(0.16) * a4
            )
            ray_ridge = cp.power(
                cp.clip(
                    cp.float32(0.5) + cp.float32(0.5) * ray_raw,
                    cp.float32(0.0),
                    cp.float32(1.0),
                ),
                cp.float32(2.4),
            )
            r_n_disp = r_shell / cp.float32(
                max(1.0e-4, streak_radius * math.exp(0.52 * disp_s))
            )
            p1 = cp.cos(
                cp.float32(13.0) * r_n_disp
                + cp.float32(2.6) * cp.sin(cp.float32(5.0) * theta_s)
                + cp.float32(2.8 * disp_s)
            )
            p2 = cp.cos(
                cp.float32(22.5) * r_n_disp
                - cp.float32(2.2) * cp.cos(cp.float32(8.0) * theta_s)
                + cp.float32(3.9 * disp_s + 0.7)
            )
            p3 = cp.cos(
                cp.float32(36.0) * r_n_disp
                + cp.float32(3.4) * cp.sin(cp.float32(13.0) * theta_s)
                + cp.float32(5.1 * disp_s + 1.9)
            )
            dapple = cp.clip(
                cp.float32(0.5)
                + cp.float32(0.5)
                * (
                    cp.float32(0.46) * p1
                    + cp.float32(0.34) * p2
                    + cp.float32(0.20) * p3
                ),
                cp.float32(0.0),
                cp.float32(1.0),
            )
            seg = cp.float32(1.0 - config.radial_streaks_breakup) + cp.float32(
                config.radial_streaks_breakup
            ) * (
                cp.float32(0.05)
                + cp.float32(0.95) * cp.power(dapple, cp.float32(2.3))
            )
            radial_streaks = streaks_base * ray_ridge * seg

            field = primary + outer + shell + curtain + orb + radial_streaks
            layer += field[..., None] * rgb_weight[None, None, :]

    cp.nan_to_num(layer, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    cp.maximum(layer, 0.0, out=layer)
    return layer
# ---------------------------------------------------------------------------
# CUDA RawKernel fast path
# ---------------------------------------------------------------------------

_PARAM_NAMES = (
    "intensity",
    "dispersion_strength",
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
    "primary_striation_freqs_0",
    "primary_striation_freqs_1",
    "primary_striation_freqs_2",
    "primary_striation_phase_dispersion",
    "primary_striation_radial_freq",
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
    "shell_rib_count",
    "shell_angular_span_deg",
    "shell_rib_sharpness",
    "shell_dispersion",
    "shell_inner_arc_frac",
    "shell_min_rho",
    "curtain_intensity",
    "curtain_ribbon_count",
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
    "axial_orb_tint_r",
    "axial_orb_tint_g",
    "axial_orb_tint_b",
    "barrel_veil_tint_r",
    "barrel_veil_tint_g",
    "barrel_veil_tint_b",
    "primary_rim_mottle",
    "radial_streaks_intensity",
    "radial_streaks_radius_frac",
    "radial_streaks_span_deg",
    "radial_streaks_density",
    "radial_streaks_dispersion",
    "radial_streaks_breakup",
    "radial_streaks_min_rho",
)

_PARAM_INDEX = {name: index for index, name in enumerate(_PARAM_NAMES)}


def _params_vector(config: CausticFlareConfig) -> np.ndarray:
    orb = np.asarray(config.axial_orb_tint_rgb, dtype=np.float64)
    orb = orb / max(float(orb.mean()), 1.0e-6)
    veil = np.asarray(config.barrel_veil_tint_rgb, dtype=np.float64)
    veil = veil / max(float(veil.mean()), 1.0e-6)
    special = {
        "primary_striation_freqs_0": float(config.primary_striation_freqs[0]),
        "primary_striation_freqs_1": float(config.primary_striation_freqs[1]),
        "primary_striation_freqs_2": float(config.primary_striation_freqs[2]),
        "axial_orb_tint_r": float(orb[0]),
        "axial_orb_tint_g": float(orb[1]),
        "axial_orb_tint_b": float(orb[2]),
        "barrel_veil_tint_r": float(veil[0]),
        "barrel_veil_tint_g": float(veil[1]),
        "barrel_veil_tint_b": float(veil[2]),
    }
    values = [
        special[name] if name in special else float(getattr(config, name))
        for name in _PARAM_NAMES
    ]
    return np.asarray(values, dtype=np.float32)


_CUDA_SOURCE = r"""
#define P_INTENSITY 0
#define P_DISPERSION 1
#define P_ZONE1_START 2
#define P_ZONE1_FULL 3
#define P_ZONE2_START 4
#define P_ZONE2_FULL 5
#define P_FAR_START 6
#define P_FAR_END 7
#define P_ORB_INTENSITY 8
#define P_ORB_RADIUS 9
#define P_ORB_OFFSET 10
#define P_GLOW_INTENSITY 11
#define P_GLOW_RADIUS 12
#define P_PRIMARY_RIM_INTENSITY 13
#define P_PRIMARY_INTERIOR_INTENSITY 14
#define P_PRIMARY_CENTER 15
#define P_PRIMARY_GAIN 16
#define P_PRIMARY_RADIAL_DISP 17
#define P_PRIMARY_RIM_RADIAL_DISP 18
#define P_PRIMARY_RIM_THICK 19
#define P_PRIMARY_DECAY 20
#define P_PRIMARY_EPS 21
#define P_PRIMARY_SPAN 22
#define P_PRIMARY_SOFT 23
#define P_PRIMARY_STRIATION 24
#define P_STRIATION_F0 25
#define P_STRIATION_F1 26
#define P_STRIATION_F2 27
#define P_STRIATION_PHASE_DISP 28
#define P_STRIATION_RADIAL_FREQ 29
#define P_OUTER_INTENSITY 30
#define P_OUTER_CENTER 31
#define P_OUTER_RADIUS_BASE 32
#define P_OUTER_RADIUS_SLOPE 33
#define P_OUTER_THICK 34
#define P_OUTER_RADIAL_DISP 35
#define P_OUTER_SPAN 36
#define P_OUTER_SOFT 37
#define P_SHELL_INTENSITY 38
#define P_SHELL_RADIUS 39
#define P_SHELL_RIBS 40
#define P_SHELL_SPAN 41
#define P_SHELL_SHARPNESS 42
#define P_SHELL_DISP 43
#define P_SHELL_INNER_ARC 44
#define P_SHELL_MIN_RHO 45
#define P_CURTAIN_INTENSITY 46
#define P_CURTAIN_RIBBONS 47
#define P_CURTAIN_SOFTNESS 48
#define P_CURTAIN_RADIAL_FADE 49
#define P_CURTAIN_ALONG_FREQ 50
#define P_CURTAIN_SPAN 51
#define P_CURTAIN_DISP 52
#define P_CURTAIN_LENGTH 53
#define P_CURTAIN_MIN_RHO 54
#define P_VEIL_INTENSITY 55
#define P_VEIL_RADIUS 56
#define P_VEIL_SIGMA_R 57
#define P_VEIL_SIGMA_A 58
#define P_VEIL_MIN_RHO 59
#define P_ORB_TINT_R 60
#define P_ORB_TINT_G 61
#define P_ORB_TINT_B 62
#define P_VEIL_TINT_R 63
#define P_VEIL_TINT_G 64
#define P_VEIL_TINT_B 65
#define P_PRIMARY_RIM_MOTTLE 66
#define P_STREAKS_INTENSITY 67
#define P_STREAKS_RADIUS 68
#define P_STREAKS_SPAN 69
#define P_STREAKS_DENSITY 70
#define P_STREAKS_DISP 71
#define P_STREAKS_BREAKUP 72
#define P_STREAKS_MIN_RHO 73

__device__ __forceinline__ float cf_clamp(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

__device__ __forceinline__ float cf_smoothstep(float e0, float e1, float x) {
    if (e1 <= e0) {
        return x >= e1 ? 1.0f : 0.0f;
    }
    float t = cf_clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ float cf_wrap_angle(float a) {
    return atan2f(sinf(a), cosf(a));
}

__device__ __forceinline__ float cf_angular_window(
    float delta, float span_deg, float softness
) {
    float half = 0.5f * span_deg * 0.017453292519943295f;
    if (half < 1.0e-4f) {
        half = 1.0e-4f;
    }
    float q = cf_clamp(fabsf(delta) / half, 0.0f, 1.0f);
    float power = cf_clamp(softness * 2.0f + 0.20f, 0.20f, 3.0f);
    float base = cf_clamp(1.0f - q * q, 0.0f, 1.0f);
    float w = powf(base, power);
    return w * w * (3.0f - 2.0f * w);
}

extern "C" __global__ void caustic_flare_kernel(
    const float* __restrict__ src_rho,
    const float* __restrict__ src_phi,
    const float* __restrict__ src_strength,
    const float* __restrict__ spec_u,
    const float* __restrict__ spec_w,
    const float* __restrict__ params,
    float* __restrict__ out,
    int h,
    int w,
    int n_src,
    int n_lambda,
    float cx,
    float cy,
    float r0
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= h * w) {
        return;
    }
    int y = idx / w;
    int x = idx - y * w;
    float xr = ((float)x - cx) / r0;
    float yr = ((float)y - cy) / r0;
    float rho = sqrtf(xr * xr + yr * yr);
    float phi = atan2f(yr, xr);
    float out0 = 0.0f;
    float out1 = 0.0f;
    float out2 = 0.0f;

    for (int s = 0; s < n_src; ++s) {
        float rho_s = src_rho[s];
        float phi_s = src_phi[s];
        float strength = src_strength[s] * params[P_INTENSITY];
        if (rho_s <= 1.0e-6f || strength <= 0.0f) {
            continue;
        }
        float sx = rho_s * cosf(phi_s);
        float sy = rho_s * sinf(phi_s);

        float gate_primary = cf_smoothstep(
            params[P_ZONE1_START], params[P_ZONE1_FULL], rho_s
        ) * (
            1.0f - cf_smoothstep(
                params[P_FAR_START], params[P_FAR_END], rho_s
            )
        );
        float gate_outer = cf_smoothstep(
            params[P_ZONE2_START], params[P_ZONE2_FULL], rho_s
        );
        float gate_shell = cf_smoothstep(
            params[P_SHELL_MIN_RHO], params[P_SHELL_MIN_RHO] + 0.12f, rho_s
        );
        float gate_curtain = cf_smoothstep(
            params[P_CURTAIN_MIN_RHO], params[P_CURTAIN_MIN_RHO] + 0.12f, rho_s
        );
        float gate_barrel = cf_smoothstep(
            params[P_VEIL_MIN_RHO], params[P_VEIL_MIN_RHO] + 0.12f, rho_s
        );
        float gate_axial = 1.0f - cf_smoothstep(0.10f, 0.30f, rho_s);
        float gate_streaks = cf_smoothstep(
            params[P_STREAKS_MIN_RHO], params[P_STREAKS_MIN_RHO] + 0.14f, rho_s
        );

        // Primary crescent geometry.
        float alpha1 = params[P_PRIMARY_CENTER];
        float c1x = alpha1 * sx;
        float c1y = alpha1 * sy;
        float d1x = xr - c1x;
        float d1y = yr - c1y;
        float r1 = sqrtf(d1x * d1x + d1y * d1y);
        float delta1 = cf_wrap_angle(atan2f(d1y, d1x) - phi_s);
        float delta1_arc = cf_wrap_angle(
            atan2f(d1y, d1x) - (phi_s + 3.14159265358979323846f)
        );
        float angular1 = cf_angular_window(
            delta1_arc, params[P_PRIMARY_SPAN], params[P_PRIMARY_SOFT]
        );
        float radius1_0 = (1.0f - alpha1) * rho_s * params[P_PRIMARY_GAIN];
        radius1_0 = fmaxf(radius1_0, 1.0e-5f);
        float eps1 = fmaxf(params[P_PRIMARY_EPS] * radius1_0, 1.0e-6f);
        float decay1 = fmaxf(params[P_PRIMARY_DECAY] * radius1_0, 1.0e-6f);
        float rim_width1 = fmaxf(
            params[P_PRIMARY_RIM_THICK] * radius1_0, 1.0e-6f
        );
        float rim_base = params[P_PRIMARY_RIM_INTENSITY] * radius1_0
            * angular1 * gate_primary * strength;
        float interior_base = params[P_PRIMARY_INTERIOR_INTENSITY] * radius1_0
            * angular1 * gate_primary * strength;
        float rim_profile = expf(
            -0.5f * powf((r1 - radius1_0) / rim_width1, 2.0f)
        );
        float rim_mottle_amp = params[P_PRIMARY_RIM_MOTTLE];
        float rim_mottle_wave = 0.5f + 0.5f * (
            0.45f * cosf(9.0f * delta1 + 0.5f * sinf(4.0f * delta1))
            + 0.35f * cosf(17.3f * delta1 - 0.9f)
            + 0.20f * cosf(29.7f * delta1 + 1.4f)
        );
        float rim_mottle = (1.0f - rim_mottle_amp)
            + rim_mottle_amp * (0.45f + 0.55f * rim_mottle_wave);
        float warm_rim = 0.65f * rim_base * rim_profile * rim_mottle / radius1_0;
        out0 += warm_rim * 1.04f;
        out1 += warm_rim * 1.00f;
        out2 += warm_rim * 0.90f;

        // Outer hoop geometry.
        float alpha2 = params[P_OUTER_CENTER];
        float c2x = alpha2 * sx;
        float c2y = alpha2 * sy;
        float d2x = xr - c2x;
        float d2y = yr - c2y;
        float r2 = sqrtf(d2x * d2x + d2y * d2y);
        float delta2 = cf_wrap_angle(atan2f(d2y, d2x) - phi_s);
        float angular2 = cf_angular_window(
            delta2, params[P_OUTER_SPAN], params[P_OUTER_SOFT]
        );
        float radius2_0 = fmaxf(
            params[P_OUTER_RADIUS_BASE] + params[P_OUTER_RADIUS_SLOPE] * rho_s,
            1.0e-4f
        );
        float outer_base = params[P_OUTER_INTENSITY] * radius2_0
            * angular2 * gate_outer * strength;

        // Near-source ribbed shell geometry.
        float dsx = xr - sx;
        float dsy = yr - sy;
        float r_shell = sqrtf(dsx * dsx + dsy * dsy);
        float delta_shell = cf_wrap_angle(
            atan2f(dsy, dsx) - (phi_s + 3.14159265358979323846f)
        );
        float angular_shell = cf_angular_window(
            delta_shell, params[P_SHELL_SPAN], 0.55f
        );
        float shell_radius = fmaxf(params[P_SHELL_RADIUS] * rho_s, 1.0e-5f);
        float shell_inner_fade = cf_smoothstep(
            0.08f * shell_radius, 0.28f * shell_radius, r_shell
        );
        float shell_base = params[P_SHELL_INTENSITY] * shell_radius
            * angular_shell * shell_inner_fade * gate_shell * strength;

        // Additive radial chromatic streaks radiating outward from source.
        float streak_radius = fmaxf(params[P_STREAKS_RADIUS], 1.0e-4f);
        float streak_ang_win = cf_angular_window(
            delta_shell, params[P_STREAKS_SPAN], 0.60f
        );
        float streak_cluster = 0.35f + 0.65f * powf(
            cf_clamp(
                0.5f + 0.5f * cosf(
                    2.6f * delta_shell + 0.75f * sinf(1.9f * delta_shell)
                ),
                0.0f,
                1.0f
            ),
            1.4f
        );
        float streak_rn_geom = r_shell / streak_radius;
        float streak_inner_fade = cf_smoothstep(0.10f, 0.32f, streak_rn_geom);
        float streak_decay_long = expf(-1.35f * streak_rn_geom) * (
            1.0f - cf_smoothstep(0.72f, 1.18f, streak_rn_geom)
        );
        float streak_decay_short = expf(-3.80f * streak_rn_geom);
        float streak_env = streak_inner_fade * streak_cluster * (
            streak_ang_win * streak_decay_long
            + 0.14f * (1.0f - streak_ang_win) * streak_decay_short
        );
        float streaks_base = params[P_STREAKS_INTENSITY] * streak_env
            * gate_streaks * strength;

        // Broad soft fanning prismatic light ribbons.
        float theta_c = cf_wrap_angle(
            phi - (phi_s + 3.14159265358979323846f)
        );
        float along = rho * cosf(theta_c);
        float across = rho * sinf(theta_c);
        float curtain_radial_gate = cf_smoothstep(
            params[P_CURTAIN_RADIAL_FADE],
            2.5f * params[P_CURTAIN_RADIAL_FADE],
            rho
        );
        float curtain_env = cf_smoothstep(
            -rho_s - 0.15f, -rho_s + 0.30f, along
        ) * (
            1.0f - cf_smoothstep(
                0.55f * params[P_CURTAIN_LENGTH],
                1.05f * params[P_CURTAIN_LENGTH],
                along
            )
        );
        float curtain_angular = cf_angular_window(
            theta_c, params[P_CURTAIN_SPAN], 0.70f
        );
        float curtain_base = params[P_CURTAIN_INTENSITY] * curtain_env
            * curtain_angular * curtain_radial_gate * gate_curtain * strength;

        // Warm barrel veil.
        float delta_opp = cf_wrap_angle(
            phi - (phi_s + 3.14159265358979323846f)
        );
        float veil_radial = expf(
            -0.5f * powf(
                (rho - params[P_VEIL_RADIUS])
                / fmaxf(params[P_VEIL_SIGMA_R], 1.0e-4f),
                2.0f
            )
        );
        float veil_angular = expf(
            -0.5f * powf(
                delta_opp
                / fmaxf(
                    params[P_VEIL_SIGMA_A] * 0.017453292519943295f,
                    1.0e-4f
                ),
                2.0f
            )
        );
        float veil_rho_gate = cf_smoothstep(0.68f, 0.82f, rho);
        float veil = params[P_VEIL_INTENSITY] * veil_radial
            * veil_angular * veil_rho_gate * gate_barrel * strength;
        out0 += veil * params[P_VEIL_TINT_R];
        out1 += veil * params[P_VEIL_TINT_G];
        out2 += veil * params[P_VEIL_TINT_B];

        // Compact axial violet orb and soft glow.
        float orb_center_x = -params[P_ORB_OFFSET] * sx;
        float orb_center_y = -params[P_ORB_OFFSET] * sy;
        float orb_dx = xr - orb_center_x;
        float orb_dy = yr - orb_center_y;
        float r_orb = sqrtf(orb_dx * orb_dx + orb_dy * orb_dy);
        float orb_gate = gate_axial * strength;
        float glow_radius = fmaxf(params[P_GLOW_RADIUS], 1.0e-5f);
        float axial_glow = params[P_GLOW_INTENSITY] * expf(
            -0.5f * powf(rho / glow_radius, 2.0f)
        ) * orb_gate;
        out0 += axial_glow * params[P_ORB_TINT_R];
        out1 += axial_glow * params[P_ORB_TINT_G];
        out2 += axial_glow * params[P_ORB_TINT_B];

        // Continuous spectral integration.
        for (int j = 0; j < n_lambda; ++j) {
            float u = spec_u[j];
            float disp = params[P_DISPERSION] * u;
            float w0 = spec_w[j * 3 + 0];
            float w1 = spec_w[j * 3 + 1];
            float w2 = spec_w[j * 3 + 2];

            // Warm-white razor fold rim with subtle fringing.
            float rim_radius = radius1_0
                * (1.0f + params[P_PRIMARY_RIM_RADIAL_DISP] * disp);
            float rim_profile_l = expf(
                -0.5f * powf((r1 - rim_radius) / rim_width1, 2.0f)
            );
            float rim_mottle_l_wave = 0.5f + 0.5f * (
                0.55f * cosf(9.0f * delta1 + 1.4f * disp)
                + 0.45f * cosf(17.3f * delta1 - 0.9f + 2.1f * disp)
            );
            float rim_mottle_l = (1.0f - rim_mottle_amp)
                + rim_mottle_amp * (0.35f + 0.65f * rim_mottle_l_wave);
            float rim_chroma = 0.55f * rim_base * rim_profile_l
                * rim_mottle_l / radius1_0;

            // Feathered dappled rainbow caustic interior.
            float interior_radius = radius1_0
                * (1.0f + params[P_PRIMARY_RADIAL_DISP] * disp);
            float inside_d = fmaxf(interior_radius - r1, 0.0f);
            float inside = sqrtf(eps1 / (inside_d + eps1))
                * expf(-inside_d / decay1);
            inside *= 1.0f - cf_smoothstep(
                0.92f * interior_radius, 1.01f * interior_radius, r1
            );
            float radial_mod1 = cosf(
                params[P_STRIATION_RADIAL_FREQ] * (r1 / radius1_0)
                - 1.5f * delta1
                + params[P_STRIATION_PHASE_DISP] * u
            );
            float petal1 = cosf(params[P_STRIATION_F0] * delta1)
                * cosf(radial_mod1);
            float petal2 = cosf(params[P_STRIATION_F1] * delta1)
                * cosf(1.7f * radial_mod1 + 0.8f);
            float petal3 = cosf(params[P_STRIATION_F2] * delta1)
                * cosf(2.3f * radial_mod1 + 1.7f);
            float ribs = 0.5f + 0.5f * (
                0.50f * petal1 + 0.30f * petal2 + 0.20f * petal3
            );
            ribs = cf_clamp(ribs, 0.0f, 1.0f);
            float striation = (1.0f - params[P_PRIMARY_STRIATION])
                + params[P_PRIMARY_STRIATION] * ribs;
            float interior = interior_base * inside * striation
                / interior_radius;
            float primary = rim_chroma + interior;

            // Gossamer partial outer rainbow arc.
            float radius2 = radius2_0
                * (1.0f + params[P_OUTER_RADIAL_DISP] * disp);
            float radial2 = expf(
                -0.5f * powf(
                    (r2 - radius2)
                    / fmaxf(params[P_OUTER_THICK] * radius2, 1.0e-5f),
                    2.0f
                )
            );
            float outer = outer_base * radial2 / radius2;

            // Soft glowing ribbed near-source shell.
            float shell_radius_l = shell_radius
                * (1.0f + params[P_SHELL_DISP] * disp);
            float inner_l = expf(
                -0.5f * powf(
                    (r_shell - params[P_SHELL_INNER_ARC] * shell_radius_l)
                    / fmaxf(0.10f * shell_radius_l, 1.0e-5f),
                    2.0f
                )
            );
            float fan_l = expf(
                -0.5f * powf(
                    (r_shell - 0.62f * shell_radius_l)
                    / fmaxf(0.42f * shell_radius_l, 1.0e-5f),
                    2.0f
                )
            );
            float shell_radial = 0.65f + 0.35f * cosf(
                2.0f * (r_shell / shell_radius_l)
                - 0.8f * delta_shell
                + 0.7f * params[P_SHELL_DISP] * u
            );
            float rib_phase = (
                params[P_SHELL_RIBS] * delta_shell
                + 0.65f * params[P_SHELL_DISP] * u
            );
            float rib = 0.50f + 0.50f * (
                0.65f * cosf(rib_phase)
                + 0.35f * cosf(1.6f * rib_phase + 0.9f)
            );
            rib = cf_clamp(0.55f + 0.45f * rib, 0.0f, 1.0f);
            rib = powf(
                rib,
                1.0f / fmaxf(1.0f, params[P_SHELL_SHARPNESS])
            );
            float shell = shell_base
                * (0.65f * inner_l + 0.50f * fan_l * rib * shell_radial)
                / shell_radius_l;

            // Broad soft fanning prismatic light ribbons.
            float ribbon_phase = (
                params[P_CURTAIN_RIBBONS] * theta_c
                + params[P_CURTAIN_ALONG_FREQ] * along
                + 0.60f * params[P_CURTAIN_DISP] * u
            );
            float ribbon = 0.50f + 0.50f * (
                0.65f * cosf(ribbon_phase)
                + 0.35f * cosf(1.6f * ribbon_phase + 0.9f)
            );
            ribbon = cf_clamp(0.55f + 0.45f * ribbon, 0.0f, 1.0f);
            ribbon = powf(
                ribbon,
                1.0f / fmaxf(1.0f, params[P_CURTAIN_SOFTNESS])
            );
            float curtain = curtain_base * ribbon;

            // Compact axial orb.
            float orb_radius = fmaxf(
                params[P_ORB_RADIUS] * (1.0f + 0.25f * disp),
                1.0e-6f
            );
            float orb = params[P_ORB_INTENSITY] * expf(
                -0.5f * powf(r_orb / orb_radius, 2.0f)
            ) * orb_gate;

            // Additive radial chromatic streaks radiating from source.
            float disp_s = params[P_STREAKS_DISP] * disp;
            float theta_s = delta_shell + 0.08f * disp_s * sinf(2.0f * delta_shell);
            float k_ang = params[P_STREAKS_DENSITY];
            float a1 = cosf(
                k_ang * theta_s + 2.35f * disp_s + 0.40f * sinf(3.0f * theta_s)
            );
            float a2 = cosf(
                1.618f * k_ang * theta_s + 3.40f * disp_s + 1.15f
                + 0.30f * sinf(5.0f * theta_s)
            );
            float a3 = cosf(
                2.732f * k_ang * theta_s + 4.60f * disp_s - 0.75f
            );
            float a4 = cosf(
                4.170f * k_ang * theta_s - 3.10f * disp_s + 2.10f
            );
            float ray_raw = 0.34f * a1 + 0.28f * a2 + 0.22f * a3 + 0.16f * a4;
            float ray_ridge = powf(
                cf_clamp(0.5f + 0.5f * ray_raw, 0.0f, 1.0f), 2.4f
            );
            float r_n_disp = r_shell
                / fmaxf(streak_radius * expf(0.52f * disp_s), 1.0e-4f);
            float p1 = cosf(
                13.0f * r_n_disp + 2.6f * sinf(5.0f * theta_s) + 2.8f * disp_s
            );
            float p2 = cosf(
                22.5f * r_n_disp - 2.2f * cosf(8.0f * theta_s)
                + 3.9f * disp_s + 0.7f
            );
            float p3 = cosf(
                36.0f * r_n_disp + 3.4f * sinf(13.0f * theta_s)
                + 5.1f * disp_s + 1.9f
            );
            float dapple = cf_clamp(
                0.5f + 0.5f * (0.46f * p1 + 0.34f * p2 + 0.20f * p3),
                0.0f,
                1.0f
            );
            float breakup = params[P_STREAKS_BREAKUP];
            float seg = (1.0f - breakup)
                + breakup * (0.05f + 0.95f * powf(dapple, 2.3f));
            float radial_streaks = streaks_base * ray_ridge * seg;

            float field = primary + outer + shell + curtain + orb + radial_streaks;
            out0 += field * w0;
            out1 += field * w1;
            out2 += field * w2;
        }
    }

    if (!isfinite(out0)) {
        out0 = 0.0f;
    }
    if (!isfinite(out1)) {
        out1 = 0.0f;
    }
    if (!isfinite(out2)) {
        out2 = 0.0f;
    }
    out[idx * 3 + 0] = out0 > 0.0f ? out0 : 0.0f;
    out[idx * 3 + 1] = out1 > 0.0f ? out1 : 0.0f;
    out[idx * 3 + 2] = out2 > 0.0f ? out2 : 0.0f;
}
"""

_CAUSTIC_KERNEL = None


def _get_caustic_kernel() -> cp.RawKernel:
    global _CAUSTIC_KERNEL
    if _CAUSTIC_KERNEL is None:
        _CAUSTIC_KERNEL = cp.RawKernel(
            _CUDA_SOURCE, "caustic_flare_kernel", options=("-std=c++11",)
        )
    return _CAUSTIC_KERNEL


def render_caustic_flares(
    light_field: LightSourceField | None,
    height: int,
    width: int,
    cfg: CausticFlareConfig | None = None,
    optical_center: tuple[float, float] = (0.5, 0.5),
    *,
    full_height: int | None = None,
    full_width: int | None = None,
    sources: Sequence[LightSource] | None = None,
) -> cp.ndarray:
    """Render the off-axis caustic rainbow flare layer.

    This is the public entry point.  It validates the request, selects the
    strongest calibrated sources and dispatches the fused CUDA RawKernel.  If the
    kernel cannot be compiled in an exotic environment it falls back to the
    vectorised CuPy implementation, which produces the same field.
    """

    config = cfg if cfg is not None else CausticFlareConfig()
    h = int(height)
    w = int(width)
    if h < 1 or w < 1:
        raise ValueError("height and width must be positive")
    if not bool(config.enabled):
        return cp.zeros((h, w, 3), dtype=cp.float32)

    fh = int(full_height) if full_height is not None else h
    fw = int(full_width) if full_width is not None else w
    if fh < 1 or fw < 1:
        raise ValueError("full_height and full_width must be positive")

    if sources is None:
        sources = list(getattr(light_field, "sources", []) or [])
    else:
        sources = list(sources)
    if not sources:
        return cp.zeros((h, w, 3), dtype=cp.float32)

    ranked = sorted(
        ((_source_strength(source), source) for source in sources),
        key=lambda item: item[0],
        reverse=True,
    )
    ranked = [
        (strength, source) for strength, source in ranked if strength > 0.0
    ][: int(max(1, min(12, int(config.max_sources))))]
    if not ranked:
        return cp.zeros((h, w, 3), dtype=cp.float32)

    wavelengths, weights = spectral_response(
        config.n_wavelengths,
        config.wavelength_min_nm,
        config.wavelength_max_nm,
    )
    n_lambda = int(wavelengths.shape[0])
    spectral_u = (
        (wavelengths - 0.5 * (config.wavelength_min_nm + config.wavelength_max_nm))
        / max(1.0e-6, 0.5 * (config.wavelength_max_nm - config.wavelength_min_nm))
    ).astype(np.float32)

    src_rho = np.empty((len(ranked),), dtype=np.float32)
    src_phi = np.empty((len(ranked),), dtype=np.float32)
    src_strength = np.empty((len(ranked),), dtype=np.float32)
    for index, (strength, source) in enumerate(ranked):
        rho_s, phi_s = _source_rho_phi(source, fh, fw, optical_center)
        src_rho[index] = np.float32(rho_s)
        src_phi[index] = np.float32(phi_s)
        src_strength[index] = np.float32(strength)
    if not np.any(src_rho > 0.0):
        return cp.zeros((h, w, 3), dtype=cp.float32)

    cx, cy = optical_center_px(h, w, optical_center)
    r0 = float(max(half_diagonal(h, w), 1.0))
    params = _params_vector(config)
    out = cp.empty((h, w, 3), dtype=cp.float32)
    try:
        kernel = _get_caustic_kernel()
        total = h * w
        block = 256
        grid = ((total + block - 1) // block,)
        kernel(
            grid,
            (block,),
            (
                cp.asarray(src_rho, dtype=cp.float32),
                cp.asarray(src_phi, dtype=cp.float32),
                cp.asarray(src_strength, dtype=cp.float32),
                cp.asarray(spectral_u, dtype=cp.float32),
                cp.asarray(weights.astype(np.float32, copy=False).reshape(-1)),
                cp.asarray(params, dtype=cp.float32),
                out,
                h,
                w,
                int(len(ranked)),
                n_lambda,
                np.float32(cx),
                np.float32(cy),
                np.float32(r0),
            ),
        )
        return out
    except Exception:
        # Keep the vectorised implementation as a portable fallback.
        return _render_caustic_python(
            light_field,
            h,
            w,
            config,
            optical_center,
            full_height=fh,
            full_width=fw,
            sources=[source for _strength, source in ranked],
        )
