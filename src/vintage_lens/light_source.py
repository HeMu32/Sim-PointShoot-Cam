"""Pluggable inference of strong light sources from clipped highlights.

The optical engine needs to know *where* the scene contains strong radiant
sources (the sun, lamps, neon, ...) and *how much* excess radiance those sources
carry.  A strong in-frame source normally appears as a large, flat-topped clipped
plateau, not as a single bright pixel, so the estimator works on connected
components of overexposed / high-energy regions.

The module is intentionally decoupled from the optical pipeline:

* :class:`BaseLightSourceEstimator` is a ``Protocol`` -- any object with an
  ``estimate(rgb_wb, clip_mask_rgb, meta)`` method can drive the optics.
* :class:`DefaultLightSourceEstimator` is a fast heuristic estimator that runs on
  a 1/8-resolution view of the image (about 1196 x 797 for 61 MP) and uses only
  a few tens of MB of VRAM.
* :class:`ManualLightSourceEstimator` turns explicit user / test specifications
  into the same :class:`LightSourceField` structure.

All work is done in white-balanced scene-linear RGB, matching the highlight
recovery and optical stages.  ``rgb_wb`` is never modified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence, runtime_checkable

import cupy as cp
import numpy as np
from scipy import ndimage as ndi

from .dng_io import DngMetadata

__all__ = [
    "LightSource",
    "LightSourceField",
    "BaseLightSourceEstimator",
    "DefaultLightSourceEstimator",
    "ManualLightSourceEstimator",
]

_EPS = 1e-6
_DEFAULT_CLIP_MARGIN = 0.985


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class LightSource:
    """One inferred strong light source in full-resolution pixel coordinates.

    ``flare_strength`` is the calibrated physical flare-driving weight in
    ``[0, 1]``.  It is *not* a raw overexposure measure: a tiny, mild,
    one-channel specular highlight receives a value below ``0.02``, a moderate
    indoor lamp sits around ``0.15 .. 0.45`` and a dominant sun / night lamp
    approaches ``0.65 .. 1.0``.  ``core_3ch_fraction`` records how much of the
    component is genuinely saturated in all three channels.
    """

    x: float
    y: float
    nx: float
    ny: float
    radius_px: float
    area_px: float
    estimated_flux: float
    peak_excess: float
    color_rgb: tuple[float, float, float]
    confidence: float
    kind: str
    flare_strength: float = 0.0
    core_3ch_fraction: float = 0.0
    aspect_ratio: float = 1.0
    length_px: float = 0.0
    axis_angle_rad: float = 0.0


@dataclass
class LightSourceField:
    """A complete, estimator-independent light-source description.

    ``excess_map_ds`` is a low-resolution ``(H_ds, W_ds, 3)`` float32 map of the
    excess linear radiance above the clip ceiling.  Continuous flare, ghost and
    glare passes can integrate it directly.  ``ds_scale`` is the integer
    downsampling factor relating it to the full-resolution image.
    """

    sources: list[LightSource] = field(default_factory=list)
    excess_map_ds: np.ndarray = field(
        default_factory=lambda: np.zeros((1, 1, 3), dtype=np.float32)
    )
    ds_scale: int = 8
    image_shape: tuple[int, int] = (1, 1)
    optical_center: tuple[float, float] = (0.5, 0.5)


@runtime_checkable
class BaseLightSourceEstimator(Protocol):
    """Interface implemented by every light-source estimator."""

    def estimate(
        self,
        rgb_wb: cp.ndarray,
        clip_mask_rgb: cp.ndarray,
        meta: DngMetadata,
    ) -> LightSourceField:
        """Return a :class:`LightSourceField` for the given WB-linear image."""


# ---------------------------------------------------------------------------
# Downsampling helpers
# ---------------------------------------------------------------------------


def _crop_shape(height: int, width: int, ds: int) -> tuple[int, int]:
    return (height // ds) * ds, (width // ds) * ds


def _ds_mean(x: cp.ndarray, ds: int) -> cp.ndarray:
    height, width = int(x.shape[0]), int(x.shape[1])
    h_crop, w_crop = _crop_shape(height, width, ds)
    h_ds, w_ds = h_crop // ds, w_crop // ds
    if x.ndim == 2:
        return x[:h_crop, :w_crop].reshape(h_ds, ds, w_ds, ds).mean(axis=(1, 3))
    channels = int(x.shape[2])
    return x[:h_crop, :w_crop].reshape(
        h_ds, ds, w_ds, ds, channels
    ).mean(axis=(1, 3))


def _ds_max(x: cp.ndarray, ds: int) -> cp.ndarray:
    height, width = int(x.shape[0]), int(x.shape[1])
    h_crop, w_crop = _crop_shape(height, width, ds)
    h_ds, w_ds = h_crop // ds, w_crop // ds
    if x.ndim == 2:
        return x[:h_crop, :w_crop].reshape(h_ds, ds, w_ds, ds).max(axis=(1, 3))
    channels = int(x.shape[2])
    return x[:h_crop, :w_crop].reshape(
        h_ds, ds, w_ds, ds, channels
    ).max(axis=(1, 3))


def _ds_shape(height: int, width: int, ds: int) -> tuple[int, int]:
    h_crop, w_crop = _crop_shape(height, width, ds)
    return h_crop // ds, w_crop // ds


def _splat_excess(
    excess: np.ndarray,
    x_ds: float,
    y_ds: float,
    sigma_ds: float,
    amplitude: np.ndarray,
) -> None:
    """Add one smooth Gaussian excess peak to a low-resolution map.

    Overlapping peaks that belong to the *same* continuous clipped source (for
    example several EDT maxima inside one giant skylight) must not stack their
    amplitudes: doing so multiplies the source radiance by the number of peaks.
    An envelope maximum keeps the strongest contribution while still allowing
    distinct, spatially separated lamps to retain their individual peaks.
    """

    height, width = int(excess.shape[0]), int(excess.shape[1])
    sigma = float(max(sigma_ds, 1.0))
    reach = int(np.ceil(4.0 * sigma))
    x0 = max(0, int(np.floor(x_ds)) - reach)
    x1 = min(width, int(np.ceil(x_ds)) + reach + 1)
    y0 = max(0, int(np.floor(y_ds)) - reach)
    y1 = min(height, int(np.ceil(y_ds)) + reach + 1)
    if x0 >= x1 or y0 >= y1:
        return
    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    profile = np.exp(
        -0.5
        * ((gx - np.float32(x_ds)) ** 2 + (gy - np.float32(y_ds)) ** 2)
        / np.float32(sigma * sigma)
    )
    contribution = profile[..., None] * amplitude[None, None, :]
    excess[y0:y1, x0:x1] = np.maximum(excess[y0:y1, x0:x1], contribution)


def _normalise_color(color: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    rgb = np.asarray(color, dtype=np.float64).reshape(-1)
    if rgb.size != 3 or not np.all(np.isfinite(rgb)) or float(np.mean(rgb)) <= 1e-9:
        return (1.0, 1.0, 1.0)
    rgb = np.clip(rgb, 0.0, None)
    rgb = rgb / (float(np.mean(rgb)) + _EPS)
    rgb = np.clip(rgb, 0.2, 3.0)
    rgb = rgb / (float(np.mean(rgb)) + _EPS)
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]))


def _smoothstep(edge0: float, edge1: float, value: float) -> float:
    """Scalar Hermite smoothstep with a safe degenerate-edge fallback."""

    lo = float(edge0)
    hi = float(edge1)
    x = float(value)
    if not np.isfinite(x):
        return 0.0
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    t = float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))
    return float(t * t * (3.0 - 2.0 * t))


def _empty_field(
    height: int,
    width: int,
    ds: int,
    center: tuple[float, float],
) -> LightSourceField:
    h_ds, w_ds = _ds_shape(height, width, ds)
    return LightSourceField(
        sources=[],
        excess_map_ds=np.zeros((h_ds, w_ds, 3), dtype=np.float32),
        ds_scale=int(ds),
        image_shape=(int(height), int(width)),
        optical_center=(float(center[0]), float(center[1])),
    )


# ---------------------------------------------------------------------------
# Default heuristic estimator
# ---------------------------------------------------------------------------


class DefaultLightSourceEstimator:
    """Fast connected-component / distance-transform light-source estimator.

    Parameters
    ----------
    ds_scale:
        Downsampling factor.  ``8`` gives roughly ``1196 x 797`` for 61 MP.
    max_sources:
        Maximum number of sources kept (sorted by ``estimated_flux``).
    min_area_ds:
        Minimum component area in downsampled pixels.
    luma_threshold:
        Fraction of the neutral clip ceiling above which a clipped pixel is a
        candidate even if only one channel is clipped.
    peak_separation_ds:
        Minimum separation between distinct peaks inside a merged component.
    max_peak_excess:
        Upper bound for ``LightSource.peak_excess``.
    optical_center:
        Optional ``(cx, cy)`` in full-resolution pixels.  Defaults to the image
        centre.
    clip_margin:
        Fraction of the white level used to define the neutral clip ceiling.
    glow_sigma_ds:
        Gaussian sigma (downsampled pixels) for the local surround-glow field.
    min_flare_strength:
        Sources whose calibrated ``flare_strength`` is below this value are
        discarded as trivial noise.
    """

    def __init__(
        self,
        ds_scale: int = 8,
        max_sources: int = 16,
        min_area_ds: int = 2,
        luma_threshold: float = 0.92,
        peak_separation_ds: int = 12,
        max_peak_excess: float = 35.0,
        optical_center: tuple[float, float] | None = None,
        clip_margin: float = _DEFAULT_CLIP_MARGIN,
        glow_sigma_ds: float = 8.0,
        min_flare_strength: float = 0.045,
        strip_aspect_ratio: float = 2.5,
    ) -> None:
        if int(ds_scale) < 1:
            raise ValueError("ds_scale must be >= 1")
        if int(max_sources) < 1:
            raise ValueError("max_sources must be >= 1")
        if int(min_area_ds) < 1:
            raise ValueError("min_area_ds must be >= 1")
        if int(peak_separation_ds) < 1:
            raise ValueError("peak_separation_ds must be >= 1")
        if not np.isfinite(max_peak_excess) or float(max_peak_excess) <= 0.0:
            raise ValueError("max_peak_excess must be finite and > 0")
        if not (0.0 < float(clip_margin) <= 1.0):
            raise ValueError("clip_margin must be in (0, 1]")
        if not (0.0 <= float(min_flare_strength) <= 1.0):
            raise ValueError("min_flare_strength must be in [0, 1]")
        if not np.isfinite(strip_aspect_ratio) or float(strip_aspect_ratio) < 1.5:
            raise ValueError("strip_aspect_ratio must be >= 1.5")
        self.ds_scale = int(ds_scale)
        self.max_sources = int(max_sources)
        self.min_area_ds = int(min_area_ds)
        self.luma_threshold = float(luma_threshold)
        self.peak_separation_ds = int(peak_separation_ds)
        self.max_peak_excess = float(max_peak_excess)
        self.optical_center = optical_center
        self.clip_margin = float(clip_margin)
        self.glow_sigma_ds = float(glow_sigma_ds)
        self.min_flare_strength = float(min_flare_strength)
        self.strip_aspect_ratio = float(strip_aspect_ratio)

    # -- public API -----------------------------------------------------

    def estimate(
        self,
        rgb_wb: cp.ndarray,
        clip_mask_rgb: cp.ndarray,
        meta: DngMetadata,
    ) -> LightSourceField:
        rgb = cp.asarray(rgb_wb, dtype=cp.float32)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"rgb_wb must have shape (H, W, 3), got {rgb.shape}")
        clip_mask = cp.asarray(clip_mask_rgb, dtype=cp.bool_)
        if clip_mask.shape != rgb.shape:
            raise ValueError(
                "clip_mask_rgb must have the same shape as rgb_wb, got "
                f"{clip_mask.shape} vs {rgb.shape}"
            )
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        ds = self.ds_scale

        gains = cp.asarray(meta.wb_gains(), dtype=cp.float32)
        ceilings = gains * cp.float32(self.clip_margin)
        c_min = float(cp.min(ceilings))
        if not np.isfinite(c_min) or c_min <= 0.0:
            c_min = 0.985

        if self.optical_center is None:
            center = (0.5 * float(width - 1), 0.5 * float(height - 1))
        else:
            center = (float(self.optical_center[0]), float(self.optical_center[1]))
        radius_norm = float(
            max(1.0, 0.5 * np.hypot(float(width - 1), float(height - 1)))
        )

        # ---- downsample -------------------------------------------------
        rgb_mean_ds = cp.asnumpy(_ds_mean(rgb, ds)).astype(np.float32)
        luma_mean_ds = rgb_mean_ds.mean(axis=-1).astype(np.float32)
        luma_max_ds = cp.asnumpy(_ds_max(rgb, ds).mean(axis=-1)).astype(
            np.float32
        )
        h_ds, w_ds = int(luma_mean_ds.shape[0]), int(luma_mean_ds.shape[1])
        clip_count_ds = cp.asnumpy(_ds_max(clip_mask, ds)).astype(np.uint8)
        clip_count_ds = clip_count_ds.sum(axis=-1)
        if h_ds == 0 or w_ds == 0:
            return _empty_field(height, width, ds, center)

        # ---- candidate mask --------------------------------------------
        candidate = clip_count_ds >= 2
        candidate |= (clip_count_ds >= 1) & (
            luma_mean_ds >= np.float32(max(self.luma_threshold, 0.96) * c_min)
        )
        candidate |= luma_max_ds >= np.float32(1.35 * c_min)
        if not bool(candidate.any()):
            return _empty_field(height, width, ds, center)

        # ---- scene background and broad surround glow ---------------------
        # ``bg_luma`` is the median scene luminance: bright daylight scenes sit
        # around 0.1 .. 0.5, while a night sky is far below the clip ceiling.
        bg_luma = float(max(float(np.median(luma_mean_ds)), 1e-4))
        broad_sigma = float(
            np.clip(0.025 * float(min(h_ds, w_ds)), 6.0, 28.0)
        )
        glow_broad = ndi.gaussian_filter(
            luma_mean_ds,
            sigma=broad_sigma,
            mode="nearest",
            truncate=3.0,
        )
        glow_broad = np.nan_to_num(
            glow_broad, nan=0.0, posinf=0.0, neginf=0.0
        )
        np.maximum(glow_broad, 0.0, out=glow_broad)

        # ---- local surround glow ---------------------------------------
        valid = clip_count_ds == 0
        glow_den = ndi.gaussian_filter(
            valid.astype(np.float32),
            sigma=self.glow_sigma_ds,
            mode="nearest",
            truncate=3.0,
        )
        glow_num = ndi.gaussian_filter(
            luma_mean_ds * valid.astype(np.float32),
            sigma=self.glow_sigma_ds,
            mode="nearest",
            truncate=3.0,
        )
        glow = glow_num / (glow_den + _EPS)
        glow_norm = np.clip(glow / np.float32(c_min), 0.0, 4.0)
        del glow_num, glow_den

        if h_ds >= 2 and w_ds >= 2:
            grad_y, grad_x = np.gradient(luma_mean_ds)
            grad = np.hypot(grad_x, grad_y)
        else:
            grad = np.zeros_like(luma_mean_ds, dtype=np.float32)

        labels, num_labels = ndi.label(candidate, structure=np.ones((3, 3), dtype=bool))
        if num_labels == 0:
            return _empty_field(height, width, ds, center)

        # ---- first pass: locate peaks inside every component ---------------
        # Only the peak coordinates and component metadata are retained here.
        # Elongated linear fixtures (fluorescent tubes, skylight slits, neon
        # strips) are detected via 2x2 PCA covariance and kept as a single
        # ``strip_light`` rather than fragmented into multiple point circles.
        objects = ndi.find_objects(labels)
        peak_records: list[
            tuple[
                float,
                int,
                int,
                int,
                int,
                int,
                float,
                float,
                bool,
                float,
                float,
                float,
                float,
            ]
        ] = []
        for label_id, slices in enumerate(objects, start=1):
            if slices is None:
                continue
            slice_y, slice_x = slices
            component_core = labels[slice_y, slice_x] == label_id
            area_ds = int(component_core.sum())
            if area_ds < self.min_area_ds:
                continue

            radius_ds = float(np.sqrt(area_ds / np.pi))
            ys_core, xs_core = np.nonzero(component_core)
            my = float(ys_core.mean())
            mx = float(xs_core.mean())
            dx_core = xs_core.astype(np.float64) - mx
            dy_core = ys_core.astype(np.float64) - my
            cxx = float(np.mean(dx_core * dx_core))
            cyy = float(np.mean(dy_core * dy_core))
            cxy = float(np.mean(dx_core * dy_core))
            trace = cxx + cyy
            diff = cxx - cyy
            disc = float(np.sqrt(max(0.0, diff * diff + 4.0 * cxy * cxy)))
            lam_max = max(0.25, 0.5 * (trace + disc))
            lam_min = max(0.25, 0.5 * (trace - disc))
            aspect_ratio = float(np.sqrt(lam_max / lam_min))
            axis_angle = float(0.5 * np.arctan2(2.0 * cxy, diff))
            strip_length_ds = float(3.5 * np.sqrt(lam_max))
            strip_half_width_ds = float(max(1.0, 1.75 * np.sqrt(lam_min)))
            is_strip = bool(
                aspect_ratio >= self.strip_aspect_ratio
                and strip_length_ds >= 6.0
            )

            if is_strip:
                # Keep elongated linear light fixtures as one unified strip
                # source, anchored at its surround-glow weighted hotspot (which
                # lands at the midpoint for a uniform fluorescent tube and near
                # the sun inside an unevenly lit skylight slit).
                glow_core = glow_broad[slice_y, slice_x][ys_core, xs_core]
                strip_w = (
                    np.maximum(glow_core.astype(np.float64), 0.0)
                    / max(c_min, _EPS)
                    + 0.10
                ) ** 4
                w_sum = float(strip_w.sum())
                if w_sum > _EPS:
                    hy = float((ys_core * strip_w).sum() / w_sum)
                    hx = float((xs_core * strip_w).sum() / w_sum)
                else:
                    hy, hx = my, mx
                py = int(np.clip(round(hy), 0, component_core.shape[0] - 1))
                px = int(np.clip(round(hx), 0, component_core.shape[1] - 1))
                effective_radius_ds = float(max(radius_ds, strip_half_width_ds))
                selected = [(py, px)]
                rank_score = float(
                    effective_radius_ds
                    * (1.0 + float(np.clip(glow_norm[slice_y, slice_x][py, px], 0.0, 3.0)))
                )
            elif area_ds <= 64:
                # Tiny specular clusters: the centroid is a reliable peak and
                # avoiding a full EDT here keeps the estimator well under 100 ms
                # on a 61 MP frame.
                py = int(round(my))
                px = int(round(mx))
                effective_radius_ds = radius_ds
                selected = [(py, px)]
                rank_score = float(radius_ds)
            else:
                glow_norm_core = glow_norm[slice_y, slice_x]
                edt = ndi.distance_transform_edt(component_core)
                effective_radius_ds = float(max(radius_ds, edt.max()))
                score = edt * (1.0 + np.clip(glow_norm_core, 0.0, 3.0))

                # One huge clipped source (sun / skylight) can contain several
                # almost-identical EDT maxima.  Require representative cores
                # to be separated by a meaningful fraction of the component
                # radius so those maxima do not become stacked duplicate
                # circles.  Distinct small lamps keep the configured minimum.
                eff_sep = max(
                    int(self.peak_separation_ds),
                    int(round(0.85 * effective_radius_ds)),
                )
                footprint = 2 * eff_sep + 1
                local_max = ndi.maximum_filter(
                    score, size=footprint, mode="nearest"
                )
                peak_mask = component_core & (score >= local_max - 1e-7)
                peak_ys, peak_xs = np.nonzero(peak_mask)
                if peak_ys.size == 0:
                    peak_ys, peak_xs = np.nonzero(
                        component_core & (score == score.max())
                    )

                order = np.argsort(score[peak_ys, peak_xs])[::-1]
                selected = []
                separation = float(eff_sep)
                for index in order:
                    py, px = int(peak_ys[index]), int(peak_xs[index])
                    if all(
                        (py - sy) ** 2 + (px - sx) ** 2 >= separation ** 2
                        for sy, sx in selected
                    ):
                        selected.append((py, px))
                if not selected:
                    py, px = np.unravel_index(
                        int(np.argmax(score)), score.shape
                    )
                    selected = [(int(py), int(px))]
                rank_score = 0.0

            n_peaks = len(selected)
            for py, px in selected:
                peak_records.append(
                    (
                        rank_score
                        if (is_strip or area_ds <= 64)
                        else float(score[py, px]),
                        int(label_id),
                        int(slice_y.start + py),
                        int(slice_x.start + px),
                        int(area_ds),
                        int(n_peaks),
                        float(radius_ds),
                        float(effective_radius_ds),
                        bool(is_strip),
                        float(aspect_ratio),
                        float(strip_length_ds if is_strip else 0.0),
                        float(strip_half_width_ds),
                        float(axis_angle),
                    )
                )

        if not peak_records:
            return _empty_field(height, width, ds, center)

        peak_records.sort(key=lambda record: record[0], reverse=True)
        peak_records = peak_records[: self.max_sources]

        sources: list[LightSource] = []
        for (
            _score_value,
            label_id,
            peak_y_ds,
            peak_x_ds,
            area_ds,
            n_peaks,
            radius_ds,
            effective_radius_ds,
            is_strip,
            aspect_ratio,
            strip_length_ds,
            strip_half_width_ds,
            axis_angle,
        ) in peak_records:
            slice_y, slice_x = objects[label_id - 1]
            pad = int(
                max(4, min(24, round(radius_ds)))
                + 2 * self.peak_separation_ds
                + 4
            )
            y0 = max(0, int(slice_y.start) - pad)
            y1 = min(h_ds, int(slice_y.stop) + pad)
            x0 = max(0, int(slice_x.start) - pad)
            x1 = min(w_ds, int(slice_x.stop) + pad)

            component_local = labels[y0:y1, x0:x1] == label_id
            luma_local = luma_mean_ds[y0:y1, x0:x1]
            glow_local = glow[y0:y1, x0:x1]
            grad_local = grad[y0:y1, x0:x1]
            valid_local = valid[y0:y1, x0:x1]

            edt = ndi.distance_transform_edt(component_local)
            score = edt * (
                1.0 + np.clip(glow_norm[y0:y1, x0:x1], 0.0, 3.0)
            )
            py = int(peak_y_ds - y0)
            px = int(peak_x_ds - x0)
            local_radius = max(float(edt[py, px]), 1.0)
            local_area_ds = max(float(area_ds) / float(n_peaks), 1.0)
            local_area_px = float(local_area_ds) * float(ds * ds)

            touches_border = bool(
                int(slice_y.start) == 0
                or int(slice_x.start) == 0
                or int(slice_y.stop) >= h_ds
                or int(slice_x.stop) >= w_ds
            )
            dist_out = ndi.distance_transform_edt(~component_local)

            outer = int(max(4, min(24, round(radius_ds))))
            ring_local = (
                (dist_out > 2.0)
                & (dist_out <= float(outer))
                & valid_local
                & (luma_local >= np.float32(0.20 * c_min))
                & (luma_local <= np.float32(0.90 * c_min))
            )
            if bool(ring_local.any()):
                color = np.median(
                    np.stack(
                        [
                            rgb_mean_ds[y0:y1, x0:x1, c][ring_local]
                            for c in range(3)
                        ],
                        axis=1,
                    ),
                    axis=0,
                )
                ring_grad = float(np.mean(grad_local[ring_local]))
                ring_glow = float(np.mean(glow_local[ring_local]))
            else:
                color = np.ones(3, dtype=np.float64)
                ring_grad = 0.0
                ring_glow = float(np.mean(glow_local[component_local]))

            color_rgb = _normalise_color(color)

            # Local position: for a strip light use the glow-weighted centroid
            # of the whole strip; otherwise use the weighted centroid of the
            # peak neighbourhood (exact for a symmetric disk).
            local_h, local_w = component_local.shape
            yy_local = np.arange(local_h, dtype=np.float32)[:, None]
            xx_local = np.arange(local_w, dtype=np.float32)[None, :]
            if is_strip:
                glow_b_local = np.maximum(glow_broad[y0:y1, x0:x1], 0.0)
                weights = (
                    (glow_b_local / np.float32(max(c_min, _EPS)) + np.float32(0.10)) ** 4
                ) * component_local.astype(np.float32)
                weight_sum = float(weights.sum())
                if weight_sum > _EPS:
                    cy_local = float((weights * yy_local).sum() / weight_sum)
                    cx_local = float((weights * xx_local).sum() / weight_sum)
                else:
                    cy_local, cx_local = float(py), float(px)
            else:
                local_region = component_local & (
                    (yy_local - py) ** 2 + (xx_local - px) ** 2
                    <= max(2.0, local_radius) ** 2
                )
                if bool(local_region.any()):
                    weights = score * local_region
                    weight_sum = float(weights.sum())
                    if weight_sum > _EPS:
                        cy_local = float((weights * yy_local).sum() / weight_sum)
                        cx_local = float((weights * xx_local).sum() / weight_sum)
                    else:
                        cy_local, cx_local = float(py), float(px)
                else:
                    cy_local, cx_local = float(py), float(px)

            cx_ds = float(x0) + cx_local
            cy_ds = float(y0) + cy_local
            x_px = (cx_ds + 0.5) * float(ds)
            y_px = (cy_ds + 0.5) * float(ds)

            if is_strip:
                kind = "strip_light"
            elif touches_border:
                kind = "border_clipped"
            elif radius_ds <= 4.0:
                kind = "point"
            else:
                kind = "extended_clipped"

            glow_level = max(ring_glow, 1e-6)
            steepness = max(ring_grad, 1e-6)
            glow_score = 1.0 - np.exp(-glow_level / max(c_min, _EPS))
            steep_score = 1.0 - np.exp(-steepness / max(c_min, _EPS))
            radius_score = 1.0 - np.exp(-((effective_radius_ds / 6.0) ** 2))

            # ---- calibrated flare prominence --------------------------------
            # How much of this component is saturated in *all three* channels.
            # The fraction is weighted by the local clip excess, so a bright
            # 3-channel disk dominates a faint one-channel skirt instead of
            # being diluted by it.  A mild one-channel floor specular still
            # receives exactly zero.
            core3_local = clip_count_ds[y0:y1, x0:x1] >= 3
            clipped_local = clip_count_ds[y0:y1, x0:x1] >= 1
            clipped_local &= component_local
            excess_weight = np.maximum(
                luma_mean_ds[y0:y1, x0:x1] - np.float32(c_min),
                0.0,
            )
            weight_sum = float(
                (excess_weight * clipped_local.astype(np.float32)).sum()
            )
            if weight_sum > _EPS:
                core_3ch_fraction = float(
                    np.clip(
                        float(
                            (
                                excess_weight
                                * (core3_local & component_local).astype(
                                    np.float32
                                )
                            ).sum()
                        )
                        / weight_sum,
                        0.0,
                        1.0,
                    )
                )
            else:
                core_3ch_fraction = float(
                    np.clip(
                        float((core3_local & component_local).sum())
                        / float(max(1, int(clipped_local.sum()))),
                        0.0,
                        1.0,
                    )
                )
            glow_broad_val = float(
                np.mean(glow_broad[y0:y1, x0:x1][component_local])
            )
            if not np.isfinite(glow_broad_val):
                glow_broad_val = 0.0
            glow_broad_val = max(glow_broad_val, 0.0)

            area_frac = float(local_area_px) / float(
                max(1.0, float(height) * float(width))
            )
            sat_factor = 0.08 + 0.92 * _smoothstep(
                0.05, 0.55, core_3ch_fraction
            )
            area_score = _smoothstep(3.0e-5, 2.5e-3, area_frac)
            # A genuine broad optical veiling halo rises clearly above the
            # scene median background AND belongs to a non-trivial clipped area;
            # gating by area_frac prevents tiny daylight specular specks on
            # bright paint from borrowing surround brightness.
            glow_above_bg = max(0.0, glow_broad_val - bg_luma)
            broad_glow_score = _smoothstep(
                0.08 * c_min, 0.50 * c_min, glow_above_bg
            ) * _smoothstep(2.5e-5, 3.0e-4, area_frac)
            # A compact streetlamp in a night scene stands out by orders of
            # magnitude against the dark background, while a tiny 50-px distant
            # speck does not.
            contrast_ratio = float(
                (0.5 * c_min + glow_broad_val) / max(bg_luma, 1e-4)
            )
            contrast_boost = _smoothstep(
                15.0, 120.0, contrast_ratio
            ) * _smoothstep(1.2e-5, 1.0e-4, area_frac)
            raw_prominence = float(
                sat_factor
                * np.clip(
                    0.55 * area_score
                    + 0.30 * broad_glow_score
                    + 0.45 * contrast_boost,
                    0.0,
                    1.0,
                )
            )
            flare_strength = float(
                np.clip(raw_prominence ** 1.35, 0.0, 1.0)
            )
            if flare_strength < self.min_flare_strength:
                continue

            peak_excess = float(
                self.max_peak_excess
                * (0.04 + 0.96 * flare_strength)
                * (0.35 + 0.65 * radius_score)
            )
            estimated_flux = float(
                peak_excess
                * local_area_px
                / max(1.0, float(height) * float(width))
                * 1.0e4
            )
            confidence = float(
                np.clip(
                    0.25
                    + 0.35 * radius_score
                    + 0.25 * glow_score
                    + 0.15 * steep_score,
                    0.0,
                    1.0,
                )
            )
            if bool(ring_local.sum()) < 4:
                confidence *= 0.5

            nx = (x_px - center[0]) / radius_norm
            ny = (y_px - center[1]) / radius_norm
            reported_radius_px = float(
                (strip_half_width_ds if is_strip else effective_radius_ds) * ds
            )

            sources.append(
                LightSource(
                    x=float(x_px),
                    y=float(y_px),
                    nx=float(nx),
                    ny=float(ny),
                    radius_px=reported_radius_px,
                    area_px=float(local_area_px),
                    estimated_flux=float(max(estimated_flux, 1e-6)),
                    peak_excess=float(peak_excess),
                    color_rgb=color_rgb,
                    confidence=float(confidence),
                    kind=kind,
                    flare_strength=float(flare_strength),
                    core_3ch_fraction=float(core_3ch_fraction),
                    aspect_ratio=float(aspect_ratio),
                    length_px=float(strip_length_ds * ds if is_strip else 0.0),
                    axis_angle_rad=float(axis_angle if is_strip else 0.0),
                )
            )

        if not sources:
            return _empty_field(height, width, ds, center)

        sources.sort(key=lambda s: s.estimated_flux, reverse=True)
        sources = sources[: self.max_sources]

        excess = np.zeros((h_ds, w_ds, 3), dtype=np.float32)
        for source in sources:
            sigma_ds = max(1.0, 0.5 * source.radius_px / float(ds))
            x_ds = source.x / float(ds) - 0.5
            y_ds = source.y / float(ds) - 0.5
            amplitude = np.asarray(source.color_rgb, dtype=np.float32) * np.float32(
                source.peak_excess
            )
            if source.kind == "strip_light" and source.length_px > 2.2 * source.radius_px:
                half_len_ds = 0.5 * source.length_px / float(ds)
                n_samples = int(np.clip(round(source.length_px / max(source.radius_px, float(ds))), 3, 11))
                ca = float(np.cos(source.axis_angle_rad))
                sa = float(np.sin(source.axis_angle_rad))
                for t in np.linspace(-half_len_ds, half_len_ds, n_samples):
                    _splat_excess(
                        excess,
                        x_ds + float(t) * ca,
                        y_ds + float(t) * sa,
                        sigma_ds,
                        amplitude,
                    )
            else:
                _splat_excess(excess, x_ds, y_ds, sigma_ds, amplitude)

        excess = np.nan_to_num(excess, nan=0.0, posinf=0.0, neginf=0.0)
        np.maximum(excess, 0.0, out=excess)
        return LightSourceField(
            sources=sources,
            excess_map_ds=excess.astype(np.float32, copy=False),
            ds_scale=int(ds),
            image_shape=(int(height), int(width)),
            optical_center=(float(center[0]), float(center[1])),
        )


# ---------------------------------------------------------------------------
# Manual estimator
# ---------------------------------------------------------------------------


class ManualLightSourceEstimator:
    """Deterministic estimator built from explicit source specifications.

    Each entry may be a :class:`LightSource` or a 5-tuple
    ``(nx, ny, radius_px, peak_excess, color_rgb)`` in normalized optical
    coordinates.  This is the natural hook for user overrides and for WP3 optical
    unit tests that need an exactly known source field.
    """

    def __init__(
        self,
        sources: Sequence[LightSource | Sequence[float]],
        ds_scale: int = 8,
        image_shape: tuple[int, int] | None = None,
        optical_center: tuple[float, float] | None = None,
    ) -> None:
        if int(ds_scale) < 1:
            raise ValueError("ds_scale must be >= 1")
        self.specs = list(sources)
        self.ds_scale = int(ds_scale)
        self.image_shape = image_shape
        self.optical_center = optical_center

    def estimate(
        self,
        rgb_wb: cp.ndarray | None = None,
        clip_mask_rgb: cp.ndarray | None = None,
        meta: DngMetadata | None = None,
    ) -> LightSourceField:
        if rgb_wb is not None:
            rgb = cp.asarray(rgb_wb)
            if rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError(f"rgb_wb must have shape (H, W, 3), got {rgb.shape}")
            height, width = int(rgb.shape[0]), int(rgb.shape[1])
        elif self.image_shape is not None:
            height, width = int(self.image_shape[0]), int(self.image_shape[1])
        else:
            raise ValueError(
                "ManualLightSourceEstimator needs rgb_wb or an explicit image_shape"
            )

        ds = self.ds_scale
        if self.optical_center is None:
            center = (0.5 * float(width - 1), 0.5 * float(height - 1))
        else:
            center = (
                float(self.optical_center[0]),
                float(self.optical_center[1]),
            )
        radius_norm = float(
            max(1.0, 0.5 * np.hypot(float(width - 1), float(height - 1)))
        )

        h_ds, w_ds = _ds_shape(height, width, ds)
        excess = np.zeros((h_ds, w_ds, 3), dtype=np.float32)
        sources: list[LightSource] = []

        for spec in self.specs:
            if isinstance(spec, LightSource):
                source = spec
                x_px = float(source.x)
                y_px = float(source.y)
                if abs(x_px) < _EPS and abs(y_px) < _EPS:
                    x_px = center[0] + float(source.nx) * radius_norm
                    y_px = center[1] + float(source.ny) * radius_norm
                nx = (
                    (x_px - center[0]) / radius_norm
                    if abs(source.nx) < _EPS and abs(source.ny) < _EPS
                    else float(source.nx)
                )
                ny = (
                    (y_px - center[1]) / radius_norm
                    if abs(source.nx) < _EPS and abs(source.ny) < _EPS
                    else float(source.ny)
                )
                radius_px = float(source.radius_px)
                area_px = float(
                    source.area_px if source.area_px > 0 else np.pi * radius_px ** 2
                )
                peak_excess = float(source.peak_excess)
                color_rgb = _normalise_color(source.color_rgb)
                confidence = float(np.clip(source.confidence, 0.0, 1.0))
                kind = source.kind
                flare_strength = float(
                    np.clip(getattr(source, "flare_strength", 0.0), 0.0, 1.0)
                )
                if flare_strength <= 0.0:
                    flare_strength = float(
                        np.clip(peak_excess / 25.0, 0.0, 1.0)
                    )
                core_3ch_fraction = float(
                    np.clip(getattr(source, "core_3ch_fraction", 0.0), 0.0, 1.0)
                )
                if core_3ch_fraction <= 0.0:
                    core_3ch_fraction = float(
                        np.clip(flare_strength, 0.0, 1.0)
                    )
                estimated_flux = float(
                    source.estimated_flux
                    if source.estimated_flux > 0
                    else peak_excess
                    * area_px
                    / max(1.0, float(height) * float(width))
                    * 1.0e4
                )
                aspect_ratio = float(getattr(source, "aspect_ratio", 1.0))
                length_px = float(getattr(source, "length_px", 0.0))
                axis_angle_rad = float(getattr(source, "axis_angle_rad", 0.0))
            else:
                if (
                    len(spec) == 5
                    and not np.isscalar(spec[4])
                ):
                    nx = float(spec[0])
                    ny = float(spec[1])
                    radius_px = float(spec[2])
                    peak_excess = float(spec[3])
                    color_rgb = _normalise_color(spec[4])
                else:
                    values = np.asarray(spec, dtype=np.float64).reshape(-1)
                    if values.size < 7:
                        raise ValueError(
                            "manual source tuples must be "
                            "(nx, ny, radius_px, peak_excess, color_rgb)"
                        )
                    nx = float(values[0])
                    ny = float(values[1])
                    radius_px = float(values[2])
                    peak_excess = float(values[3])
                    color_rgb = _normalise_color(values[4:7])
                x_px = center[0] + nx * radius_norm
                y_px = center[1] + ny * radius_norm
                area_px = float(np.pi * radius_px ** 2)
                flare_strength = float(
                    np.clip(peak_excess / 25.0, 0.0, 1.0)
                )
                core_3ch_fraction = float(
                    np.clip(flare_strength, 0.0, 1.0)
                )
                estimated_flux = float(
                    peak_excess
                    * area_px
                    / max(1.0, float(height) * float(width))
                    * 1.0e4
                )
                confidence = 1.0
                kind = "point" if radius_px <= 4.0 * ds else "extended_clipped"
                aspect_ratio = 1.0
                length_px = 0.0
                axis_angle_rad = 0.0

            x_ds = x_px / float(ds) - 0.5
            y_ds = y_px / float(ds) - 0.5
            sigma_ds = max(1.0, 0.5 * radius_px / float(ds))
            amplitude = np.asarray(color_rgb, dtype=np.float32) * np.float32(
                peak_excess
            )
            _splat_excess(excess, x_ds, y_ds, sigma_ds, amplitude)

            sources.append(
                LightSource(
                    x=float(x_px),
                    y=float(y_px),
                    nx=float(nx),
                    ny=float(ny),
                    radius_px=float(radius_px),
                    area_px=float(area_px),
                    estimated_flux=float(max(estimated_flux, 1e-6)),
                    peak_excess=float(peak_excess),
                    color_rgb=color_rgb,
                    confidence=float(confidence),
                    kind=str(kind),
                    flare_strength=float(flare_strength),
                    core_3ch_fraction=float(core_3ch_fraction),
                    aspect_ratio=float(aspect_ratio),
                    length_px=float(length_px),
                    axis_angle_rad=float(axis_angle_rad),
                )
            )

        excess = np.nan_to_num(excess, nan=0.0, posinf=0.0, neginf=0.0)
        np.maximum(excess, 0.0, out=excess)
        return LightSourceField(
            sources=sources,
            excess_map_ds=excess.astype(np.float32, copy=False),
            ds_scale=int(ds),
            image_shape=(int(height), int(width)),
            optical_center=(float(center[0]), float(center[1])),
        )
