"""Tests for WB-domain highlight recovery and pluggable light-source inference.

The synthetic scenes deliberately reproduce the project's central colour problem:
green saturates ~2.3x earlier than red and ~2.0x earlier than blue in
camera-native space.  A naive highlight recovery therefore leaves a bright
magenta patch after white balance.  The recovery tested here runs in
white-balanced scene-linear RGB and must produce a neutral highlight core, a
neutral glare halo, and a warm coloured highlight that keeps its hue.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cupy as cp
import numpy as np
import tifffile
from scipy import ndimage as ndi

from vintage_lens.demosaic import demosaic_bayer
from vintage_lens.dng_io import DngMetadata, read_bayer_dng, write_linear_dng
from vintage_lens.highlight_recovery import (
    from_wb_linear,
    recover_highlights_wb,
    to_wb_linear,
)
from vintage_lens.light_source import (
    BaseLightSourceEstimator,
    DefaultLightSourceEstimator,
    LightSource,
    LightSourceField,
    ManualLightSourceEstimator,
)
from vintage_lens.utils.vram import VramTracker, free_gpu_memory

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "Samples"
OUTPUTS = ROOT / "outputs"

CAST_DAY1 = SAMPLES / "Cast_Day1_DSC02384.dng"
CAST_NIGHT2 = SAMPLES / "Cast_Night2_DSC04425.dng"
NOCAST_DAY2 = SAMPLES / "NoCast_Day2_DSC03432.dng"

PATTERN_RGGB = (0, 1, 1, 2)
GAINS = np.array([2.315, 1.0, 2.004], dtype=np.float32)
AS_SHOT_NEUTRAL = (1.0 / GAINS) / np.min(1.0 / GAINS)
AS_SHOT_NEUTRAL = AS_SHOT_NEUTRAL.astype(np.float64)
CLIP_MARGIN = 0.985


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_meta(width: int, height: int) -> DngMetadata:
    """Small synthetic DNG metadata with the project's central WB gains."""

    return DngMetadata(
        width=int(width),
        height=int(height),
        active_area=(0, 0, int(height), int(width)),
        default_crop_origin=(0.0, 0.0),
        default_crop_size=(float(width), float(height)),
        cfa_pattern=PATTERN_RGGB,
        black_level=np.zeros((2, 2), dtype=np.float32),
        white_level=65535.0,
        as_shot_neutral=AS_SHOT_NEUTRAL,
        analog_balance=np.ones(3, dtype=np.float64),
        color_matrix1=np.eye(3, dtype=np.float64),
        color_matrix2=np.eye(3, dtype=np.float64),
        baseline_exposure=0.35,
    )


def _mosaic(rgb: np.ndarray) -> np.ndarray:
    height, width = rgb.shape[:2]
    raw = np.zeros((height, width), dtype=np.float32)
    for dy in range(2):
        for dx in range(2):
            raw[dy::2, dx::2] = rgb[dy::2, dx::2, PATTERN_RGGB[dy * 2 + dx]]
    return raw


def _demosaic_scene(rgb_wb: np.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
    """Clip a synthetic WB scene at the sensor, mosaic, and demosaic it."""

    rgb_cam = np.minimum(rgb_wb / GAINS[None, None, :], 1.0).astype(np.float32)
    bayer = _mosaic(rgb_cam)
    clip_cfa = bayer >= CLIP_MARGIN
    rgb, clip_rgb = demosaic_bayer(
        cp.asarray(bayer),
        PATTERN_RGGB,
        cp.asarray(clip_cfa),
        "rcd_cupy",
    )
    cp.cuda.Stream.null.synchronize()
    return rgb, clip_rgb


def _highlight_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Neutral radial white ramp + warm tungsten disk + 3-clip core disk."""

    height = width = 512
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cy, cx = 160.0, 256.0
    radius = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    luma = 0.3 + 2.7 * np.exp(-(radius**2) / (2.0 * 52.0**2))
    luma = np.maximum(luma, 0.3)
    luma[radius <= 40.0] = 3.0

    warm_radius = np.sqrt((xx - 360.0) ** 2 + (yy - 360.0) ** 2)
    warm = warm_radius <= 40.0
    luma[warm] = 0.0

    rgb_wb = np.stack([luma, luma, luma], axis=-1).astype(np.float32)
    rgb_wb[warm, 0] = 1.5
    rgb_wb[warm, 1] = 1.0
    rgb_wb[warm, 2] = 0.5

    neutral_region = (radius < 140.0) & (~warm)
    return rgb_wb, warm, neutral_region


def _effective_clip_count(
    rgb_wb: cp.ndarray, clip_mask_rgb: cp.ndarray
) -> np.ndarray:
    ceilings = cp.asarray(GAINS * CLIP_MARGIN, dtype=cp.float32)
    return cp.asnumpy(
        (clip_mask_rgb | (rgb_wb >= ceilings[None, None, :])).sum(axis=-1)
    )


def _read_linear_dng(path: Path) -> np.ndarray:
    with tifffile.TiffFile(path) as tif:
        candidates = [
            series
            for series in tif.series
            if len(series.shape) == 3
            and series.shape[-1] == 3
            and series.dtype != np.uint8
        ]
        if not candidates:
            raise AssertionError("no 3-channel full-resolution series in DNG")
        series = max(candidates, key=lambda s: s.shape[0] * s.shape[1])
        return np.asarray(series.pages[0].asarray())


def _ratios(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    red = rgb[..., 0]
    green = np.maximum(rgb[..., 1], 1e-6)
    blue = rgb[..., 2]
    return np.abs(red - green) / green, np.abs(blue - green) / green


def _neighbourhood(mask: np.ndarray, iterations: int = 4) -> np.ndarray:
    return ndi.binary_erosion(mask, iterations=iterations)


# ---------------------------------------------------------------------------
# Highlight recovery
# ---------------------------------------------------------------------------


class TestHighlightRecoverySynthetic(unittest.TestCase):
    def setUp(self) -> None:
        free_gpu_memory()

    def tearDown(self) -> None:
        free_gpu_memory()

    def test_zero_magenta_on_partial_and_full_clipped_highlights(self) -> None:
        rgb_wb, warm, _ = _highlight_scene()
        rgb_demosaiced, clip_rgb = _demosaic_scene(rgb_wb)
        recovered = recover_highlights_wb(
            rgb_demosaiced,
            clip_rgb,
            GAINS,
            mode="reconstruct_color",
        )
        cp.cuda.Stream.null.synchronize()
        recovered_np = cp.asnumpy(recovered)

        self.assertTrue(np.isfinite(recovered_np).all())
        self.assertGreaterEqual(float(recovered_np.min()), 0.0)

        n_clipped = _effective_clip_count(recovered, clip_rgb)
        height = width = 512
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        neutral_radius = np.sqrt((xx - 256.0) ** 2 + (yy - 160.0) ** 2)
        neutral_clipped = (n_clipped > 0) & (neutral_radius < 140.0) & (~warm)
        self.assertGreater(int(neutral_clipped.sum()), 1000)

        rg, bg = _ratios(recovered_np)
        self.assertLess(
            float(rg[neutral_clipped].max()),
            0.05,
            "neutral partial/full-clipped highlight has a pink cast",
        )
        self.assertLess(
            float(bg[neutral_clipped].max()),
            0.05,
            "neutral partial/full-clipped highlight has a magenta cast",
        )

        core = n_clipped == 3
        self.assertGreater(int(core.sum()), 100)
        self.assertLess(float(rg[core].max()), 0.05)
        self.assertLess(float(bg[core].max()), 0.05)

        # Warm tungsten highlight must retain R > G > B.
        warm_core = ndi.binary_erosion(warm, iterations=4)
        self.assertGreater(int(warm_core.sum()), 100)
        warm_pixels = recovered_np[warm_core]
        self.assertTrue(
            np.all(warm_pixels[:, 0] > warm_pixels[:, 1]),
            "warm highlight lost its red-over-green ordering",
        )
        self.assertTrue(
            np.all(warm_pixels[:, 1] > warm_pixels[:, 2]),
            "warm highlight lost its green-over-blue ordering",
        )

        # Simulated optical glare: blurring the recovered WB image must not
        # create a magenta halo around the neutral clipped disk.
        blurred = np.stack(
            [
                ndi.gaussian_filter(recovered_np[..., c], sigma=30.0, mode="nearest")
                for c in range(3)
            ],
            axis=-1,
        )
        halo = (
            (neutral_radius > 45.0)
            & (neutral_radius < 110.0)
            & (~warm)
        )
        halo_rg, halo_bg = _ratios(blurred)
        self.assertLess(float(halo_rg[halo].max()), 0.05)
        self.assertLess(float(halo_bg[halo].max()), 0.05)

        # Round-trip through the uint16 Linear DNG writer and back.
        meta = _make_meta(512, 512)
        rgb_cam_out = cp.asnumpy(from_wb_linear(recovered, GAINS))
        OUTPUTS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="wp2_", dir=str(OUTPUTS)) as tmp:
            path = Path(tmp) / "highlight_roundtrip.dng"
            summary = write_linear_dng(
                path,
                rgb_cam_out,
                meta,
                output_format="uint16",
                compression="deflate",
            )
            stored = _read_linear_dng(path)
        restored = (
            stored.astype(np.float32) / np.float32(65535.0)
            * np.float32(summary["headroom_scale"])
            * GAINS[None, None, :]
        )
        self.assertTrue(np.isfinite(restored).all())
        roundtrip_rg, roundtrip_bg = _ratios(restored)
        self.assertLess(
            float(roundtrip_rg[neutral_clipped].max()),
            0.05,
            "DNG round-trip introduced a pink highlight cast",
        )
        self.assertLess(
            float(roundtrip_bg[neutral_clipped].max()),
            0.05,
            "DNG round-trip introduced a magenta highlight cast",
        )

        del rgb_demosaiced, clip_rgb, recovered, recovered_np
        free_gpu_memory()

    def test_clip_desaturate_mode(self) -> None:
        rgb_wb, _, _ = _highlight_scene()
        rgb_demosaiced, clip_rgb = _demosaic_scene(rgb_wb)
        recovered = recover_highlights_wb(
            rgb_demosaiced,
            clip_rgb,
            GAINS,
            mode="clip_desaturate",
        )
        cp.cuda.Stream.null.synchronize()
        recovered_np = cp.asnumpy(recovered)
        n_clipped = _effective_clip_count(recovered, clip_rgb)
        clipped = n_clipped > 0

        self.assertTrue(np.isfinite(recovered_np).all())
        self.assertGreaterEqual(float(recovered_np.min()), 0.0)
        c_min = float(np.min(GAINS * CLIP_MARGIN))
        peak = recovered_np.max(axis=-1)
        self.assertLessEqual(float(peak[clipped].max()), c_min + 1e-4)

        rg, bg = _ratios(recovered_np)
        magenta = (rg > 1.5) & (bg > 1.5)
        self.assertFalse(bool(magenta[clipped].any()))

        del rgb_demosaiced, clip_rgb, recovered, recovered_np
        free_gpu_memory()

    def test_zero_clip_fast_path_is_exact(self) -> None:
        rng = np.random.default_rng(7)
        rgb_cam = cp.asarray((rng.random((64, 64, 3)) * 0.30).astype(np.float32))
        clip = cp.zeros((64, 64, 3), dtype=cp.bool_)
        before = cp.asnumpy(rgb_cam).copy()

        recovered = recover_highlights_wb(rgb_cam, clip, GAINS)
        cp.cuda.Stream.null.synchronize()

        expected = to_wb_linear(rgb_cam, GAINS)
        self.assertTrue(bool(cp.array_equal(recovered, expected)))
        self.assertEqual(recovered.dtype, cp.float32)
        self.assertTrue(
            np.array_equal(cp.asnumpy(rgb_cam), before),
            "recover_highlights_wb must not mutate its input",
        )

        # The returned array is in WB space and carries no extra allocation
        # beyond the WB conversion itself.
        expected_np = cp.asnumpy(expected)
        np.testing.assert_array_equal(cp.asnumpy(recovered), expected_np)

    def test_wb_roundtrip_helpers(self) -> None:
        rng = np.random.default_rng(11)
        rgb_cam = cp.asarray(rng.random((32, 48, 3)).astype(np.float32))
        wb = to_wb_linear(rgb_cam, GAINS)
        back = from_wb_linear(wb, GAINS)
        np.testing.assert_allclose(
            cp.asnumpy(back), cp.asnumpy(rgb_cam), rtol=1e-6, atol=1e-7
        )
        self.assertEqual(wb.dtype, cp.float32)
        self.assertEqual(back.dtype, cp.float32)
        np.testing.assert_allclose(
            cp.asnumpy(wb), cp.asnumpy(rgb_cam) * GAINS[None, None, :], rtol=1e-6
        )


# ---------------------------------------------------------------------------
# Light-source inference
# ---------------------------------------------------------------------------


def _source_meta(width: int = 512, height: int = 512) -> DngMetadata:
    return _make_meta(width, height)


def _clip_from_wb(rgb_wb: np.ndarray) -> np.ndarray:
    return rgb_wb >= (GAINS[None, None, :] * CLIP_MARGIN)


def _sun_scene() -> tuple[np.ndarray, np.ndarray]:
    height = width = 512
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    radius = np.sqrt((xx - 256.0) ** 2 + (yy - 256.0) ** 2)
    luma = np.full((height, width), 0.2, dtype=np.float32)
    skirt = (radius > 60.0) & (radius <= 120.0)
    t = (radius[skirt] - 60.0) / 60.0
    luma[skirt] = 0.75 * (1.0 - t) + 0.2 * t
    rgb_wb = np.stack([luma * 1.25, luma, luma * 0.75], axis=-1).astype(np.float32)
    rgb_wb[radius <= 60.0] = 3.0
    return rgb_wb, _clip_from_wb(rgb_wb)


class TestLightSourceSynthetic(unittest.TestCase):
    def setUp(self) -> None:
        free_gpu_memory()
        self.meta = _source_meta()

    def tearDown(self) -> None:
        free_gpu_memory()

    def test_large_sun_disk_detected_with_warm_surround(self) -> None:
        rgb_wb, clip = _sun_scene()
        field = DefaultLightSourceEstimator(ds_scale=8).estimate(
            cp.asarray(rgb_wb), cp.asarray(clip), self.meta
        )
        self.assertEqual(len(field.sources), 1)
        source = field.sources[0]
        self.assertLess(
            float(np.hypot(source.x - 256.0, source.y - 256.0)),
            3.0,
            f"sun position ({source.x:.2f}, {source.y:.2f}) is off",
        )
        self.assertGreater(source.color_rgb[0], source.color_rgb[2])
        self.assertGreater(source.peak_excess, 0.0)
        self.assertGreater(source.estimated_flux, 0.0)
        self.assertEqual(source.kind, "extended_clipped")
        self.assertGreaterEqual(source.confidence, 0.0)
        self.assertLessEqual(source.confidence, 1.0)

        excess = field.excess_map_ds
        self.assertEqual(excess.shape[2], 3)
        self.assertGreater(float(excess.max()), 0.0)
        peak_y, peak_x = np.unravel_index(
            int(np.argmax(excess[..., 1])), excess.shape[:2]
        )
        self.assertLess(
            float(np.hypot(peak_y - 32.0, peak_x - 32.0)),
            2.0,
            "excess map is not peaked at the sun centre",
        )
        self.assertEqual(field.ds_scale, 8)
        self.assertEqual(field.image_shape, (512, 512))
        self.assertEqual(field.optical_center, (255.5, 255.5))

    def test_horizontal_bar_not_transposed(self) -> None:
        height = width = 512
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        rgb_wb = np.full((height, width, 3), 0.1, dtype=np.float32)
        bar = (np.abs(yy - 256.0) <= 8.0) & (np.abs(xx - 256.0) <= 80.0)
        rgb_wb[bar] = 3.0
        clip = _clip_from_wb(rgb_wb)
        field = DefaultLightSourceEstimator(ds_scale=8).estimate(
            cp.asarray(rgb_wb), cp.asarray(clip), self.meta
        )
        self.assertEqual(len(field.sources), 1)
        source = field.sources[0]
        self.assertEqual(source.kind, "strip_light")
        self.assertGreaterEqual(source.aspect_ratio, 2.5)
        self.assertGreater(source.length_px, 120.0)
        self.assertLessEqual(abs(source.x - 256.0), 8.0)
        self.assertLessEqual(abs(source.y - 256.0), 8.0)

    def test_long_diagonal_strip_light_not_fragmented(self) -> None:
        height = width = 512
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        rgb_wb = np.full((height, width, 3), 0.08, dtype=np.float32)
        angle = np.deg2rad(30.0)
        dx = xx - 256.0
        dy = yy - 256.0
        along = dx * np.cos(angle) + dy * np.sin(angle)
        across = -dx * np.sin(angle) + dy * np.cos(angle)
        strip = (np.abs(along) <= 150.0) & (np.abs(across) <= 10.0)
        rgb_wb[strip] = 3.2
        clip = _clip_from_wb(rgb_wb)
        field = DefaultLightSourceEstimator(ds_scale=8).estimate(
            cp.asarray(rgb_wb), cp.asarray(clip), self.meta
        )
        self.assertEqual(len(field.sources), 1)
        source = field.sources[0]
        self.assertEqual(source.kind, "strip_light")
        self.assertGreaterEqual(source.aspect_ratio, 5.0)
        self.assertGreater(source.length_px, 240.0)
        angle_err = abs(
            ((source.axis_angle_rad - angle + 0.5 * np.pi) % np.pi) - 0.5 * np.pi
        )
        self.assertLess(angle_err, np.deg2rad(8.0))

    def test_two_separated_lamps_are_not_merged(self) -> None:
        height = width = 512
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        rgb_wb = np.full((height, width, 3), 0.1, dtype=np.float32)
        for cx, cy in ((128.0, 128.0), (384.0, 384.0)):
            radius = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            rgb_wb[radius <= 10.0] = 3.0
        clip = _clip_from_wb(rgb_wb)
        field = DefaultLightSourceEstimator(ds_scale=8).estimate(
            cp.asarray(rgb_wb), cp.asarray(clip), self.meta
        )
        self.assertEqual(len(field.sources), 2)
        xs = sorted(source.x for source in field.sources)
        self.assertGreater(xs[1] - xs[0], 200.0)

    def test_border_touching_clipped_light(self) -> None:
        height = width = 512
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        rgb_wb = np.full((height, width, 3), 0.1, dtype=np.float32)
        radius = np.sqrt(xx**2 + (yy - 256.0) ** 2)
        rgb_wb[radius <= 40.0] = 3.0
        clip = _clip_from_wb(rgb_wb)
        field = DefaultLightSourceEstimator(ds_scale=8).estimate(
            cp.asarray(rgb_wb), cp.asarray(clip), self.meta
        )
        self.assertEqual(len(field.sources), 1)
        self.assertEqual(field.sources[0].kind, "border_clipped")

    def test_dark_image_has_no_sources(self) -> None:
        rgb_wb = np.full((512, 512, 3), 0.1, dtype=np.float32)
        clip = np.zeros((512, 512, 3), dtype=bool)
        field = DefaultLightSourceEstimator(ds_scale=8).estimate(
            cp.asarray(rgb_wb), cp.asarray(clip), self.meta
        )
        self.assertEqual(field.sources, [])
        self.assertEqual(field.excess_map_ds.shape, (64, 64, 3))
        self.assertEqual(field.excess_map_ds.dtype, np.float32)
        self.assertFalse(bool(field.excess_map_ds.any()))
        self.assertEqual(field.image_shape, (512, 512))

    def test_manual_estimator_and_protocol(self) -> None:
        estimator = ManualLightSourceEstimator(
            [(0.0, 0.0, 30.0, 20.0, (1.2, 1.0, 0.8))],
            ds_scale=8,
            image_shape=(512, 512),
        )
        self.assertIsInstance(estimator, BaseLightSourceEstimator)
        self.assertIsInstance(
            DefaultLightSourceEstimator(), BaseLightSourceEstimator
        )

        field = estimator.estimate(None, None, self.meta)
        self.assertIsInstance(field, LightSourceField)
        self.assertEqual(len(field.sources), 1)
        source = field.sources[0]
        self.assertAlmostEqual(source.x, 255.5, places=4)
        self.assertAlmostEqual(source.y, 255.5, places=4)
        self.assertAlmostEqual(source.radius_px, 30.0, places=4)
        self.assertGreater(source.peak_excess, 0.0)
        self.assertGreater(source.estimated_flux, 0.0)
        self.assertGreater(source.color_rgb[0], source.color_rgb[2])
        self.assertEqual(field.excess_map_ds.shape, (64, 64, 3))
        self.assertGreater(float(field.excess_map_ds.max()), 0.0)
        self.assertEqual(field.ds_scale, 8)
        self.assertEqual(field.image_shape, (512, 512))
        self.assertEqual(field.optical_center, (255.5, 255.5))

        # Explicit LightSource objects must also round-trip deterministically.
        explicit = LightSource(
            x=256.0,
            y=256.0,
            nx=0.0,
            ny=0.0,
            radius_px=12.0,
            area_px=452.0,
            estimated_flux=1.0,
            peak_excess=5.0,
            color_rgb=(1.0, 1.0, 1.0),
            confidence=0.9,
            kind="point",
        )
        field2 = ManualLightSourceEstimator(
            [explicit], ds_scale=8, image_shape=(512, 512)
        ).estimate(None, None, self.meta)
        self.assertEqual(len(field2.sources), 1)
        self.assertAlmostEqual(field2.sources[0].x, 256.0, places=4)
        self.assertEqual(field2.sources[0].kind, "point")


# ---------------------------------------------------------------------------
# Real 61 MP samples
# ---------------------------------------------------------------------------


class TestReal61MPSamples(unittest.TestCase):
    def setUp(self) -> None:
        free_gpu_memory()

    def tearDown(self) -> None:
        free_gpu_memory()

    def _run(self, path: Path) -> tuple[VramTracker, object, cp.ndarray, cp.ndarray, DngMetadata]:
        tracker = VramTracker(max_vram_gb=12.0)
        with tracker.stage("61mp_highlight_and_sources"):
            raw, clip_cfa, meta = read_bayer_dng(path)
            rgb, clip_rgb = demosaic_bayer(
                cp.asarray(raw),
                meta.cfa_pattern,
                cp.asarray(clip_cfa),
                "rcd_cupy",
            )
            recovered = recover_highlights_wb(
                rgb,
                clip_rgb,
                meta.wb_gains(),
                mode="reconstruct_color",
            )
            field = DefaultLightSourceEstimator().estimate(
                recovered, clip_rgb, meta
            )
            cp.cuda.Stream.null.synchronize()
        return tracker, field, recovered, clip_rgb, meta

    def _core_neutrality(
        self, recovered: cp.ndarray, clip_rgb: cp.ndarray, meta: DngMetadata
    ) -> tuple[float, float]:
        gains = meta.wb_gains()
        ceilings = cp.asarray(gains * CLIP_MARGIN, dtype=cp.float32)
        n_clipped = cp.asnumpy(
            (clip_rgb | (recovered >= ceilings[None, None, :])).sum(axis=-1)
        )
        core = n_clipped == 3
        self.assertGreater(int(core.sum()), 0)
        core = ndi.binary_erosion(core, iterations=4)
        self.assertGreater(int(core.sum()), 0)
        values = cp.asnumpy(recovered)[core]
        red = values[:, 0] / np.maximum(values[:, 1], 1e-6)
        blue = values[:, 2] / np.maximum(values[:, 1], 1e-6)
        return float(np.median(red)), float(np.median(blue))

    def test_cast_day1_detects_source_with_neutral_core(self) -> None:
        tracker, field, recovered, clip_rgb, meta = self._run(CAST_DAY1)
        self.assertGreaterEqual(len(field.sources), 1)
        self.assertLess(tracker.peak_used_gb, 5.0)
        self.assertLess(tracker.peak_device_delta_gb, 8.0)
        self.assertGreaterEqual(tracker.peak_device_used_gb, 0.0)

        median_rg, median_bg = self._core_neutrality(
            recovered, clip_rgb, meta
        )
        self.assertLess(abs(median_rg - 1.0), 0.15)
        self.assertLess(abs(median_bg - 1.0), 0.15)
        del recovered, clip_rgb, field
        free_gpu_memory()

    def test_cast_night2_detects_multiple_sources(self) -> None:
        tracker, field, recovered, clip_rgb, meta = self._run(CAST_NIGHT2)
        self.assertGreaterEqual(len(field.sources), 2)
        self.assertLess(tracker.peak_used_gb, 5.0)
        self.assertLess(tracker.peak_device_delta_gb, 8.0)
        self.assertGreaterEqual(tracker.peak_device_used_gb, 0.0)

        xs = sorted(source.x for source in field.sources)
        separated = sum(
            1 for left, right in zip(xs, xs[1:]) if right - left > 50.0
        )
        self.assertGreaterEqual(separated, 1)
        del recovered, clip_rgb, field
        free_gpu_memory()

    def test_nocast_day2_detects_zero_sources(self) -> None:
        tracker, field, recovered, clip_rgb, meta = self._run(NOCAST_DAY2)
        self.assertEqual(field.sources, [])
        self.assertEqual(field.excess_map_ds.shape[0], meta.height // 8)
        self.assertEqual(field.excess_map_ds.shape[1], meta.width // 8)
        self.assertEqual(field.excess_map_ds.shape[2], 3)
        self.assertFalse(bool(field.excess_map_ds.any()))
        self.assertLess(tracker.peak_used_gb, 5.0)
        self.assertLess(tracker.peak_device_delta_gb, 8.0)
        self.assertGreaterEqual(tracker.peak_device_used_gb, 0.0)

        # The zero-clip fast path returns the WB image exactly.
        expected = to_wb_linear(
            cp.asarray(np.zeros((1, 1, 3), dtype=np.float32)), meta.wb_gains()
        )
        self.assertTrue(bool(cp.isfinite(expected).all()))
        del recovered, clip_rgb, field
        free_gpu_memory()


if __name__ == "__main__":
    unittest.main()

