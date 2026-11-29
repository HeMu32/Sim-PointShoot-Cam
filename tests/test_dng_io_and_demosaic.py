"""Tests for DNG I/O, CuPy RCD demosaicing, and VRAM tracking."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import io
import json
import math
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import cupy as cp
import numpy as np
import tifffile

from vintage_lens.demosaic import (
    BilinearCupyDemosaicer,
    RawpyDemosaicer,
    RcdCupyDemosaicer,
    demosaic_bayer,
)
from vintage_lens.dng_io import DngMetadata, read_bayer_dng, write_linear_dng
from vintage_lens.utils.vram import VramTracker, free_gpu_memory, get_vram_stats

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "Samples"
OUTPUTS = ROOT / "outputs"

PATTERNS = {
    "RGGB": (0, 1, 1, 2),
    "BGGR": (2, 1, 1, 0),
    "GRBG": (1, 0, 2, 1),
    "GBRG": (1, 2, 0, 1),
}

NO_CAST = SAMPLES / "NoCast_Day2_DSC03432.dng"
CAST = SAMPLES / "Cast_Day1_DSC02384.dng"

_SAMPLE_CACHE: dict[str, tuple[np.ndarray, np.ndarray, DngMetadata]] = {}


def _read_sample(path: Path) -> tuple[np.ndarray, np.ndarray, DngMetadata]:
    key = str(path)
    if key not in _SAMPLE_CACHE:
        _SAMPLE_CACHE[key] = read_bayer_dng(path)
    return _SAMPLE_CACHE[key]


def _mosaic(rgb: np.ndarray, pattern: tuple[int, int, int, int]) -> np.ndarray:
    h, w = rgb.shape[:2]
    raw = np.zeros((h, w), dtype=np.float32)
    for y in range(2):
        for x in range(2):
            raw[y::2, x::2] = rgb[y::2, x::2, pattern[y * 2 + x]]
    return raw


def _cfa_mask(pattern: tuple[int, int, int, int], shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=bool)
    for y in range(2):
        for x in range(2):
            mask[y::2, x::2] = pattern[y * 2 + x] != 1
    return mask


def _exiftool_json(path: Path) -> dict:
    exiftool = shutil.which("exiftool")
    if not exiftool:
        raise unittest.SkipTest("exiftool is not installed")
    proc = subprocess.run(
        [exiftool, "-j", "-G1", "-n", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"exiftool failed: {proc.stderr}")
    payload = json.loads(proc.stdout)
    if not payload:
        raise AssertionError("exiftool returned no JSON")
    return payload[0]


def _exiftool_warnings(path: Path) -> str:
    """Return ExifTool warning text for a written DNG.

    ``IgnoreMinorErrors`` is needed because the preserved ProfileHueSatMap and
    ProfileLookTable LUTs exceed ExifTool's default "large array" decode limit;
    the warning is about ExifTool's display limit, not a malformed tag.
    """

    exiftool = shutil.which("exiftool")
    if not exiftool:
        raise unittest.SkipTest("exiftool is not installed")
    proc = subprocess.run(
        [
            exiftool,
            "-api",
            "IgnoreMinorErrors=1",
            "-Warning",
            "-a",
            "-s",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"exiftool failed: {proc.stderr}")
    return proc.stdout.strip()


def _tag_values(data: dict, name: str) -> list:
    suffix = ":" + name
    return [value for key, value in data.items() if key.endswith(suffix)]


def _tag_value(data: dict, name: str):
    values = _tag_values(data, name)
    if not values:
        raise AssertionError(f"tag {name!r} not found in exiftool output")
    return values[0]


def _subifd_tag_value(data: dict, name: str):
    suffix = ":" + name
    for key, value in data.items():
        if key.startswith("SubIFD") and key.endswith(suffix):
            return value
    return _tag_value(data, name)


def _numbers(value) -> list[float]:
    if isinstance(value, str):
        return [float(part) for part in value.split()]
    if isinstance(value, (list, tuple, np.ndarray)):
        return [float(part) for part in np.asarray(value).reshape(-1)]
    return [float(value)]


def _read_linear_dng(path: Path) -> np.ndarray:
    with tifffile.TiffFile(path) as tif:
        candidates = []
        for series in tif.series:
            if len(series.shape) == 3 and series.shape[-1] == 3:
                if series.dtype != np.uint8:
                    candidates.append(series)
        if not candidates:
            raise AssertionError("no 3-channel non-preview series found in Linear DNG")
        series = max(candidates, key=lambda s: s.shape[0] * s.shape[1])
        return np.asarray(series.pages[0].asarray())


class TestDemosaicSynthetic(unittest.TestCase):
    def setUp(self) -> None:
        free_gpu_memory()

    def tearDown(self) -> None:
        free_gpu_memory()

    def test_flat_patch_reproduction_all_patterns(self) -> None:
        h, w = 128, 160
        colors = (0.78, 0.22, 0.46)
        rgb = np.empty((h, w, 3), dtype=np.float32)
        rgb[..., 0] = colors[0]
        rgb[..., 1] = colors[1]
        rgb[..., 2] = colors[2]
        for name, pattern in PATTERNS.items():
            with self.subTest(pattern=name):
                raw = cp.asarray(_mosaic(rgb, pattern))
                for backend in ("rcd_cupy", "bilinear_cupy"):
                    out, clip = demosaic_bayer(raw, pattern, None, backend=backend)
                    cp.cuda.Stream.null.synchronize()
                    out_np = cp.asnumpy(out)
                    self.assertEqual(out_np.shape, (h, w, 3))
                    self.assertEqual(clip.shape, (h, w, 3))
                    self.assertFalse(bool(clip.any()))
                    interior = out_np[16:-16, 16:-16]
                    mae = float(np.mean(np.abs(interior - np.asarray(colors))))
                    self.assertLess(mae, 1e-3, f"{name}/{backend} flat MAE={mae}")

    def test_smooth_gradient_all_patterns(self) -> None:
        h, w = 128, 160
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        rgb = np.empty((h, w, 3), dtype=np.float32)
        rgb[..., 0] = 0.10 + 0.60 * x / (w - 1)
        rgb[..., 1] = 0.10 + 0.50 * y / (h - 1)
        rgb[..., 2] = 0.10 + 0.30 * (x + y) / (w + h - 2)
        for name, pattern in PATTERNS.items():
            with self.subTest(pattern=name):
                out, _ = demosaic_bayer(
                    cp.asarray(_mosaic(rgb, pattern)), pattern, None, "rcd_cupy"
                )
                out_np = cp.asnumpy(out)
                mae = float(
                    np.mean(
                        np.abs(out_np[16:-16, 16:-16] - rgb[16:-16, 16:-16])
                    )
                )
                self.assertLess(mae, 1e-3, f"{name} gradient MAE={mae}")

    def test_zero_one_finite_all_patterns(self) -> None:
        h, w = 64, 64
        for value in (0.0, 1.0):
            for name, pattern in PATTERNS.items():
                with self.subTest(value=value, pattern=name):
                    raw = cp.full((h, w), value, dtype=cp.float32)
                    for backend in ("rcd_cupy", "bilinear_cupy"):
                        out, _ = demosaic_bayer(raw, pattern, None, backend)
                        cp.cuda.Stream.null.synchronize()
                        self.assertTrue(bool(cp.isfinite(out).all()))
                        self.assertGreaterEqual(float(out.min()), 0.0)
                        self.assertLessEqual(float(out.max()), 1.01)

    def test_clip_mask_rgb_propagation(self) -> None:
        h, w = 48, 64
        rng = np.random.default_rng(1234)
        raw = cp.asarray(rng.random((h, w), dtype=np.float32))
        clip_cfa = cp.asarray(rng.random((h, w)) > 0.90)
        mask_np = cp.asnumpy(clip_cfa)
        for name, pattern in PATTERNS.items():
            with self.subTest(pattern=name):
                out, clip_rgb = demosaic_bayer(raw, pattern, clip_cfa, "rcd_cupy")
                cp.cuda.Stream.null.synchronize()
                self.assertEqual(out.shape, (h, w, 3))
                expected = np.zeros((h, w, 3), dtype=bool)
                for y in range(h):
                    for x in range(w):
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                yy, xx = y + dy, x + dx
                                if not (0 <= yy < h and 0 <= xx < w):
                                    continue
                                if not mask_np[yy, xx]:
                                    continue
                                channel = pattern[(yy % 2) * 2 + (xx % 2)]
                                expected[y, x, channel] = True
                np.testing.assert_array_equal(cp.asnumpy(clip_rgb), expected)

    def test_zone_plate_finite_all_patterns(self) -> None:
        h, w = 160, 160
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        radial = 0.06 * (x * x + y * y)
        rgb = np.empty((h, w, 3), dtype=np.float32)
        rgb[..., 0] = 0.50 + 0.40 * np.cos(radial)
        rgb[..., 1] = 0.50 + 0.40 * np.cos(1.10 * radial + 0.5)
        rgb[..., 2] = 0.50 + 0.40 * np.cos(0.90 * radial + 1.0)
        rgb = np.clip(rgb, 0.0, 1.0)
        for name, pattern in PATTERNS.items():
            with self.subTest(pattern=name):
                out, _ = demosaic_bayer(
                    cp.asarray(_mosaic(rgb, pattern)), pattern, None, "rcd_cupy"
                )
                out_np = cp.asnumpy(out)
                self.assertTrue(np.isfinite(out_np).all())
                self.assertGreaterEqual(float(out_np.min()), 0.0)
                self.assertLess(float(out_np.max()), 2.0)
                means = out_np[16:-16, 16:-16].mean(axis=(0, 1))
                expected_means = rgb[16:-16, 16:-16].mean(axis=(0, 1))
                np.testing.assert_allclose(means, expected_means, atol=0.10)

    def test_rcd_suppresses_zipper_on_high_contrast_edge(self) -> None:
        h, w = 128, 144
        y, x = np.mgrid[0:h, 0:w]
        vertical = x > w // 2
        horizontal = y > h // 2
        high = np.array([0.90, 0.90, 0.40], dtype=np.float32)
        low = np.array([0.05, 0.05, 0.10], dtype=np.float32)
        for orientation, edge in (("vertical", vertical), ("horizontal", horizontal)):
            for polarity in ("bright_to_dark", "dark_to_bright"):
                left, right = (
                    (high, low) if polarity == "bright_to_dark" else (low, high)
                )
                rgb = np.empty((h, w, 3), dtype=np.float32)
                for c in range(3):
                    rgb[..., c] = np.where(edge, right[c], left[c])
                for name, pattern in PATTERNS.items():
                    with self.subTest(
                        orientation=orientation,
                        polarity=polarity,
                        pattern=name,
                    ):
                        raw = cp.asarray(_mosaic(rgb, pattern))
                        green_mask = _cfa_mask(pattern, (h, w))
                        errors = {}
                        for backend in ("rcd_cupy", "bilinear_cupy"):
                            out, _ = demosaic_bayer(raw, pattern, None, backend)
                            out_np = cp.asnumpy(out)
                            err = np.abs(out_np[..., 1] - rgb[..., 1])[
                                green_mask
                            ][16:-16]
                            errors[backend] = float(err.mean())
                        self.assertLess(
                            errors["rcd_cupy"],
                            errors["bilinear_cupy"],
                            f"{orientation}/{polarity}/{name} RCD green MAE "
                            f"{errors['rcd_cupy']} vs bilinear "
                            f"{errors['bilinear_cupy']}",
                        )


class TestDngRead(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_nocast, cls.clip_nocast, cls.meta_nocast = _read_sample(NO_CAST)
        cls.raw_cast, cls.clip_cast, cls.meta_cast = _read_sample(CAST)

    def test_no_cast_metadata(self) -> None:
        meta = self.meta_nocast
        self.assertEqual(meta.width, 9566)
        self.assertEqual(meta.height, 6376)
        self.assertEqual(meta.active_area, (0, 0, 6376, 9566))
        self.assertEqual(meta.cfa_pattern, (0, 1, 1, 2))
        self.assertEqual(meta.black_level.shape, (2, 2))
        np.testing.assert_allclose(meta.black_level, 512.0, atol=1e-3)
        self.assertAlmostEqual(meta.white_level, 16380.0, delta=1e-3)
        self.assertAlmostEqual(meta.baseline_exposure, 0.35, places=6)
        self.assertAlmostEqual(meta.linear_response_limit, 1.0, places=6)
        np.testing.assert_allclose(
            meta.as_shot_neutral,
            np.array([0.389947, 1.0, 0.56202]),
            atol=1e-6,
        )
        self.assertIsNotNone(meta.color_matrix1)
        self.assertIsNotNone(meta.color_matrix2)
        self.assertEqual(meta.color_matrix1.shape, (3, 3))
        self.assertEqual(meta.color_matrix2.shape, (3, 3))
        np.testing.assert_allclose(
            meta.color_matrix1[0],
            np.array([0.9185, -0.4857, 0.0505]),
            atol=1e-6,
        )
        self.assertEqual(meta.default_crop_origin, (32.0, 20.0))
        self.assertEqual(meta.default_crop_size, (9504.0, 6336.0))
        self.assertEqual(meta.profile_name, "Adobe Standard")
        self.assertEqual(meta.profile_hue_sat_map_dims, (90, 30, 1))
        self.assertEqual(meta.profile_hue_sat_map_data1.shape, (8100,))
        self.assertEqual(meta.profile_look_table_dims, (36, 8, 16))
        self.assertEqual(meta.profile_look_table_data.shape, (13824,))
        self.assertEqual(meta.noise_profile.shape, (6,))
        self.assertEqual(meta.make, "SONY")
        self.assertEqual(meta.model, "ILCE-7RM5")
        self.assertEqual(meta.unique_camera_model, "Sony ILCE-7RM5")
        self.assertEqual(meta.lens_model, "FE 24-70mm F2.8 GM II")
        self.assertAlmostEqual(meta.exposure_time, 1.0 / 400.0, places=9)
        self.assertAlmostEqual(meta.f_number, 5.6, places=6)
        self.assertEqual(meta.iso, 100)
        self.assertAlmostEqual(meta.focal_length, 24.0, places=6)
        self.assertEqual(meta.datetime_original, "2026:11:01 17:04:29")
        self.assertIsNotNone(meta.dng_lens_info)
        self.assertEqual(meta.dng_lens_info.shape, (4,))

    def test_no_cast_radiometry(self) -> None:
        raw = self.raw_nocast
        clip = self.clip_nocast
        self.assertEqual(raw.shape, (6376, 9566))
        self.assertEqual(raw.dtype, np.float32)
        self.assertEqual(clip.shape, raw.shape)
        self.assertEqual(clip.dtype, np.bool_)
        self.assertTrue(bool(np.isfinite(raw).all()))
        self.assertGreaterEqual(float(raw.min()), 0.0)
        self.assertLess(float(raw.max()), 1.01)
        self.assertLess(float(clip.mean()), 0.01)

    def test_cast_metadata_and_clipping(self) -> None:
        meta = self.meta_cast
        self.assertEqual(meta.width, 9570)
        self.assertEqual(meta.height, 6376)
        self.assertEqual(meta.active_area, (0, 0, 6376, 9570))
        self.assertEqual(meta.cfa_pattern, (0, 1, 1, 2))
        self.assertAlmostEqual(meta.white_level, 16383.0, delta=1e-3)
        self.assertAlmostEqual(meta.baseline_exposure, 0.35, places=6)
        np.testing.assert_allclose(
            meta.as_shot_neutral,
            np.array([0.432068, 1.0, 0.498539]),
            atol=1e-6,
        )
        self.assertEqual(self.raw_cast.shape, (6376, 9570))
        self.assertEqual(self.clip_cast.shape, (6376, 9570))
        self.assertGreater(float(self.clip_cast.mean()), 0.005)

    def test_wb_gains(self) -> None:
        gains = self.meta_nocast.wb_gains()
        self.assertEqual(gains.shape, (3,))
        self.assertEqual(gains.dtype, np.float32)
        self.assertAlmostEqual(float(np.min(gains)), 1.0, places=6)
        self.assertAlmostEqual(float(gains[1]), 1.0, places=6)
        self.assertGreater(float(gains[0]), 1.0)
        self.assertGreater(float(gains[2]), 1.0)

    def test_active_area_phase_adjustment(self) -> None:
        h, w = 16, 20
        raw = np.arange(h * w, dtype=np.uint16).reshape(h, w)
        path = OUTPUTS / "wp1_test_crop_phase.dng"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with tifffile.TiffWriter(path, bigtiff=False) as tif:
                tif.write(
                    raw,
                    photometric=32803,
                    subfiletype=0,
                    metadata=None,
                    extratags=[
                        (33421, "H", 2, (2, 2), True),
                        (33422, "B", 4, (0, 1, 1, 2), True),
                        (50713, "H", 2, (2, 2), True),
                        (50714, "2I", 4, (100, 1, 200, 1, 300, 1, 400, 1), True),
                        (50717, "I", 1, (4000,), True),
                        (50829, "I", 4, (1, 1, 15, 19), True),
                    ],
                )
            _, _, meta = read_bayer_dng(path)
            self.assertEqual(meta.cfa_pattern, (2, 1, 1, 0))
            self.assertEqual(meta.active_area, (0, 0, 14, 18))
            np.testing.assert_allclose(
                meta.black_level,
                np.array([[400.0, 300.0], [200.0, 100.0]], dtype=np.float32),
            )
        finally:
            path.unlink(missing_ok=True)


class TestLinearDngRoundtrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        raw, clip, meta = _read_sample(NO_CAST)
        h, w = 384, 512
        crop = np.asarray(raw[:h, :w], dtype=np.float32)
        cls.meta = dataclasses.replace(
            meta,
            width=w,
            height=h,
            active_area=(0, 0, h, w),
            default_crop_origin=(0.0, 0.0),
            default_crop_size=(float(w), float(h)),
        )
        rgb, _ = demosaic_bayer(
            cp.asarray(crop), cls.meta.cfa_pattern, None, "rcd_cupy"
        )
        cp.cuda.Stream.null.synchronize()
        cls.rgb = cp.asnumpy(rgb)
        OUTPUTS.mkdir(parents=True, exist_ok=True)
        cls.tmp = tempfile.TemporaryDirectory(prefix="wp1_", dir=str(OUTPUTS))
        cls.tmp_path = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()
        free_gpu_memory()

    def test_uint16_roundtrip_and_tags(self) -> None:
        path = self.tmp_path / "linear_uint16.dng"
        stderr_buf = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf):
            summary = write_linear_dng(
                path,
                self.rgb,
                self.meta,
                output_format="uint16",
                compression="deflate",
            )
        self.assertEqual(stderr_buf.getvalue(), "")
        self.assertEqual(summary["output_format"], "uint16")
        self.assertEqual(summary["shape"], (384, 512, 3))
        self.assertGreater(summary["file_size_bytes"], 0)
        scale = float(summary["headroom_scale"])
        self.assertGreaterEqual(scale, 1.0)
        self.assertLessEqual(scale, 16.0)
        self.assertAlmostEqual(
            summary["baseline_exposure_out"],
            self.meta.baseline_exposure + math.log2(scale),
            places=6,
        )

        scaled = np.clip(
            self.rgb * np.float32(1.0 / scale),
            np.float32(0.0),
            np.float32(1.0),
        )
        expected = np.rint(scaled * np.float32(65535.0)).astype(np.uint16)
        actual = _read_linear_dng(path)
        np.testing.assert_array_equal(actual, expected)

        data = _exiftool_json(path)
        self.assertEqual(_subifd_tag_value(data, "PhotometricInterpretation"), 34892)
        self.assertEqual(_subifd_tag_value(data, "SamplesPerPixel"), 3)
        self.assertEqual(_numbers(_subifd_tag_value(data, "BitsPerSample")), [16, 16, 16])
        sample_format = _tag_values(data, "SampleFormat")
        if sample_format:
            self.assertEqual(_numbers(sample_format[0]), [1, 1, 1])
        self.assertEqual(_numbers(_subifd_tag_value(data, "WhiteLevel")), [65535, 65535, 65535])
        self.assertEqual(_numbers(_subifd_tag_value(data, "BlackLevel")), [0, 0, 0])
        self.assertEqual(_numbers(_subifd_tag_value(data, "BlackLevelRepeatDim")), [1, 1])
        self.assertAlmostEqual(
            float(_tag_value(data, "BaselineExposure")),
            float(summary["baseline_exposure_out"]),
            places=5,
        )
        np.testing.assert_allclose(
            _numbers(_tag_value(data, "ColorMatrix1")),
            np.asarray(self.meta.color_matrix1).reshape(-1),
            atol=2e-6,
        )
        np.testing.assert_allclose(
            _numbers(_tag_value(data, "ColorMatrix2")),
            np.asarray(self.meta.color_matrix2).reshape(-1),
            atol=2e-6,
        )
        np.testing.assert_allclose(
            _numbers(_tag_value(data, "AsShotNeutral")),
            np.asarray(self.meta.as_shot_neutral).reshape(-1),
            atol=2e-6,
        )
        self.assertEqual(_numbers(_subifd_tag_value(data, "DefaultCropOrigin")), [0, 0])
        self.assertEqual(_numbers(_subifd_tag_value(data, "DefaultCropSize")), [512, 384])
        self.assertEqual(_numbers(_subifd_tag_value(data, "ActiveArea")), [0, 0, 384, 512])
        self.assertFalse(_tag_values(data, "CFAPattern2"))
        self.assertFalse(_tag_values(data, "CFAPattern"))
        self.assertFalse(_tag_values(data, "CFARepeatPatternDim"))
        self.assertFalse(_tag_values(data, "LinearizationTable"))
        self.assertEqual(_exiftool_warnings(path), "")

    def test_float32_roundtrip_and_tags(self) -> None:
        path = self.tmp_path / "linear_float32.dng"
        stderr_buf = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf):
            summary = write_linear_dng(
                path,
                self.rgb,
                self.meta,
                output_format="float32",
                compression="deflate",
            )
        self.assertEqual(stderr_buf.getvalue(), "")
        self.assertEqual(summary["output_format"], "float32")
        self.assertAlmostEqual(summary["headroom_scale"], 1.0, places=9)
        self.assertAlmostEqual(
            summary["baseline_exposure_out"], self.meta.baseline_exposure, places=9
        )
        expected = np.maximum(self.rgb, 0.0).astype(np.float32)
        actual = _read_linear_dng(path)
        np.testing.assert_array_equal(actual, expected)

        data = _exiftool_json(path)
        self.assertEqual(_subifd_tag_value(data, "PhotometricInterpretation"), 34892)
        self.assertEqual(_subifd_tag_value(data, "SamplesPerPixel"), 3)
        self.assertEqual(_numbers(_subifd_tag_value(data, "BitsPerSample")), [32, 32, 32])
        self.assertEqual(_numbers(_subifd_tag_value(data, "SampleFormat")), [3, 3, 3])
        self.assertEqual(_numbers(_subifd_tag_value(data, "WhiteLevel")), [1, 1, 1])
        self.assertEqual(_numbers(_subifd_tag_value(data, "BlackLevel")), [0, 0, 0])
        self.assertAlmostEqual(
            float(_tag_value(data, "BaselineExposure")),
            float(self.meta.baseline_exposure),
            places=6,
        )
        self.assertFalse(_tag_values(data, "CFAPattern2"))
        self.assertFalse(_tag_values(data, "CFAPattern"))
        self.assertEqual(_exiftool_warnings(path), "")

    def test_preview_uses_baseline_exposure_and_downsampled(self) -> None:
        h, w = 1152, 1536
        meta = dataclasses.replace(
            self.meta,
            width=w,
            height=h,
            active_area=(0, 0, h, w),
            default_crop_origin=(0.0, 0.0),
            default_crop_size=(float(w), float(h)),
            baseline_exposure=1.0,
            as_shot_neutral=np.ones(3, dtype=np.float64),
            analog_balance=np.ones(3, dtype=np.float64),
            color_matrix1=np.eye(3, dtype=np.float64),
            color_matrix2=np.eye(3, dtype=np.float64),
        )
        rgb = np.full((h, w, 3), 0.10, dtype=np.float32)
        path = self.tmp_path / "preview_exposure.dng"
        write_linear_dng(
            path,
            rgb,
            meta,
            output_format="uint16",
            compression=None,
            headroom_scale=2.56,
            generate_preview=True,
        )
        with tifffile.TiffFile(path) as tif:
            preview = np.asarray(tif.pages[0].asarray())
        self.assertEqual(preview.shape[2], 3)
        self.assertEqual(preview.shape[:2], (576, 768))
        self.assertLessEqual(max(preview.shape[0], preview.shape[1]), 1024)
        # 0.10 * 2**BaselineExposure(1.0) = 0.20; sRGB OETF(0.20) ~= 0.484.
        # The old code divided by headroom 2.56 and rendered ~0.22 (56/255).
        self.assertGreater(float(preview.mean()), 100.0)

    def test_dcraw_identifies_uncompressed_linear_dng(self) -> None:
        dcraw = shutil.which("dcraw")
        if not dcraw:
            self.skipTest("dcraw is not installed")
        path = self.tmp_path / "linear_uint16_uncompressed.dng"
        write_linear_dng(
            path,
            self.rgb,
            self.meta,
            output_format="uint16",
            compression=None,
        )
        proc = subprocess.run(
            [dcraw, "-i", "-v", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        # dcraw 9.27/9.28 supports uncompressed LinearRaw identification.
        # Its TIFF/Deflate reader does not identify Deflate-compressed
        # LinearRaw, so the dcraw compatibility check uses an uncompressed
        # copy while the default writer output remains Deflate-compressed.
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("Number of raw images: 1", proc.stdout)
        self.assertIn("Full size:", proc.stdout)
        self.assertIn("Raw colors: 3", proc.stdout)


class TestVramTracker(unittest.TestCase):
    def test_stats_and_free(self) -> None:
        free_gpu_memory()
        stats = get_vram_stats()
        for key in (
            "used_mb",
            "pool_total_mb",
            "device_used_mb",
            "device_total_mb",
        ):
            self.assertIn(key, stats)
            self.assertGreaterEqual(stats[key], 0.0)
        self.assertGreater(stats["device_total_mb"], 0.0)

    def test_stage_summary_and_enforce_limit(self) -> None:
        free_gpu_memory()
        tracker = VramTracker(max_vram_gb=12.0)
        with tracker.stage("small"):
            x = cp.ones((1024, 1024), dtype=cp.float32)
            _ = x * 2.0
            cp.cuda.Stream.null.synchronize()
        self.assertEqual(len(tracker.stages), 1)
        self.assertGreater(tracker.stages[0].elapsed_ms, 0.0)
        self.assertGreaterEqual(tracker.peak_used_gb, 0.0)
        self.assertIn("small", tracker.summary())

        strict = VramTracker(max_vram_gb=1e-9, enforce_limit=True)
        with self.assertRaises(MemoryError):
            with strict.stage("too_large"):
                cp.zeros((1024,), dtype=cp.float32)

    def test_rawpy_adapter_helpful_import_error(self) -> None:
        if importlib.util.find_spec("rawpy") is not None:
            self.skipTest("rawpy is installed")
        with self.assertRaises(ImportError) as ctx:
            RawpyDemosaicer()
        self.assertIn("rawpy", str(ctx.exception))


class TestFullResVram(unittest.TestCase):
    def test_61mp_read_demosaic_peak_vram_and_runtime(self) -> None:
        free_gpu_memory()
        warm = cp.zeros((64, 64), dtype=cp.float32)
        demosaic_bayer(warm, (0, 1, 1, 2), None, "rcd_cupy")
        cp.cuda.Stream.null.synchronize()
        free_gpu_memory()

        tracker = VramTracker(max_vram_gb=12.0)
        with tracker.stage("61mp_read_and_demosaic"):
            raw, clip, meta = _read_sample(NO_CAST)
            raw_gpu = cp.asarray(raw)
            clip_gpu = cp.asarray(clip)
            t0 = time.perf_counter()
            rgb, clip_rgb = demosaic_bayer(
                raw_gpu, meta.cfa_pattern, clip_gpu, "rcd_cupy"
            )
            cp.cuda.Stream.null.synchronize()
            demosaic_s = time.perf_counter() - t0

        self.assertEqual(rgb.shape, (meta.height, meta.width, 3))
        self.assertEqual(clip_rgb.shape, (meta.height, meta.width, 3))
        self.assertTrue(bool(cp.isfinite(rgb).all()))
        self.assertGreaterEqual(float(rgb.min()), 0.0)
        self.assertLess(float(rgb.max()), 1.01)
        self.assertLess(demosaic_s, 0.5, f"61 MP RCD took {demosaic_s:.3f} s")
        self.assertLess(
            tracker.peak_used_gb,
            4.0,
            f"pool peak {tracker.peak_used_gb:.3f} GiB",
        )
        self.assertLess(
            tracker.peak_device_used_gb,
            12.0,
            f"device peak {tracker.peak_device_used_gb:.3f} GiB",
        )
        del rgb, clip_rgb, raw_gpu, clip_gpu
        free_gpu_memory()


if __name__ == "__main__":
    unittest.main()
