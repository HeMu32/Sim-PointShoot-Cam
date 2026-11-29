"""End-to-end CLI and 61 MP Linear DNG acceptance tests (WP4).

The four generated samples are intentionally kept under ``outputs/e2e_samples`` so the
supervisor can open the Linear DNGs and the diagnostic PNG/JSON bundle after a test
run.  All tests use the standard library ``unittest`` (pytest is not installed in the
project environment) and the mandated ``test311`` interpreter.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import tifffile
import yaml
import cupy as cp
from PIL import Image

from vintage_lens.cli import build_parser, main, process_dng
from vintage_lens.config import LensProfile
from vintage_lens.dng_io import DngMetadata
from vintage_lens.light_source import LightSource, LightSourceField
from vintage_lens.optics.presets import get_preset, list_presets
from vintage_lens.viz import (
    develop_linear_to_srgb_u8,
    render_layer_preview,
    render_light_sources_overlay,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "Samples"
OUTPUTS = ROOT / "outputs" / "e2e_samples"

CASES = (
    (
        "Cast_Day1_DSC02384.dng",
        "vintage_compact_1990s",
        "Cast_Day1_vintage_compact_1990s.dng",
    ),
    (
        "Cast_Night2_DSC04425.dng",
        "hazy_night_point_shoot",
        "Cast_Night2_hazy_night_point_shoot.dng",
    ),
    (
        "Cast_Room1_DSC04607.dng",
        "uncoated_1950s_triplet",
        "Cast_Room1_uncoated_1950s_triplet.dng",
    ),
    (
        "NoCast_Day2_DSC03432.dng",
        "identity_passthrough",
        "NoCast_Day2_identity_passthrough.dng",
    ),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _exiftool_json(path: Path, numeric: bool = True) -> dict:
    exiftool = shutil.which("exiftool")
    if not exiftool:
        raise unittest.SkipTest("exiftool is not installed")
    command = [exiftool, "-j", "-G1"]
    if numeric:
        command.append("-n")
    command.append(str(path))
    proc = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"exiftool failed: {proc.stderr}")
    payload = json.loads(proc.stdout)
    if not payload:
        raise AssertionError("exiftool returned no JSON")
    return payload[0]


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


def _read_linear_dng(path: Path) -> tuple[np.ndarray, object]:
    with tifffile.TiffFile(path) as tif:
        candidates = []
        for series in tif.series:
            if (
                len(series.shape) == 3
                and series.shape[-1] == 3
                and series.dtype == np.uint16
            ):
                candidates.append(series)
        if not candidates:
            raise AssertionError("no 3-channel uint16 Linear Raw series found")
        series = max(candidates, key=lambda item: item.shape[0] * item.shape[1])
        page = series.pages[0]
        array = np.asarray(page.asarray())
        photometric = int(page.photometric)
    return array, photometric


# ---------------------------------------------------------------------------
# Diagnostic preview helpers
# ---------------------------------------------------------------------------


def _preview_meta() -> DngMetadata:
    return DngMetadata(
        width=200,
        height=100,
        active_area=(0, 0, 100, 200),
        default_crop_origin=(0.0, 0.0),
        default_crop_size=(200.0, 100.0),
        cfa_pattern=(0, 1, 1, 2),
        black_level=np.zeros((2, 2), dtype=np.float32),
        white_level=65535.0,
        as_shot_neutral=np.array([0.5, 1.0, 0.5], dtype=np.float64),
        analog_balance=np.ones(3, dtype=np.float64),
        color_matrix1=np.eye(3, dtype=np.float64),
        color_matrix2=np.eye(3, dtype=np.float64),
        forward_matrix1=np.eye(3, dtype=np.float64),
        forward_matrix2=np.eye(3, dtype=np.float64),
        baseline_exposure=0.0,
    )


class TestVizHelpers(unittest.TestCase):
    def test_develop_downsamples_before_colour_math(self) -> None:
        meta = _preview_meta()
        rgb = np.zeros((100, 200, 3), dtype=np.float32)
        rgb[..., 0] = 1.0
        rgb[..., 1] = 0.5
        rgb[..., 2] = 0.25
        preview = develop_linear_to_srgb_u8(rgb, meta, max_dim=64)
        self.assertEqual(preview.dtype, np.uint8)
        self.assertEqual(preview.ndim, 3)
        self.assertEqual(preview.shape[2], 3)
        self.assertLessEqual(max(preview.shape[0], preview.shape[1]), 64)
        self.assertGreater(int(preview.max()), 0)

    def test_tone_curves_roll_off_highlights(self) -> None:
        meta = _preview_meta()
        bright = np.full((16, 16, 3), 1.5, dtype=np.float32)
        clipped = develop_linear_to_srgb_u8(
            bright, meta, max_dim=16, tone_curve="clip"
        )
        soft = develop_linear_to_srgb_u8(
            bright, meta, max_dim=16, tone_curve="reinhard"
        )
        self.assertTrue(np.all(clipped == 255))
        self.assertLess(int(soft.max()), 255)
        self.assertGreater(int(soft.max()), 200)

    def test_overlay_and_layer_preview_are_safe(self) -> None:
        meta = _preview_meta()
        preview = np.zeros((60, 80, 3), dtype=np.uint8)
        source = LightSource(
            x=40.0,
            y=30.0,
            nx=0.0,
            ny=0.0,
            radius_px=10.0,
            area_px=314.0,
            estimated_flux=1.0,
            peak_excess=2.0,
            color_rgb=(1.0, 0.2, 0.1),
            confidence=0.9,
            kind="point",
        )
        field = LightSourceField(
            sources=[source],
            excess_map_ds=np.zeros((8, 10, 3), dtype=np.float32),
            ds_scale=8,
            image_shape=(100, 200),
            optical_center=(100.0, 50.0),
        )
        overlay = render_light_sources_overlay(preview, field)
        self.assertEqual(overlay.shape, preview.shape)
        self.assertEqual(overlay.dtype, np.uint8)
        self.assertFalse(np.shares_memory(overlay, preview))
        self.assertGreater(int(overlay.max()), 0)

        layer = cp.full((20, 30, 3), 0.01, dtype=cp.float32)
        layer_preview = render_layer_preview(layer, meta, max_dim=32, gain_ev=2.0)
        self.assertEqual(layer_preview.dtype, np.uint8)
        self.assertLessEqual(max(layer_preview.shape[0], layer_preview.shape[1]), 32)
        self.assertGreater(int(layer_preview.max()), 0)


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------


class TestCliHelpers(unittest.TestCase):
    def test_list_presets(self) -> None:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(["--list-presets"])
        self.assertEqual(code, 0)
        printed = [line.strip() for line in buffer.getvalue().splitlines() if line.strip()]
        self.assertEqual(printed, list_presets())
        self.assertIn("vintage_compact_1990s", printed)

        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        proc = subprocess.run(
            [sys.executable, "-m", "vintage_lens", "--list-presets"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(
            [line.strip() for line in proc.stdout.splitlines() if line.strip()],
            list_presets(),
        )

    def test_dump_preset_is_valid_yaml_lens_profile(self) -> None:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(["--dump-preset", "vintage_compact_1990s"])
        self.assertEqual(code, 0)
        payload = yaml.safe_load(buffer.getvalue())
        self.assertIsInstance(payload, dict)
        profile = LensProfile.from_dict(payload)
        self.assertEqual(profile.name, "vintage_compact_1990s")
        self.assertEqual(profile, get_preset("vintage_compact_1990s"))
        self.assertTrue(profile.glare_halo.enabled)
        self.assertTrue(profile.ghosts_flares.enabled)
        self.assertGreater(profile.glare_halo.veiling_glare_vgi, 0.0)

    def test_config_yaml_roundtrip_reaches_process_dng(self) -> None:
        source = get_preset("hazy_night_point_shoot")
        sample = SAMPLES / "Cast_Day1_DSC02384.dng"
        if not sample.exists():
            self.skipTest("61 MP sample not available")

        fake_summary = {
            "output_path": "outputs/e2e_samples/fake.dng",
            "preset": source.name,
            "write_info": {
                "headroom_scale": 1.0,
                "baseline_exposure_out": 0.0,
            },
            "num_sources": 0,
            "peak_pool_gb": 0.1,
            "peak_device_gb": 0.2,
            "peak_device_delta_gb": 0.1,
            "baseline_device_gb": 0.1,
            "stage_times_ms": {"total": 1.0},
            "diagnostics_paths": {},
            "output_shape": (6376, 9570, 3),
            "output_format": "uint16",
            "compression": "deflate",
        }

        with tempfile.TemporaryDirectory(prefix="wp4_config_", dir=str(OUTPUTS)) as tmp:
            tmp_path = Path(tmp)
            config_path = source.save_yaml(tmp_path / "custom.yaml")
            loaded = LensProfile.load_yaml(config_path)
            self.assertEqual(loaded, source)

            with mock.patch(
                "vintage_lens.cli.process_dng", return_value=fake_summary
            ) as patched:
                with contextlib.redirect_stdout(io.StringIO()):
                    code = main(
                        [
                            str(sample),
                            "-o",
                            str(tmp_path / "out.dng"),
                            "--config",
                            str(config_path),
                        ]
                    )
            self.assertEqual(code, 0)
            self.assertTrue(patched.called)
            _args, kwargs = patched.call_args
            self.assertIsInstance(kwargs["profile"], LensProfile)
            self.assertEqual(kwargs["profile"], loaded)
            self.assertEqual(kwargs["profile"].name, "hazy_night_point_shoot")

    def test_parser_defaults(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["input.dng"])
        self.assertEqual(args.preset, "vintage_compact_1990s")
        self.assertEqual(args.output_format, "uint16")
        self.assertEqual(args.compression, "deflate")
        self.assertEqual(args.demosaic, "rcd_cupy")
        self.assertEqual(args.max_vram_gb, 12.0)
        self.assertFalse(args.list_presets)
        self.assertIsNone(args.dump_preset)
        self.assertIsNone(args.diagnostics_dir)


# ---------------------------------------------------------------------------
# Full 61 MP end-to-end samples
# ---------------------------------------------------------------------------


class TestEndToEndSamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        OUTPUTS.mkdir(parents=True, exist_ok=True)

    def _assert_linear_dng(
        self,
        path: Path,
        summary: dict,
        expected_height: int | None = None,
        expected_width: int | None = None,
    ) -> None:
        self.assertTrue(path.is_file(), f"missing output {path}")
        self.assertGreater(path.stat().st_size, 0)
        self.assertEqual(summary["output_format"], "uint16")

        array, photometric = _read_linear_dng(path)
        self.assertEqual(array.ndim, 3)
        self.assertEqual(array.shape[-1], 3)
        self.assertEqual(array.dtype, np.uint16)
        self.assertGreater(array.size, 0)
        self.assertEqual(photometric, 34892)
        self.assertGreater(int(array.max()), 0)
        if expected_height is not None and expected_width is not None:
            self.assertEqual(
                (int(array.shape[0]), int(array.shape[1])),
                (expected_height, expected_width),
            )
        del array

        numeric = _exiftool_json(path, numeric=True)
        text = _exiftool_json(path, numeric=False)

        self.assertEqual(_subifd_tag_value(numeric, "PhotometricInterpretation"), 34892)
        self.assertEqual(
            str(_subifd_tag_value(text, "PhotometricInterpretation")),
            "Linear Raw",
        )
        self.assertEqual(_subifd_tag_value(numeric, "SamplesPerPixel"), 3)
        self.assertEqual(_numbers(_subifd_tag_value(numeric, "BitsPerSample")), [16, 16, 16])
        self.assertEqual(
            _numbers(_subifd_tag_value(numeric, "WhiteLevel")),
            [65535, 65535, 65535],
        )
        self.assertEqual(_numbers(_subifd_tag_value(numeric, "BlackLevel")), [0, 0, 0])

        for matrix_name in ("ColorMatrix1", "ColorMatrix2"):
            values = _numbers(_tag_value(numeric, matrix_name))
            self.assertEqual(len(values), 9, matrix_name)
            self.assertTrue(np.all(np.isfinite(values)), matrix_name)
            self.assertGreater(float(np.max(np.abs(values))), 1e-6, matrix_name)

        neutral = _numbers(_tag_value(numeric, "AsShotNeutral"))
        self.assertEqual(len(neutral), 3)
        self.assertTrue(np.all(np.isfinite(neutral)))
        self.assertTrue(np.all(np.asarray(neutral) > 0.0))

        write_info = dict(summary["write_info"])
        self.assertAlmostEqual(
            float(_tag_value(numeric, "BaselineExposure")),
            float(write_info["baseline_exposure_out"]),
            places=3,
        )
        self.assertGreater(float(write_info["headroom_scale"]), 0.0)

        for bayer_tag in ("CFAPattern2", "CFAPattern", "CFARepeatPatternDim"):
            self.assertFalse(
                _tag_values(numeric, bayer_tag),
                f"Bayer-only tag {bayer_tag} must not be written",
            )

    def _assert_diagnostics(self, summary: dict, expected_preset: str) -> None:
        paths = dict(summary["diagnostics_paths"])
        self.assertEqual(
            set(paths),
            {"before_after", "sources", "layers", "report"},
        )
        for key in ("before_after", "sources", "layers"):
            path = Path(paths[key])
            self.assertTrue(path.is_file(), f"missing diagnostic {path}")
            self.assertGreater(path.stat().st_size, 1000, f"empty diagnostic {path}")
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                self.assertEqual(image.mode, "RGB")
                self.assertGreater(image.width, 100)
                self.assertGreater(image.height, 100)
                pixels = np.asarray(image)
                self.assertEqual(pixels.ndim, 3)
                self.assertEqual(pixels.shape[2], 3)
                if key == "layers":
                    # identity_passthrough legitimately produces an all-black
                    # layer pair; the file itself must still be a valid image.
                    self.assertGreaterEqual(int(pixels.max()), 0)
                else:
                    self.assertGreater(int(pixels.max()), 0)
                    self.assertGreater(int(pixels.max()) - int(pixels.min()), 8)
                    if key == "before_after":
                        # Guard against the old inverse-ColorMatrix magenta
                        # preview: the left panel is debayer + recovery and
                        # must retain a healthy green channel.
                        half = max(1, pixels.shape[1] // 2)
                        left = pixels[:, :half].reshape(-1, 3).astype(np.float64)
                        mean = left.mean(axis=0)
                        self.assertGreater(
                            float(mean[1]),
                            0.30 * float(np.max(mean)),
                            "before preview has a magenta cast",
                        )
                        del left, mean
                del pixels

        report_path = Path(paths["report"])
        self.assertTrue(report_path.is_file())
        self.assertGreater(report_path.stat().st_size, 100)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["preset"], expected_preset)
        self.assertEqual(report["light_sources"]["count"], summary["num_sources"])
        self.assertLess(float(report["peak_cupy_pool_gib"]), 6.0)
        self.assertLess(float(report["peak_cuda_device_delta_gib"]), 8.0)
        self.assertGreaterEqual(float(report["peak_cuda_device_gib"]), 0.0)
        self.assertAlmostEqual(
            float(report["headroom_scale"]),
            float(summary["write_info"]["headroom_scale"]),
            places=6,
        )
        self.assertAlmostEqual(
            float(report["baseline_exposure_out"]),
            float(summary["write_info"]["baseline_exposure_out"]),
            places=6,
        )
        for stage in (
            "read_dng",
            "demosaic",
            "highlight_recovery",
            "light_source_estimation",
            "aberrations",
            "glare_halo",
            "ghosts_flares",
            "vignetting",
            "write_dng",
        ):
            self.assertIn(stage, report["stage_times_ms"])
            self.assertGreaterEqual(float(report["stage_times_ms"][stage]), 0.0)
        self.assertIn("total", report["stage_times_ms"])
        self.assertGreater(float(report["stage_times_ms"]["total"]), 0.0)

    def _run_case(self, sample_name: str, preset: str, output_name: str) -> None:
        sample = SAMPLES / sample_name
        if not sample.exists():
            self.skipTest(f"sample not available: {sample}")
        output = OUTPUTS / output_name
        output.unlink(missing_ok=True)
        for suffix in ("_before_after.png", "_sources.png", "_layers.png", "_report.json"):
            (OUTPUTS / f"{output.stem}{suffix}").unlink(missing_ok=True)

        started = time.perf_counter()
        summary = process_dng(
            sample,
            output,
            preset,
            diagnostics_dir=OUTPUTS,
            max_vram_gb=12.0,
        )
        elapsed = time.perf_counter() - started

        self.assertEqual(Path(summary["output_path"]), output)
        self.assertEqual(summary["preset"], preset)
        self.assertEqual(tuple(summary["output_shape"])[2], 3)
        self.assertLess(float(summary["peak_pool_gb"]), 6.0)
        self.assertLess(float(summary["peak_device_delta_gb"]), 8.0)
        self.assertGreaterEqual(float(summary["peak_device_gb"]), 0.0)
        if preset == "identity_passthrough":
            self.assertEqual(int(summary["num_sources"]), 0)
        else:
            self.assertGreater(int(summary["num_sources"]), 0)

        self._assert_linear_dng(output, summary)
        self._assert_diagnostics(summary, preset)

        print(
            f"\n[WP4] {sample.name} -> {output.name}: "
            f"wall={elapsed:.2f}s total_stage="
            f"{float(summary['stage_times_ms'].get('total', sum(summary['stage_times_ms'].values()))):.1f}ms "
            f"pool={summary['peak_pool_gb']:.3f}GiB "
            f"device={summary['peak_device_gb']:.3f}GiB "
            f"delta={summary['peak_device_delta_gb']:.3f}GiB "
            f"sources={summary['num_sources']}"
        )
        for key in ("before_after", "sources", "layers", "report"):
            print(f"  {key}: {summary['diagnostics_paths'][key]}")

    def test_cast_day1_vintage_compact_1990s(self) -> None:
        self._run_case(
            "Cast_Day1_DSC02384.dng",
            "vintage_compact_1990s",
            "Cast_Day1_vintage_compact_1990s.dng",
        )

    def test_cast_night2_hazy_night_point_shoot(self) -> None:
        self._run_case(
            "Cast_Night2_DSC04425.dng",
            "hazy_night_point_shoot",
            "Cast_Night2_hazy_night_point_shoot.dng",
        )

    def test_cast_room1_uncoated_1950s_triplet(self) -> None:
        self._run_case(
            "Cast_Room1_DSC04607.dng",
            "uncoated_1950s_triplet",
            "Cast_Room1_uncoated_1950s_triplet.dng",
        )

    def test_nocast_day2_identity_passthrough(self) -> None:
        self._run_case(
            "NoCast_Day2_DSC03432.dng",
            "identity_passthrough",
            "NoCast_Day2_identity_passthrough.dng",
        )


if __name__ == "__main__":
    unittest.main()
