"""WP5 tests: calibrated light-source weighting and caustic rainbow flares.

The suite is written with the standard library ``unittest`` because ``pytest`` is
not installed in the project environment.  Every GPU metric is read only after an
explicit stream synchronisation, and cached GPU blocks are released in ``setUp`` /
``tearDown``.
"""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import cupy as cp
import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont

from vintage_lens.cli import process_dng
from vintage_lens.config import CausticFlareConfig, GhostsFlaresConfig
from vintage_lens.demosaic import demosaic_bayer
from vintage_lens.dng_io import DngMetadata, read_bayer_dng
from vintage_lens.highlight_recovery import recover_highlights_wb
from vintage_lens.light_source import (
    DefaultLightSourceEstimator,
    LightSource,
    ManualLightSourceEstimator,
)
from vintage_lens.optics import (
    OpticalPipeline,
    apply_ghosts_flares,
    get_preset,
    half_diagonal,
    list_presets,
    optical_center_px,
    render_caustic_flares,
    spectral_response,
)
from vintage_lens.utils.vram import free_gpu_memory

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "Samples"
OUTPUTS = ROOT / "outputs"
CAUSTIC_OUTPUTS = OUTPUTS / "caustic_samples"

CAST_DAY1 = SAMPLES / "Cast_Day1_DSC02384.dng"
CAST_NIGHT2 = SAMPLES / "Cast_Night2_DSC04425.dng"
CAST_ROOM1 = SAMPLES / "Cast_Room1_DSC04607.dng"
NOCAST_DAY1 = SAMPLES / "NoCast_Day1_DSC03487.dng"
NOCAST_DAY2 = SAMPLES / "NoCast_Day2_DSC03432.dng"

PATTERN_RGGB = (0, 1, 1, 2)
GAINS = np.array([2.315, 1.0, 2.004], dtype=np.float32)
AS_SHOT_NEUTRAL = (1.0 / GAINS) / np.min(1.0 / GAINS)
AS_SHOT_NEUTRAL = AS_SHOT_NEUTRAL.astype(np.float64)
CLIP_MARGIN = 0.985


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sync() -> None:
    cp.cuda.Stream.null.synchronize()


def _make_meta(width: int, height: int) -> DngMetadata:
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


def _clip_from_wb(rgb_wb: np.ndarray) -> np.ndarray:
    return rgb_wb >= (GAINS[None, None, :] * CLIP_MARGIN)


def _sun_scene() -> tuple[np.ndarray, np.ndarray]:
    height = width = 512
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    radius = np.hypot(xx - 300.0, yy - 220.0)
    scene = np.full((height, width, 3), 0.18, dtype=np.float32)
    scene[(radius > 55.0) & (radius <= 110.0)] = 1.10
    scene[radius <= 55.0] = 3.0
    return scene, _clip_from_wb(scene)


def _tiny_specular_scene() -> tuple[np.ndarray, np.ndarray]:
    height = width = 512
    scene = np.full((height, width, 3), 0.18, dtype=np.float32)
    scene[192:216, 192:216, 0] = 1.20
    scene[192:216, 192:216, 1] = 1.00
    scene[192:216, 192:216, 2] = 0.90
    return scene, _clip_from_wb(scene)


def _night_lamp_scene() -> tuple[np.ndarray, np.ndarray]:
    height = width = 512
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    radius = np.hypot(xx - 340.0, yy - 300.0)
    scene = np.full((height, width, 3), 0.004, dtype=np.float32)
    scene[radius <= 14.0] = 3.0
    return scene, _clip_from_wb(scene)


def _field_for_source(
    height: int,
    width: int,
    rho: float,
    phi: float,
    *,
    peak_excess: float = 20.0,
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
):
    return ManualLightSourceEstimator(
        [
            (
                rho * math.cos(phi),
                rho * math.sin(phi),
                20.0,
                peak_excess,
                color,
            )
        ],
        ds_scale=8,
        image_shape=(height, width),
    ).estimate(None, None, None)


def _estimate_sample(path: Path):
    raw, clip_cfa, meta = read_bayer_dng(path)
    rgb, clip_rgb = demosaic_bayer(
        cp.asarray(raw), meta.cfa_pattern, cp.asarray(clip_cfa), "rcd_cupy"
    )
    recovered = recover_highlights_wb(
        rgb, clip_rgb, meta.wb_gains(), mode="reconstruct_color"
    )
    field = DefaultLightSourceEstimator().estimate(recovered, clip_rgb, meta)
    _sync()
    return field, meta


def _source_metrics(field) -> dict[str, float]:
    strengths = [float(source.flare_strength) for source in field.sources]
    return {
        "count": float(len(strengths)),
        "total": float(sum(strengths)),
        "max": float(max(strengths, default=0.0)),
        "mean": float(np.mean(strengths)) if strengths else 0.0,
    }


def _read_linear_dng(path: Path) -> tuple[np.ndarray, int]:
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
        page = series.pages[0]
        photometric = int(page.tags["PhotometricInterpretation"].value)
        array = page.asarray()
    return array, photometric


def _symmetry_error(a: cp.ndarray, b: cp.ndarray) -> float:
    numerator = float(cp.linalg.norm(cp.rot90(a) - b))
    denominator = float(cp.linalg.norm(b))
    return numerator / max(denominator, 1e-12)


# ---------------------------------------------------------------------------
# Calibrated, proportional light-source estimator
# ---------------------------------------------------------------------------


class TestProportionalLightSourceCalibration(unittest.TestCase):
    def setUp(self) -> None:
        free_gpu_memory()

    def tearDown(self) -> None:
        free_gpu_memory()

    def test_tiny_mild_specular_is_far_weaker_than_sun(self) -> None:
        meta = _make_meta(512, 512)

        sun_scene, sun_clip = _sun_scene()
        sun_field = DefaultLightSourceEstimator().estimate(
            cp.asarray(sun_scene), cp.asarray(sun_clip), meta
        )
        self.assertGreaterEqual(len(sun_field.sources), 1)
        sun = max(sun_field.sources, key=lambda source: source.flare_strength)
        self.assertGreater(
            sun.flare_strength, 0.55, "a full 3-channel sun must pass"
        )
        self.assertGreater(sun.core_3ch_fraction, 0.55)
        self.assertGreater(sun.peak_excess, 5.0)

        tiny_scene, tiny_clip = _tiny_specular_scene()
        tiny_field = DefaultLightSourceEstimator(
            min_flare_strength=0.0
        ).estimate(cp.asarray(tiny_scene), cp.asarray(tiny_clip), meta)
        self.assertGreaterEqual(len(tiny_field.sources), 1)
        tiny = max(tiny_field.sources, key=lambda source: source.flare_strength)
        self.assertLess(
            tiny.flare_strength,
            0.05,
            "a tiny mild 1-channel specular must not masquerade as a sun",
        )
        self.assertLess(tiny.core_3ch_fraction, 0.10)
        self.assertGreater(
            sun.flare_strength,
            10.0 * max(tiny.flare_strength, 1e-4),
            "sun/tiny flare-strength separation is not proportional",
        )
        self.assertLess(
            tiny.estimated_flux,
            0.05 * max(sun.estimated_flux, 1e-9),
            "tiny specular flare energy is not suppressed below 5% of the sun",
        )
        self.assertLess(
            tiny.peak_excess,
            1.0,
            "a tiny mild floor reflection must not carry a 10x peak excess",
        )

        # The default estimator filters the tiny specular out entirely.
        tiny_default = DefaultLightSourceEstimator().estimate(
            cp.asarray(tiny_scene), cp.asarray(tiny_clip), meta
        )
        self.assertEqual(tiny_default.sources, [])

        print(
            "\n[WP5] synthetic daylight: "
            f"sun flare={sun.flare_strength:.3f} peak={sun.peak_excess:.2f} "
            f"core3={sun.core_3ch_fraction:.2f} | "
            f"tiny flare={tiny.flare_strength:.4f} peak={tiny.peak_excess:.3f} "
            f"core3={tiny.core_3ch_fraction:.2f} | "
            f"flux ratio={tiny.estimated_flux / max(sun.estimated_flux, 1e-9):.5f}"
        )

    def test_night_streetlamp_registers_strongly(self) -> None:
        meta = _make_meta(512, 512)
        scene, clip = _night_lamp_scene()
        field = DefaultLightSourceEstimator().estimate(
            cp.asarray(scene), cp.asarray(clip), meta
        )
        self.assertGreaterEqual(len(field.sources), 1)
        lamp = max(field.sources, key=lambda source: source.flare_strength)
        self.assertGreater(
            lamp.flare_strength, 0.25, "a compact night streetlamp must register"
        )
        self.assertGreater(lamp.core_3ch_fraction, 0.50)
        print(
            "\n[WP5] synthetic night: "
            f"lamp flare={lamp.flare_strength:.3f} "
            f"core3={lamp.core_3ch_fraction:.2f} peak={lamp.peak_excess:.2f}"
        )

    def test_manual_estimator_derives_flare_strength(self) -> None:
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
        self.assertEqual(explicit.flare_strength, 0.0)
        self.assertEqual(explicit.core_3ch_fraction, 0.0)
        field = ManualLightSourceEstimator(
            [explicit], ds_scale=8, image_shape=(512, 512)
        ).estimate(None, None, None)
        self.assertAlmostEqual(field.sources[0].flare_strength, 0.2, places=5)
        self.assertGreater(field.sources[0].core_3ch_fraction, 0.0)

    def test_real_samples_show_clear_strength_separation(self) -> None:
        required = (CAST_DAY1, CAST_NIGHT2, CAST_ROOM1, NOCAST_DAY1, NOCAST_DAY2)
        if not all(path.exists() for path in required):
            self.skipTest("61 MP samples are not available")

        metrics: dict[str, dict[str, float]] = {}
        fields = {}
        for path in required:
            field, _meta = _estimate_sample(path)
            fields[path.name] = field
            metrics[path.name] = _source_metrics(field)
            del field
            free_gpu_memory()

        for name, values in metrics.items():
            print(
                f"[WP5] {name}: count={int(values['count'])} "
                f"total_flare={values['total']:.3f} "
                f"max_flare={values['max']:.3f} "
                f"mean_flare={values['mean']:.3f}"
            )

        nocast_day2 = metrics[NOCAST_DAY2.name]
        self.assertEqual(int(nocast_day2["count"]), 0)
        self.assertEqual(float(nocast_day2["total"]), 0.0)

        nocast_day1 = metrics[NOCAST_DAY1.name]
        self.assertLess(
            nocast_day1["total"], 0.5, "NoCast_Day1 must not produce a sun flare"
        )
        self.assertLess(
            nocast_day1["max"], 0.20, "NoCast_Day1 has a strong false sun"
        )

        cast_day1 = metrics[CAST_DAY1.name]
        self.assertGreater(
            cast_day1["max"], 0.60, "Cast_Day1 must keep its dominant solar source"
        )
        # Tiny floor reflections must remain suppressed relative to the sun.
        cast_day1_field = fields[CAST_DAY1.name]
        for source in cast_day1_field.sources:
            if float(source.area_px) < 5000.0:
                self.assertLess(
                    float(source.flare_strength),
                    0.12,
                    "a tiny floor reflection in Cast_Day1 is too strong",
                )

        cast_night2 = metrics[CAST_NIGHT2.name]
        self.assertGreater(
            cast_night2["max"], 0.50, "Cast_Night2 must keep its real lamps"
        )
        self.assertGreaterEqual(
            sum(
                1
                for source in fields[CAST_NIGHT2.name].sources
                if float(source.flare_strength) > 0.10
            ),
            2,
            "Cast_Night2 lost its multiple real lamps",
        )

        cast_room1 = metrics[CAST_ROOM1.name]
        self.assertGreater(
            cast_room1["max"], 0.50, "Cast_Room1 must keep its dominant fixture"
        )
        self.assertLess(
            cast_room1["total"], 5.0, "Cast_Room1 flare strength is not calibrated"
        )

        del fields
        free_gpu_memory()


# ---------------------------------------------------------------------------
# Caustic physics: radial evolution, dispersion, striations, symmetry
# ---------------------------------------------------------------------------


class TestCausticPhysics(unittest.TestCase):
    def setUp(self) -> None:
        free_gpu_memory()

    def tearDown(self) -> None:
        free_gpu_memory()

    def test_preset_has_zero_starburst(self) -> None:
        profile = get_preset("vintage_caustic_rainbow")
        self.assertIn("vintage_caustic_rainbow", list_presets())
        self.assertEqual(float(profile.glare_halo.starburst_strength), 0.0)
        self.assertEqual(float(profile.glare_halo.micro_scatter_strength), 0.0)
        self.assertTrue(bool(profile.ghosts_flares.caustic_flares.enabled))
        caustic = profile.ghosts_flares.caustic_flares
        self.assertEqual(int(caustic.n_wavelengths), 17)
        self.assertLessEqual(float(caustic.primary_center_scale), 0.18)
        self.assertLessEqual(float(caustic.outer_hoop_angular_span_deg), 130.0)
        self.assertLess(float(caustic.outer_hoop_intensity), 0.08)
        self.assertGreaterEqual(int(caustic.curtain_ribbon_count), 4)
        self.assertLessEqual(int(caustic.curtain_ribbon_count), 7)
        self.assertGreaterEqual(int(caustic.shell_rib_count), 12)
        self.assertLessEqual(int(caustic.shell_rib_count), 18)
        self.assertAlmostEqual(float(profile.glare_halo.veiling_glare_vgi), 0.025)
        self.assertAlmostEqual(float(profile.glare_halo.sa_halo_strength), 0.06)

    def test_spectral_response_is_normalised(self) -> None:
        wavelengths, weights = spectral_response(9, 425.0, 665.0)
        self.assertEqual(wavelengths.shape, (9,))
        self.assertEqual(weights.shape, (9, 3))
        self.assertAlmostEqual(float(wavelengths[0]), 425.0, places=4)
        self.assertAlmostEqual(float(wavelengths[-1]), 665.0, places=4)
        np.testing.assert_allclose(weights.sum(axis=0), np.ones(3), atol=1e-5)
        self.assertTrue(np.all(weights >= 0.0))

    def test_radial_evolution_chromaticity_striations_and_contact_sheet(self) -> None:
        CAUSTIC_OUTPUTS.mkdir(parents=True, exist_ok=True)
        shape = 512
        rhos = (0.06, 0.16, 0.26, 0.40, 0.58)
        phi = math.radians(25.0)
        cfg = get_preset("vintage_caustic_rainbow").ghosts_flares.caustic_flares

        panels: list[np.ndarray] = []
        energies: list[float] = []
        layers: dict[float, cp.ndarray] = {}
        for rho in rhos:
            field = _field_for_source(shape, shape, rho, phi)
            layer = render_caustic_flares(
                field, shape, shape, cfg, sources=field.sources
            )
            _sync()
            energy = float(layer.sum())
            energies.append(energy)
            layers[rho] = layer
            rgb = cp.asnumpy(layer)
            peak = max(float(rgb.max()), 1e-9)
            rgb = np.clip(rgb / peak, 0.0, 1.0) ** (1.0 / 2.2)
            panels.append((rgb * 255.0).astype(np.uint8))
            del field

        self.assertGreater(
            max(energies[2], energies[3]),
            5.0 * max(energies[0], 1e-9),
            "caustic energy did not grow strongly from rho=0.06 to rho=0.26-0.40",
        )
        self.assertLess(
            energies[0],
            0.10 * max(energies[2], 1e-9),
            "the on-axis rho=0.06 layer is not a compact orb",
        )

        # Prismatic dispersion: the R/G/B caustic sheets must occupy
        # measurably different radii, not a monochrome ring.
        yy, xx = cp.mgrid[0:shape, 0:shape].astype(cp.float32)
        r_px = cp.hypot(xx - (shape - 1) / 2.0, yy - (shape - 1) / 2.0)
        layer = layers[0.40]
        radial_centroids: list[float] = []
        peak_positions: list[tuple[int, int]] = []
        for channel in range(3):
            plane = layer[..., channel]
            total = float(plane.sum()) + 1e-12
            radial_centroids.append(float((plane * r_px).sum() / total))
            index = int(cp.argmax(plane))
            peak_positions.append((index // shape, index % shape))
        spread = max(
            abs(radial_centroids[i] - radial_centroids[j])
            for i in range(3)
            for j in range(i + 1, 3)
        )
        peak_spread = max(
            math.hypot(
                peak_positions[i][0] - peak_positions[j][0],
                peak_positions[i][1] - peak_positions[j][1],
            )
            for i in range(3)
            for j in range(i + 1, 3)
        )
        self.assertGreater(
            spread, 8.0, "caustic rainbow is monochrome (no radial dispersion)"
        )
        self.assertGreater(
            peak_spread, 2.0, "R/G/B caustic peaks are not spatially distinct"
        )
        self.assertTrue(all(float(layer[..., c].sum()) > 0.0 for c in range(3)))

        # Feathered striations: strong angular variance in the caustic interior.
        ring = (r_px > 40.0) & (r_px < 100.0)
        angles = cp.arctan2(yy - (shape - 1) / 2.0, xx - (shape - 1) / 2.0)
        values = cp.asnumpy(layer[..., 0][ring])
        angle_values = cp.asnumpy(angles[ring])
        hist, _ = np.histogram(
            angle_values, bins=48, range=(-math.pi, math.pi), weights=values
        )
        hist = hist / max(float(hist.mean()), 1e-12)
        angular_cv = float(hist.std() / max(float(hist.mean()), 1e-12))
        self.assertGreater(
            angular_cv, 0.10, "caustic crescent interior has no striations"
        )

        # Five-panel visual contact sheet.
        header = 36
        gap = 8
        canvas = Image.new(
            "RGB",
            (shape * len(panels) + gap * (len(panels) - 1), shape + header),
            (18, 18, 21),
        )
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 17)
        except OSError:
            font = ImageFont.load_default()
        for index, (rho, panel) in enumerate(zip(rhos, panels)):
            x = index * (shape + gap)
            canvas.paste(Image.fromarray(panel, mode="RGB"), (x, header))
            draw.text(
                (x + 8, 9),
                f"rho={rho:.2f}  E={energies[index]:.0f}",
                fill=(238, 240, 244),
                font=font,
            )
        strip_path = CAUSTIC_OUTPUTS / "radial_evolution_strip.png"
        canvas.save(strip_path, format="PNG")
        self.assertTrue(strip_path.is_file())
        self.assertGreater(strip_path.stat().st_size, 1000)

        print(
            "\n[WP5] caustic radial evolution: "
            + ", ".join(
                f"rho={rho:.2f}:E={energy:.0f}"
                for rho, energy in zip(rhos, energies)
            )
            + f" | R/G/B radial centroids={radial_centroids} "
            f"spread={spread:.1f}px peak_spread={peak_spread:.1f}px "
            f"angular_cv={angular_cv:.2f}"
            + f" | strip={strip_path}"
        )
        del layers
        free_gpu_memory()

    def test_diagnostics_exposes_caustic_layer(self) -> None:
        profile = get_preset("vintage_caustic_rainbow")
        shape = 512
        phi = math.radians(25.0)
        image = cp.zeros((shape, shape, 3), dtype=cp.float32)
        cx, cy = optical_center_px(shape, shape)
        r0 = half_diagonal(shape, shape)
        sx = cx + 0.40 * r0 * math.cos(phi)
        sy = cy + 0.40 * r0 * math.sin(phi)
        image[
            max(0, int(sy) - 2) : min(shape, int(sy) + 3),
            max(0, int(sx) - 2) : min(shape, int(sx) + 3),
        ] = 2.0
        field = _field_for_source(shape, shape, 0.40, phi)
        _, diagnostics = apply_ghosts_flares(
            image,
            profile.ghosts_flares,
            field,
            return_diagnostics=True,
        )
        _sync()
        self.assertIsNotNone(diagnostics.caustic_layer_ds)
        self.assertGreater(float(diagnostics.caustic_layer_ds.sum()), 0.0)
        self.assertGreaterEqual(
            float(diagnostics.flare_only_ds.sum()),
            float(diagnostics.caustic_layer_ds.sum()),
        )
        self.assertTrue(
            bool(cp.isfinite(diagnostics.caustic_layer_ds).all())
        )
        self.assertGreaterEqual(float(diagnostics.caustic_layer_ds.min()), 0.0)
        del image, field, diagnostics
        free_gpu_memory()

    def test_strict_90_degree_rotational_symmetry(self) -> None:
        shape = 512
        phi = math.radians(25.0)
        rho = 0.40
        field = _field_for_source(shape, shape, rho, phi)
        field_rotated = _field_for_source(shape, shape, rho, phi - math.pi / 2.0)
        cfg = get_preset("vintage_caustic_rainbow").ghosts_flares.caustic_flares

        layer = render_caustic_flares(field, shape, shape, cfg, sources=field.sources)
        layer_rotated = render_caustic_flares(
            field_rotated, shape, shape, cfg, sources=field_rotated.sources
        )
        _sync()
        caustic_error = _symmetry_error(layer, layer_rotated)
        self.assertLess(
            caustic_error,
            1e-4,
            "render_caustic_flares is not 90-degree rotationally equivariant",
        )

        profile = get_preset("vintage_caustic_rainbow")
        image = cp.zeros((shape, shape, 3), dtype=cp.float32)
        yy, xx = np.mgrid[0:shape, 0:shape].astype(np.float32)
        cx, cy = optical_center_px(shape, shape)
        r0 = half_diagonal(shape, shape)
        sx = cx + rho * r0 * math.cos(phi)
        sy = cy + rho * r0 * math.sin(phi)
        image[
            max(0, int(sy) - 2) : min(shape, int(sy) + 3),
            max(0, int(sx) - 2) : min(shape, int(sx) + 3),
        ] = 2.0

        pipeline = OpticalPipeline(profile)
        out = pipeline.process(image, field)
        rotated = pipeline.process(cp.rot90(image), field_rotated)
        _sync()
        pipeline_error = _symmetry_error(out, rotated)
        self.assertLess(
            pipeline_error,
            1e-2,
            "the vintage_caustic_rainbow pipeline is not 90-degree equivariant",
        )

        print(
            f"\n[WP5] caustic symmetry: renderer={caustic_error:.2e} "
            f"pipeline={pipeline_error:.2e}"
        )
        del image, out, rotated, layer, layer_rotated
        free_gpu_memory()

    def test_additive_radial_chromatic_streaks_and_cuda_python_parity(self) -> None:
        from dataclasses import replace
        from vintage_lens.optics.caustic_flares import _render_caustic_python

        shape = 256
        field = _field_for_source(shape, shape, 0.38, math.radians(25.0))
        cfg_with = get_preset("vintage_caustic_rainbow").ghosts_flares.caustic_flares
        cfg_without = replace(cfg_with, radial_streaks_intensity=0.0)

        with_cuda = render_caustic_flares(
            field, shape, shape, cfg_with, sources=field.sources
        )
        with_py = _render_caustic_python(
            field, shape, shape, cfg_with, sources=field.sources
        )
        without = render_caustic_flares(
            field, shape, shape, cfg_without, sources=field.sources
        )
        _sync()

        rel_l2 = float(
            cp.linalg.norm(with_cuda - with_py)
            / max(float(cp.linalg.norm(with_py)), 1e-12)
        )
        self.assertLess(rel_l2, 1e-4, "CUDA and Python caustic paths diverged")

        delta = with_cuda - without
        self.assertGreaterEqual(float(delta.min()), -1e-6)
        self.assertGreater(
            float(delta.sum()),
            0.05 * float(without.sum()),
            "radial chromatic streaks did not add meaningful additive energy",
        )
        # Verify the additive radial streaks are genuinely chromatic (not grey).
        delta_np = cp.asnumpy(delta)
        mask = delta_np.mean(axis=-1) > 0.15 * float(delta_np.mean(axis=-1).max())
        chroma = np.std(delta_np[mask], axis=-1) / np.maximum(
            np.mean(delta_np[mask], axis=-1), 1e-6
        )
        self.assertGreater(
            float(np.median(chroma)),
            0.12,
            "additive radial streaks are too achromatic/grey",
        )
        del with_cuda, with_py, without, delta
        free_gpu_memory()


# ---------------------------------------------------------------------------
# Real 61 MP caustic runs
# ---------------------------------------------------------------------------


class TestReal61MPCausticRuns(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        CAUSTIC_OUTPUTS.mkdir(parents=True, exist_ok=True)

    def setUp(self) -> None:
        free_gpu_memory()

    def tearDown(self) -> None:
        free_gpu_memory()

    def _assert_linear_dng(self, path: Path, expected_height: int, expected_width: int):
        self.assertTrue(path.is_file(), f"missing Linear DNG {path}")
        self.assertGreater(path.stat().st_size, 0)
        array, photometric = _read_linear_dng(path)
        self.assertEqual(array.ndim, 3)
        self.assertEqual(int(array.shape[0]), int(expected_height))
        self.assertEqual(int(array.shape[1]), int(expected_width))
        self.assertEqual(int(array.shape[2]), 3)
        self.assertEqual(array.dtype, np.uint16)
        self.assertEqual(photometric, 34892)
        self.assertGreater(int(array.max()), 0)
        self.assertTrue(np.isfinite(array.astype(np.float32)).all())
        self.assertGreaterEqual(int(array.min()), 0)
        del array

    def _run_case(self, sample_name: str, output_name: str) -> dict:
        sample = SAMPLES / sample_name
        if not sample.exists():
            self.skipTest(f"sample not available: {sample}")
        output = CAUSTIC_OUTPUTS / output_name
        summary = process_dng(
            sample,
            output,
            "vintage_caustic_rainbow",
            diagnostics_dir=CAUSTIC_OUTPUTS,
            max_vram_gb=12.0,
        )
        self.assertEqual(Path(summary["output_path"]), output)
        self.assertEqual(summary["preset"], "vintage_caustic_rainbow")
        self.assertLess(float(summary["peak_pool_gb"]), 6.0)
        self.assertLess(float(summary["peak_device_delta_gb"]), 8.0)
        self.assertGreaterEqual(float(summary["peak_device_gb"]), 0.0)
        self._assert_linear_dng(
            output,
            expected_height=int(summary["input_shape"][0]),
            expected_width=int(summary["input_shape"][1]),
        )

        paths = dict(summary["diagnostics_paths"])
        self.assertEqual(set(paths), {"before_after", "sources", "layers", "report"})
        for key, path in paths.items():
            self.assertTrue(Path(path).is_file(), f"missing {key}: {path}")
            self.assertGreater(Path(path).stat().st_size, 100)
        report = json.loads(Path(paths["report"]).read_text(encoding="utf-8"))
        self.assertEqual(report["preset"], "vintage_caustic_rainbow")
        self.assertEqual(report["light_sources"]["count"], summary["num_sources"])
        self.assertLess(float(report["peak_cupy_pool_gib"]), 6.0)
        self.assertLess(float(report["peak_cuda_device_delta_gib"]), 8.0)
        for source in report["light_sources"]["summary"]:
            self.assertIn("flare_strength", source)
            self.assertIn("core_3ch_fraction", source)

        print(
            f"\n[WP5] {sample_name} -> {output.name}: "
            f"wall_stage={float(summary['stage_times_ms'].get('total', 0.0)):.1f}ms "
            f"pool={float(summary['peak_pool_gb']):.3f}GiB "
            f"delta={float(summary['peak_device_delta_gb']):.3f}GiB "
            f"sources={int(summary['num_sources'])} "
            f"caustic_stage={float(summary['stage_times_ms'].get('ghosts_flares', 0.0)):.1f}ms"
        )
        for key, path in paths.items():
            print(f"  {key}: {path}")
        return summary

    def test_cast_day1_caustic(self) -> None:
        self._run_case(
            "Cast_Day1_DSC02384.dng",
            "Cast_Day1_vintage_caustic_rainbow.dng",
        )

    def test_cast_night2_caustic(self) -> None:
        self._run_case(
            "Cast_Night2_DSC04425.dng",
            "Cast_Night2_vintage_caustic_rainbow.dng",
        )

    def test_cast_room1_caustic(self) -> None:
        self._run_case(
            "Cast_Room1_DSC04607.dng",
            "Cast_Room1_vintage_caustic_rainbow.dng",
        )

    def test_nocast_day1_caustic(self) -> None:
        self._run_case(
            "NoCast_Day1_DSC03487.dng",
            "NoCast_Day1_vintage_caustic_rainbow.dng",
        )


if __name__ == "__main__":
    unittest.main()
