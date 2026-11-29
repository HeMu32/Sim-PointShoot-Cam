"""Physics, symmetry, energy and 61 MP memory tests for the optics package.

The tests are deliberately written with the standard library ``unittest`` because
``pytest`` is not installed in the project environment.  Every test synchronises the
default CUDA stream before reading scalar metrics and frees cached GPU blocks in
``setUp`` / ``tearDown``.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import cupy as cp
import numpy as np
from scipy import ndimage as ndi

from vintage_lens.config import (
    AberrationConfig,
    ArcFlareSpec,
    GhostPathSpec,
    GhostsFlaresConfig,
    GlareHaloConfig,
    LensProfile,
    VignettingConfig,
)
from vintage_lens.demosaic import demosaic_bayer
from vintage_lens.dng_io import read_bayer_dng
from vintage_lens.highlight_recovery import recover_highlights_wb
from vintage_lens.light_source import (
    DefaultLightSourceEstimator,
    ManualLightSourceEstimator,
)
from vintage_lens.optics import (
    OpticalPipeline,
    apply_aberrations,
    apply_ghosts_flares,
    apply_glare_halo,
    apply_vignetting,
    build_ghost_kernel,
    build_psf_lut,
    build_psf_lut_full,
    get_preset,
    half_diagonal,
    list_presets,
    optical_center_px,
    vignetting_map,
)
from vintage_lens.utils.fft_utils import (
    downsample_area_rgb,
    fft_convolve_2d,
    tiled_fft_convolve_rgb,
    upsample_bilinear_rgb,
)
from vintage_lens.utils.vram import VramTracker, free_gpu_memory

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "Samples"
CAST_DAY1 = SAMPLES / "Cast_Day1_DSC02384.dng"
CAST_NIGHT2 = SAMPLES / "Cast_Night2_DSC04425.dng"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sync() -> None:
    cp.cuda.Stream.null.synchronize()


def _symmetry_error(a: cp.ndarray, b: cp.ndarray) -> float:
    numerator = float(cp.linalg.norm(cp.rot90(a) - b))
    denominator = float(cp.linalg.norm(b))
    return numerator / max(denominator, 1e-12)


def _assert_rgb(test: unittest.TestCase, array: cp.ndarray) -> None:
    test.assertEqual(tuple(int(v) for v in array.shape[2:]), (3,))
    test.assertTrue(bool(cp.isfinite(array).all()))
    test.assertGreaterEqual(float(cp.min(array)), 0.0)


def _spot_scene(
    height: int = 512,
    width: int = 512,
    *,
    rho: float = 0.55,
    phi_deg: float = 25.0,
    radius: int = 3,
    amplitude: float = 2.0,
    background: float = 0.0,
) -> tuple[cp.ndarray, tuple[float, float], float]:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = optical_center_px(height, width)
    r0 = half_diagonal(height, width)
    phi = math.radians(float(phi_deg))
    sx = cx + float(rho) * r0 * math.cos(phi)
    sy = cy + float(rho) * r0 * math.sin(phi)
    scene = np.full((height, width, 3), float(background), dtype=np.float32)
    yy0 = max(0, int(round(sy)) - radius)
    yy1 = min(height, int(round(sy)) + radius + 1)
    xx0 = max(0, int(round(sx)) - radius)
    xx1 = min(width, int(round(sx)) + radius + 1)
    scene[yy0:yy1, xx0:xx1] = float(amplitude)
    return cp.asarray(scene), (sx, sy), r0


def _field_for_spot(
    height: int,
    width: int,
    rho: float,
    phi: float,
    *,
    flux: float = 20.0,
    color: tuple[float, float, float] = (1.1, 1.0, 0.9),
):
    return ManualLightSourceEstimator(
        [(rho * math.cos(phi), rho * math.sin(phi), 10.0, flux, color)],
        ds_scale=8,
        image_shape=(height, width),
    ).estimate(None, None, None)


def _symmetry_profile() -> LensProfile:
    """A four-fold symmetric test profile with genuine non-uniform optics."""

    ghost = GhostPathSpec(
        axial_scale=-1.62,
        radius_frac=0.035,
        intensity=0.020,
        tint_rgb=(0.60, 1.00, 0.70),
        chromatic_scale_rgb=(1.04, 1.0, 0.96),
        shape="frft_ring",
        aperture_blades=8,
        ring_width=0.25,
        frft_rings=3.0,
    )
    arc = ArcFlareSpec(
        radius_frac=0.65,
        angular_span_deg=75.0,
        thickness_frac=0.045,
        intensity=0.030,
        tint_rgb=(1.10, 0.95, 0.85),
        rainbow_dispersion=0.06,
        min_source_rho=0.20,
        opposite_side=True,
    )
    return LensProfile(
        name="symmetry_profile",
        description="8-blade four-fold symmetric physics test profile",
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
        ),
        glare_halo=GlareHaloConfig(
            enabled=True,
            veiling_glare_vgi=0.04,
            sa_halo_strength=0.12,
            starburst_strength=0.015,
            starburst_blades=8,
            starburst_rotation_deg=15.0,
            micro_scatter_strength=0.012,
        ),
        ghosts_flares=GhostsFlaresConfig(
            enabled=True,
            ghost_paths=[ghost],
            arc_flares=[arc],
            cover_glass_halo_strength=0.018,
            directional_wash_strength=0.020,
        ),
        vignetting=VignettingConfig(enabled=True),
    )


# ---------------------------------------------------------------------------
# Coordinates and FFT primitives
# ---------------------------------------------------------------------------


class TestCoordinatesAndFFT(unittest.TestCase):
    def setUp(self) -> None:
        free_gpu_memory()

    def tearDown(self) -> None:
        free_gpu_memory()

    def test_optical_center_and_half_diagonal(self) -> None:
        self.assertEqual(optical_center_px(512, 512), (255.5, 255.5))
        self.assertEqual(optical_center_px(6376, 9570), (4784.5, 3187.5))
        self.assertAlmostEqual(half_diagonal(512, 512), 0.5 * math.hypot(511, 511))

    def test_fft_delta_identity_odd_and_even(self) -> None:
        rng = cp.random.default_rng(11)
        plane = rng.random((64, 80), dtype=cp.float32)
        for size in (3, 4, 5, 16):
            kernel = cp.zeros((size, size), dtype=cp.float32)
            kernel[size // 2, size // 2] = 1.0
            out = fft_convolve_2d(plane, kernel)
            self.assertTrue(bool(cp.array_equal(out, plane)))

    def test_fft_centering_is_rotationally_symmetric(self) -> None:
        height = width = 256
        plane = cp.zeros((height, width), dtype=cp.float32)
        plane[110:116, 110:116] = 1.0
        yy, xx = cp.mgrid[0:17, 0:17].astype(cp.float32)
        radius = cp.hypot(xx - 8, yy - 8)
        kernel = cp.exp(-0.5 * (radius / 2.5) ** 2)
        kernel /= kernel.sum()
        a = fft_convolve_2d(plane, kernel)
        b = fft_convolve_2d(cp.rot90(plane), kernel)
        _sync()
        self.assertLess(_symmetry_error(a, b), 2e-5)

    def test_tiled_rgb_matches_single_plane(self) -> None:
        height = width = 512
        plane = cp.zeros((height, width), dtype=cp.float32)
        plane[200:207, 300:307] = 1.0
        kernel = cp.zeros((21, 21), dtype=cp.float32)
        kernel[10, 10] = 0.6
        kernel[9:12, 9:12] += 0.025
        kernel /= kernel.sum()
        rgb = cp.repeat(plane[..., None], 3, axis=-1)
        tiled = tiled_fft_convolve_rgb(rgb, [kernel, kernel, kernel], tile_size=128)
        direct = fft_convolve_2d(plane, kernel)
        _sync()
        np.testing.assert_allclose(
            cp.asnumpy(tiled[..., 1]), cp.asnumpy(direct), rtol=2e-5, atol=2e-6
        )

    def test_down_up_alignment(self) -> None:
        image = cp.full((512, 512, 3), 0.7, dtype=cp.float32)
        ds = downsample_area_rgb(image, 4)
        self.assertEqual(tuple(int(v) for v in ds.shape), (128, 128, 3))
        up = upsample_bilinear_rgb(ds, (512, 512))
        _sync()
        self.assertLess(float(cp.max(cp.abs(up - image))), 1e-5)
        self.assertAlmostEqual(float(up[256, 256, 0]), 0.7, places=5)


# ---------------------------------------------------------------------------
# Aberrations
# ---------------------------------------------------------------------------


class TestAberrations(unittest.TestCase):
    def setUp(self) -> None:
        free_gpu_memory()

    def tearDown(self) -> None:
        free_gpu_memory()

    def test_lut_nonnegative_normalised_and_sharp_at_axis(self) -> None:
        cfg = AberrationConfig()
        lut = build_psf_lut_full(cfg, 361.5)
        sums = cp.asnumpy(lut.kernels.sum(axis=(1, 2)))
        self.assertEqual(tuple(int(v) for v in lut.kernels.shape[1:]), (17, 17))
        self.assertTrue(np.allclose(sums, 1.0, atol=2e-6))
        self.assertGreaterEqual(float(cp.min(lut.kernels)), 0.0)
        center = lut.radius
        self.assertAlmostEqual(float(lut.kernels[0, center, center]), 1.0, places=6)

    def test_coma_tail_direction(self) -> None:
        radius = 200.0
        for coma, expected_sign in ((0.0025, 1.0), (-0.0025, -1.0)):
            cfg = AberrationConfig(
                field_curvature_strength=0.0,
                astigmatism_radial=0.0,
                astigmatism_tangential=0.0,
                coma_strength=coma,
                oblique_sa_ring=0.0,
                laca_r_shift=0.0,
                laca_b_shift=0.0,
                laca_r_shift3=0.0,
                laca_b_shift3=0.0,
            )
            lut = build_psf_lut_full(cfg, radius)
            kernel = lut.kernels[-1]
            center = lut.radius
            yy, xx = cp.mgrid[0 : kernel.shape[0], 0 : kernel.shape[1]]
            weights = kernel / cp.sum(kernel)
            mean_x = float(cp.sum((xx - center) * weights))
            self.assertGreater(mean_x * expected_sign, 0.05)
            self.assertAlmostEqual(float(cp.sum(kernel)), 1.0, places=5)

    def test_mean_brightness_on_uniform_field(self) -> None:
        image = cp.full((256, 320, 3), 0.7, dtype=cp.float32)
        out = apply_aberrations(image, AberrationConfig())
        _sync()
        _assert_rgb(self, out)
        self.assertLess(abs(float(cp.mean(out)) - 0.7) / 0.7, 0.02)

    def test_strict_90_degree_symmetry(self) -> None:
        image, _, _ = _spot_scene()
        out = apply_aberrations(image, AberrationConfig())
        rotated = apply_aberrations(cp.rot90(image), AberrationConfig())
        _sync()
        self.assertLess(_symmetry_error(out, rotated), 2e-2)

    def test_psf_core_retains_sharpness_and_decays_rapidly(self) -> None:
        cfg = get_preset("vintage_caustic_rainbow").aberrations
        lut = build_psf_lut_full(cfg, half_diagonal_px=5749.0)
        # Inspect a mid-field slice (rho ~ 0.45) on a 61 MP frame.
        rhos = cp.asnumpy(lut.rho_values)
        mid_idx = int(np.argmin(np.abs(rhos - 0.45)))
        kernel = cp.asnumpy(lut.kernels[mid_idx])
        c = lut.radius
        core_3x3 = float(kernel[c - 1 : c + 2, c - 1 : c + 2].sum())
        center_val = float(kernel[c, c])
        self.assertGreater(core_3x3, 0.55, "mid-field PSF core lost sharpness")
        self.assertEqual(center_val, float(kernel.max()))
        self.assertGreater(center_val, 3.0 * float(kernel[c, c + 2]))


# ---------------------------------------------------------------------------
# Glare / halo
# ---------------------------------------------------------------------------


class TestGlareHalo(unittest.TestCase):
    def setUp(self) -> None:
        free_gpu_memory()

    def tearDown(self) -> None:
        free_gpu_memory()

    def test_iso9358_black_patch_vgi(self) -> None:
        height = width = 512
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        field = np.ones((height, width, 3), dtype=np.float32)
        # A 32 px black patch is a realistic finite ISO 9358 target: the patch is
        # not so large that it removes the entire near-field GSF core.
        patch = ((xx - 255.5) ** 2 + (yy - 255.5) ** 2) <= 32.0**2
        field[patch] = 0.0
        cfg = GlareHaloConfig(
            veiling_glare_vgi=0.06,
            sa_halo_strength=0.0,
            starburst_strength=0.0,
            micro_scatter_strength=0.0,
            excess_radiance_boost=0.0,
        )
        out = apply_glare_halo(cp.asarray(field), cfg)
        _sync()
        measured = float(cp.mean(out[256, 256]))
        self.assertGreaterEqual(measured, 0.035)
        self.assertLessEqual(measured, 0.065)
        self.assertLess(
            abs(float(cp.mean(out)) - float(cp.mean(cp.asarray(field)))), 2e-4
        )

    def test_sa_halo_preserves_uniform_field_energy(self) -> None:
        image = cp.full((256, 256, 3), 0.7, dtype=cp.float32)
        cfg = GlareHaloConfig(
            veiling_glare_vgi=0.0,
            sa_halo_strength=0.35,
            starburst_strength=0.0,
            micro_scatter_strength=0.0,
        )
        out = apply_glare_halo(image, cfg)
        _sync()
        self.assertAlmostEqual(float(cp.mean(out)), 0.7, places=4)

    def test_excess_radiance_starburst_is_spatially_localized(self) -> None:
        height = width = 512
        image = cp.zeros((height, width, 3), dtype=cp.float32)
        source = _field_for_spot(height, width, 0.55, math.radians(25.0))
        cfg = GlareHaloConfig(
            veiling_glare_vgi=0.0,
            sa_halo_strength=0.0,
            starburst_strength=0.02,
            micro_scatter_strength=0.0,
            excess_radiance_boost=1.0,
        )
        out = apply_glare_halo(image, cfg, source)
        _sync()
        values = cp.asnumpy(out[..., 1])
        self.assertGreater(float(values.max()), 0.0)
        self.assertGreater(float(values.std()), 0.0)
        self.assertGreater(float(values.max()), 5.0 * float(values.mean()))

    def test_gsf_point_source_decays_and_is_nonnegative(self) -> None:
        height = width = 512
        point = np.zeros((height, width, 3), dtype=np.float32)
        point[256, 256] = 1.0
        cfg = GlareHaloConfig(
            veiling_glare_vgi=0.06,
            sa_halo_strength=0.0,
            starburst_strength=0.0,
            micro_scatter_strength=0.0,
        )
        out = apply_glare_halo(cp.asarray(point), cfg)
        _sync()
        values = np.asarray(
            [float(out[256 + radius, 256, 1]) for radius in (1, 5, 10, 30, 80, 160, 250)]
        )
        self.assertTrue(np.all(np.isfinite(values)))
        self.assertTrue(np.all(values >= 0.0))
        self.assertTrue(np.all(np.diff(values) <= 1e-12))
        self.assertGreater(float(values[0]), float(values[-1]))

    def test_strict_90_degree_symmetry(self) -> None:
        image, _, _ = _spot_scene()
        cfg = GlareHaloConfig(
            veiling_glare_vgi=0.04,
            sa_halo_strength=0.12,
            starburst_strength=0.015,
            starburst_blades=8,
            starburst_rotation_deg=15.0,
            micro_scatter_strength=0.012,
        )
        out = apply_glare_halo(image, cfg)
        rotated = apply_glare_halo(cp.rot90(image), cfg)
        _sync()
        self.assertLess(_symmetry_error(out, rotated), 2e-2)


# ---------------------------------------------------------------------------
# Ghosts and flares
# ---------------------------------------------------------------------------


class TestGhostsFlares(unittest.TestCase):
    def setUp(self) -> None:
        free_gpu_memory()

    def tearDown(self) -> None:
        free_gpu_memory()

    def test_ghost_kernel_is_nonuniform(self) -> None:
        spec = GhostPathSpec(
            axial_scale=-1.3,
            radius_frac=0.04,
            intensity=0.02,
            tint_rgb=(0.7, 1.0, 0.8),
            shape="frft_ring",
            aperture_blades=8,
            frft_rings=3.0,
        )
        kernel = build_ghost_kernel(spec, 18.0)
        values = cp.asnumpy(kernel)
        self.assertTrue(np.all(np.isfinite(values)))
        self.assertGreaterEqual(float(values.min()), 0.0)
        self.assertAlmostEqual(float(values.sum()), 1.0, places=5)
        self.assertGreater(float(values.max()) / max(float(values.mean()), 1e-12), 5.0)

    def test_multi_path_ghosts_coexist_on_both_sides_with_colour(self) -> None:
        height = width = 512
        cx, cy = optical_center_px(height, width)
        sx, sy = cx + 120.0, cy + 60.0
        scene = np.zeros((height, width, 3), dtype=np.float32)
        scene[int(sy) - 2 : int(sy) + 3, int(sx) - 2 : int(sx) + 3] = 3.0
        image = cp.asarray(scene)
        profile = get_preset("vintage_compact_1990s")
        field = ManualLightSourceEstimator(
            [((sx - cx) / half_diagonal(height, width), (sy - cy) / half_diagonal(height, width), 10.0, 20.0, (1.1, 1.0, 0.9))],
            ds_scale=8,
            image_shape=(height, width),
        ).estimate(image, None, None)
        _, diagnostics = apply_ghosts_flares(
            image,
            profile.ghosts_flares,
            field,
            return_diagnostics=True,
        )
        _sync()
        ghost = diagnostics.ghost_layer_ds
        self.assertIsNotNone(ghost)
        self.assertGreater(float(cp.max(ghost)), 0.0)
        values = cp.asnumpy(ghost)
        self.assertTrue(np.all(np.isfinite(values)))
        self.assertGreaterEqual(float(values.min()), 0.0)

        signs: set[int] = set()
        channel_means: list[np.ndarray] = []
        for spec in profile.ghosts_flares.ghost_paths:
            m = float(spec.axial_scale)
            gx = cx + m * (sx - cx)
            gy = cy + m * (sy - cy)
            if not (8.0 <= gx < width - 8.0 and 8.0 <= gy < height - 8.0):
                continue
            signs.add(1 if m > 0.0 else -1)
            patch = values[
                int(round(gy)) - 3 : int(round(gy)) + 4,
                int(round(gx)) - 3 : int(round(gx)) + 4,
            ]
            self.assertGreater(float(patch.max()), 1e-6)
            channel_means.append(np.maximum(patch.mean(axis=(0, 1)), 1e-12))
        self.assertEqual(signs, {-1, 1}, "ghosts must appear on both sides of the centre")
        normalized = [mean / mean.mean() for mean in channel_means]
        spread = max(
            float(np.max(np.abs(mean - 1.0))) for mean in normalized
        )
        self.assertGreater(spread, 0.05, "ghost tints are too neutral / monochrome")
        self.assertGreater(float(cp.max(ghost) - cp.min(ghost)), 0.0)

    def test_arc_side_and_rainbow_dispersion(self) -> None:
        height = width = 512
        image = cp.zeros((height, width, 3), dtype=cp.float32)
        phi = math.radians(25.0)
        rho = 0.55
        field = _field_for_spot(height, width, rho, phi)
        for opposite, expected_angle in ((True, 205.0), (False, 25.0)):
            spec = ArcFlareSpec(
                radius_frac=0.65,
                angular_span_deg=75.0,
                thickness_frac=0.045,
                intensity=0.03,
                tint_rgb=(1.0, 1.0, 1.0),
                rainbow_dispersion=0.10,
                min_source_rho=0.2,
                opposite_side=opposite,
            )
            cfg = GhostsFlaresConfig(
                ghost_paths=[],
                arc_flares=[spec],
                cover_glass_halo_strength=0.0,
                directional_wash_strength=0.0,
            )
            _, diagnostics = apply_ghosts_flares(
                image, cfg, field, return_diagnostics=True
            )
            _sync()
            arc = cp.asnumpy(diagnostics.arc_layer_ds[..., 1])
            yy, xx = np.nonzero(arc > arc.max() * 0.5)
            angle = math.degrees(
                math.atan2(
                    float(yy.mean()) - (height - 1) / 2.0,
                    float(xx.mean()) - (width - 1) / 2.0,
                )
            )
            delta = abs((angle - expected_angle + 180.0) % 360.0 - 180.0)
            self.assertLess(delta, 12.0)
            self.assertGreater(float(arc.sum()), 0.0)

            rr = np.hypot(
                np.arange(width)[None, :] - (width - 1) / 2.0,
                np.arange(height)[:, None] - (height - 1) / 2.0,
            )
            radii = []
            for channel in range(3):
                values = cp.asnumpy(diagnostics.arc_layer_ds[..., channel])
                total = max(float(values.sum()), 1e-12)
                radii.append(float((values * rr).sum() / total))
            self.assertGreater(radii[0], radii[1])
            self.assertGreater(radii[1], radii[2])

    def test_cover_glass_halo_preserves_channel_colour(self) -> None:
        height = width = 512
        scene = np.zeros((height, width, 3), dtype=np.float32)
        scene[240:260, 340:360, 2] = 3.0
        image = cp.asarray(scene)
        cfg = GhostsFlaresConfig(
            ghost_paths=[],
            arc_flares=[],
            cover_glass_halo_strength=0.03,
            directional_wash_strength=0.0,
        )
        _, diagnostics = apply_ghosts_flares(
            image, cfg, None, return_diagnostics=True
        )
        _sync()
        cover = diagnostics.cover_glass_ds
        sums = [float(cover[..., channel].sum()) for channel in range(3)]
        self.assertGreater(sums[2], 0.0)
        self.assertGreater(sums[2], 20.0 * max(sums[0], sums[1], 1e-12))
        out = apply_ghosts_flares(image, cfg, None)
        _sync()
        self.assertGreater(float(out[..., 2].sum()), float(out[..., 0].sum()))

    def test_optical_center_shifts_ghost_and_arc_tint_colours(self) -> None:
        height = width = 512
        center_frac = (0.35, 0.65)
        cx = center_frac[0] * (width - 1)
        cy = center_frac[1] * (height - 1)
        sx, sy = cx + 120.0, cy + 60.0
        scene = np.zeros((height, width, 3), dtype=np.float32)
        scene[int(sy) - 2 : int(sy) + 3, int(sx) - 2 : int(sx) + 3] = 3.0
        image = cp.asarray(scene)
        path = GhostPathSpec(
            axial_scale=-0.8,
            radius_frac=0.035,
            intensity=0.03,
            tint_rgb=(1.0, 1.0, 1.0),
            shape="soft_halo",
            aperture_blades=8,
        )
        cfg = GhostsFlaresConfig(
            ghost_paths=[path],
            arc_flares=[],
            cover_glass_halo_strength=0.0,
            directional_wash_strength=0.0,
        )
        _, diagnostics = apply_ghosts_flares(
            image,
            cfg,
            None,
            optical_center=center_frac,
            return_diagnostics=True,
        )
        _sync()
        gx = cx + float(path.axial_scale) * (sx - cx)
        gy = cy + float(path.axial_scale) * (sy - cy)
        patch = cp.asnumpy(
            diagnostics.ghost_layer_ds[
                int(round(gy)) - 6 : int(round(gy)) + 7,
                int(round(gx)) - 6 : int(round(gx)) + 7,
            ]
        )
        self.assertGreater(float(patch.max()), 1e-6)

        arc_spec = ArcFlareSpec(
            radius_frac=0.60,
            angular_span_deg=70.0,
            thickness_frac=0.04,
            intensity=0.04,
            tint_rgb=(1.4, 0.7, 0.5),
            rainbow_dispersion=0.0,
            min_source_rho=0.2,
            opposite_side=True,
        )
        arc_cfg = GhostsFlaresConfig(
            ghost_paths=[],
            arc_flares=[arc_spec],
            cover_glass_halo_strength=0.0,
            directional_wash_strength=0.0,
        )
        field = ManualLightSourceEstimator(
            [
                (
                    (sx - cx) / half_diagonal(height, width),
                    (sy - cy) / half_diagonal(height, width),
                    10.0,
                    20.0,
                    (1.0, 1.0, 1.0),
                )
            ],
            ds_scale=8,
            image_shape=(height, width),
        ).estimate(image, None, None)
        _, arc_diag = apply_ghosts_flares(
            image,
            arc_cfg,
            field,
            optical_center=center_frac,
            return_diagnostics=True,
        )
        _sync()
        arc = arc_diag.arc_layer_ds
        sums = [float(arc[..., channel].sum()) for channel in range(3)]
        self.assertGreater(sums[0], sums[1])
        self.assertGreater(sums[1], sums[2])

    def test_strict_90_degree_symmetry(self) -> None:
        height = width = 512
        image, _, _ = _spot_scene()
        profile = _symmetry_profile()
        phi = math.radians(25.0)
        rho = 0.55
        field = _field_for_spot(height, width, rho, phi)
        field_rotated = _field_for_spot(
            height, width, rho, phi - math.pi / 2.0
        )
        out = apply_ghosts_flares(image, profile.ghosts_flares, field)
        rotated = apply_ghosts_flares(
            cp.rot90(image), profile.ghosts_flares, field_rotated
        )
        _sync()
        self.assertLess(_symmetry_error(out, rotated), 2e-2)


# ---------------------------------------------------------------------------
# Vignetting
# ---------------------------------------------------------------------------


class TestVignetting(unittest.TestCase):
    def setUp(self) -> None:
        free_gpu_memory()

    def tearDown(self) -> None:
        free_gpu_memory()

    def test_vignetting_map_symmetry_and_monotonicity(self) -> None:
        height = width = 512
        cfg = VignettingConfig()
        attenuation = vignetting_map(height, width, cfg)
        self.assertEqual(tuple(int(v) for v in attenuation.shape), (height, width))
        self.assertLessEqual(float(cp.max(attenuation)), 1.0)
        self.assertGreaterEqual(float(cp.min(attenuation)), 0.05)
        center = float(attenuation[256, 256])
        corner = float(attenuation[0, 0])
        self.assertGreater(center, corner)
        rotated = cp.rot90(attenuation)
        _sync()
        self.assertLess(float(cp.max(cp.abs(rotated - attenuation))), 1e-6)

    def test_strict_90_degree_symmetry(self) -> None:
        image, _, _ = _spot_scene()
        out = apply_vignetting(image, VignettingConfig())
        rotated = apply_vignetting(cp.rot90(image), VignettingConfig())
        _sync()
        self.assertLess(_symmetry_error(out, rotated), 1e-6)


# ---------------------------------------------------------------------------
# Presets, identity and combined pipeline
# ---------------------------------------------------------------------------


class TestPresetsAndPipeline(unittest.TestCase):
    def setUp(self) -> None:
        free_gpu_memory()

    def tearDown(self) -> None:
        free_gpu_memory()

    def test_five_presets_and_yaml_roundtrip(self) -> None:
        names = list_presets()
        self.assertEqual(
            names,
            [
                "vintage_compact_1990s",
                "uncoated_1950s_triplet",
                "hazy_night_point_shoot",
                "vintage_caustic_rainbow",
                "identity_passthrough",
            ],
        )
        for name in names:
            profile = get_preset(name)
            restored = LensProfile.from_dict(profile.to_dict())
            self.assertEqual(profile, restored)
            with tempfile.TemporaryDirectory(prefix="wp3_yaml_") as temp:
                path = Path(temp) / f"{name}.yaml"
                profile.save_yaml(path)
                loaded = LensProfile.load_yaml(path)
            self.assertEqual(profile, loaded)

    def test_identity_is_exact(self) -> None:
        image, _, _ = _spot_scene()
        pipeline = OpticalPipeline(get_preset("identity_passthrough"))
        out = pipeline.process(image)
        _sync()
        self.assertEqual(float(cp.max(cp.abs(out - image))), 0.0)

    def test_all_presets_are_finite_nonnegative(self) -> None:
        image, _, _ = _spot_scene(background=0.03)
        for name in list_presets():
            profile = get_preset(name)
            pipeline = OpticalPipeline(profile)
            out = pipeline.process(image)
            _sync()
            _assert_rgb(self, out)

    def test_every_stage_and_combined_90_degree_symmetry(self) -> None:
        image, _, _ = _spot_scene()
        profile = _symmetry_profile()
        phi = math.radians(25.0)
        rho = 0.55
        field = _field_for_spot(512, 512, rho, phi)
        field_rotated = _field_for_spot(
            512, 512, rho, phi - math.pi / 2.0
        )

        stages = [
            (
                "aberrations",
                LensProfile(
                    name="ab_only",
                    aberrations=profile.aberrations,
                    glare_halo=GlareHaloConfig(enabled=False),
                    ghosts_flares=GhostsFlaresConfig(enabled=False),
                    vignetting=VignettingConfig(enabled=False),
                ),
                None,
                None,
            ),
            (
                "glare_halo",
                LensProfile(
                    name="glare_only",
                    aberrations=AberrationConfig(enabled=False),
                    glare_halo=profile.glare_halo,
                    ghosts_flares=GhostsFlaresConfig(enabled=False),
                    vignetting=VignettingConfig(enabled=False),
                ),
                None,
                None,
            ),
            (
                "ghosts_flares",
                LensProfile(
                    name="ghost_only",
                    aberrations=AberrationConfig(enabled=False),
                    glare_halo=GlareHaloConfig(enabled=False),
                    ghosts_flares=profile.ghosts_flares,
                    vignetting=VignettingConfig(enabled=False),
                ),
                field,
                field_rotated,
            ),
            (
                "vignetting",
                LensProfile(
                    name="vignette_only",
                    aberrations=AberrationConfig(enabled=False),
                    glare_halo=GlareHaloConfig(enabled=False),
                    ghosts_flares=GhostsFlaresConfig(enabled=False),
                    vignetting=profile.vignetting,
                ),
                None,
                None,
            ),
        ]
        for name, stage_profile, original_field, rotated_field in stages:
            pipeline = OpticalPipeline(stage_profile)
            out = pipeline.process(image, original_field)
            rotated = pipeline.process(cp.rot90(image), rotated_field)
            _sync()
            self.assertLess(
                _symmetry_error(out, rotated),
                2e-2,
                f"{name} is not 90-degree rotationally equivariant",
            )

        pipeline = OpticalPipeline(profile)
        out = pipeline.process(image, field)
        rotated = pipeline.process(cp.rot90(image), field_rotated)
        _sync()
        self.assertLess(_symmetry_error(out, rotated), 2e-2)

    def test_pipeline_diagnostics_and_memory_hygiene(self) -> None:
        image, _, _ = _spot_scene(background=0.02)
        pipeline = OpticalPipeline(get_preset("vintage_compact_1990s"))
        out, diagnostics = pipeline.process(image, return_diagnostics=True)
        _sync()
        _assert_rgb(self, out)
        self.assertIn("glare_layer_ds", diagnostics.keys())
        self.assertIn("ghost_layer_ds", diagnostics.keys())
        self.assertEqual(diagnostics.glare_layer_ds.ndim, 3)
        self.assertEqual(diagnostics.ghost_layer_ds.ndim, 3)
        self.assertGreaterEqual(float(diagnostics.peak_pool_gb), 0.0)
        self.assertIn("aberrations", diagnostics.stage_times_ms)
        self.assertEqual(len(pipeline.tracker.stages), 4)


# ---------------------------------------------------------------------------
# Full-resolution 61 MP pipeline
# ---------------------------------------------------------------------------


class TestFull61MP(unittest.TestCase):
    def setUp(self) -> None:
        free_gpu_memory()

    def tearDown(self) -> None:
        free_gpu_memory()

    def test_full_pipeline_61mp_peak_vram_and_finiteness(self) -> None:
        sample = CAST_NIGHT2 if CAST_NIGHT2.exists() else CAST_DAY1
        if not sample.exists():
            self.skipTest("61 MP sample not available")

        tracker = VramTracker(max_vram_gb=12.0)
        with tracker.stage("61mp_optics_pipeline"):
            raw, clip_cfa, meta = read_bayer_dng(sample)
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
            pipeline = OpticalPipeline(
                get_preset("vintage_compact_1990s"),
                tracker=tracker,
            )
            out, diagnostics = pipeline.process(
                recovered,
                field,
                return_diagnostics=True,
            )
            _sync()

        self.assertEqual(tuple(int(v) for v in out.shape), (6376, 9570, 3))
        self.assertTrue(bool(cp.isfinite(out).all()))
        self.assertGreaterEqual(float(cp.min(out)), 0.0)
        self.assertLess(tracker.peak_used_gb, 6.0)
        self.assertLess(tracker.peak_device_delta_gb, 8.0)
        self.assertGreaterEqual(tracker.peak_device_used_gb, 0.0)
        self.assertLess(diagnostics.peak_pool_gb, 6.0)
        self.assertGreaterEqual(diagnostics.peak_device_gb, 0.0)
        self.assertTrue(np.isfinite(diagnostics.stage_times_ms["total"]))
        self.assertGreater(diagnostics.stage_times_ms["total"], 0.0)


if __name__ == "__main__":
    unittest.main()
