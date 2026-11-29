"""Command-line interface and the high-level :func:`process_dng` pipeline.

The processing function is intentionally explicit about GPU lifetime: every stage is
wrapped in :class:`~vintage_lens.utils.vram.VramTracker`, and full-resolution
intermediates are deleted and the CuPy pool is flushed before the next stage starts.
When diagnostics are requested, the "before" preview is captured immediately after
highlight recovery, before the optical pipeline allocates its own full-resolution
working copies.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import cupy as cp

from .config import LensProfile
from .demosaic import demosaic_bayer
from .dng_io import DngMetadata, read_bayer_dng, write_linear_dng
from .highlight_recovery import from_wb_linear, recover_highlights_wb
from .light_source import (
    BaseLightSourceEstimator,
    DefaultLightSourceEstimator,
    LightSourceField,
)
from .optics.pipeline import OpticalDiagnostics, OpticalPipeline
from .optics.presets import get_preset, list_presets
from .utils.vram import VramTracker, free_gpu_memory
from .viz import develop_linear_to_srgb_u8, save_diagnostic_bundle

__all__ = ["process_dng", "build_parser", "main"]


_DEMOSAIC_BACKENDS = ("rcd_cupy", "bilinear_cupy")
_OUTPUT_FORMATS = ("uint16", "float32")
_COMPRESSIONS = ("deflate", "none")
_HIGHLIGHT_MODES = ("reconstruct_color", "clip_desaturate")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_profile(profile: LensProfile | str) -> LensProfile:
    if isinstance(profile, LensProfile):
        return profile
    if isinstance(profile, str):
        return get_preset(profile)
    raise TypeError("profile must be a LensProfile or a built-in preset name")


def _resolve_estimator(
    estimator: BaseLightSourceEstimator | None,
) -> BaseLightSourceEstimator:
    if estimator is None:
        return DefaultLightSourceEstimator()
    if not hasattr(estimator, "estimate"):
        raise TypeError("light_estimator must implement estimate(rgb_wb, clip_mask, meta)")
    return estimator


def _stage_times(tracker: VramTracker) -> dict[str, float]:
    return {str(stage.name): float(stage.elapsed_ms) for stage in tracker.stages}


def _validate_args(
    *,
    output_format: str,
    compression: str,
    demosaic_backend: str,
    highlight_mode: str,
    max_vram_gb: float,
) -> None:
    if output_format not in _OUTPUT_FORMATS:
        raise ValueError(f"output_format must be one of {_OUTPUT_FORMATS}")
    if compression not in _COMPRESSIONS:
        raise ValueError(f"compression must be one of {_COMPRESSIONS}")
    if demosaic_backend not in _DEMOSAIC_BACKENDS:
        raise ValueError(f"demosaic_backend must be one of {_DEMOSAIC_BACKENDS}")
    if highlight_mode not in _HIGHLIGHT_MODES:
        raise ValueError(f"highlight_mode must be one of {_HIGHLIGHT_MODES}")
    if not math.isfinite(float(max_vram_gb)) or float(max_vram_gb) <= 0.0:
        raise ValueError("max_vram_gb must be finite and > 0")


# ---------------------------------------------------------------------------
# High-level processing API
# ---------------------------------------------------------------------------


def process_dng(
    input_path: str | Path,
    output_path: str | Path,
    profile: LensProfile | str = "vintage_compact_1990s",
    *,
    output_format: str = "uint16",
    compression: str = "deflate",
    headroom_scale: float | None = None,
    demosaic_backend: str = "rcd_cupy",
    highlight_mode: str | None = None,
    light_estimator: BaseLightSourceEstimator | None = None,
    diagnostics_dir: str | Path | None = None,
    max_vram_gb: float = 12.0,
    enforce_vram_limit: bool = False,
) -> dict[str, Any]:
    """Run the complete Bayer DNG -> Linear DNG vintage lens pipeline.

    Parameters are intentionally the same as the CLI flags.  The returned dictionary
    contains the output path, preset name, DNG writer summary, number of detected
    light sources, peak CuPy pool / CUDA device memory, per-stage timings and the
    diagnostic bundle paths (when ``diagnostics_dir`` is set).
    """

    input_path = Path(input_path)
    output_path = Path(output_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"input DNG not found: {input_path}")

    profile_obj = _resolve_profile(profile)
    if highlight_mode is None:
        highlight_mode = profile_obj.highlight_recovery_mode
    highlight_mode = str(highlight_mode)
    estimator = _resolve_estimator(light_estimator)
    _validate_args(
        output_format=str(output_format),
        compression=str(compression),
        demosaic_backend=str(demosaic_backend),
        highlight_mode=highlight_mode,
        max_vram_gb=float(max_vram_gb),
    )

    tracker = VramTracker(
        max_vram_gb=float(max_vram_gb),
        enforce_limit=bool(enforce_vram_limit),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path: Path | None = (
        Path(diagnostics_dir) if diagnostics_dir is not None else None
    )

    meta: DngMetadata | None = None
    light_field: LightSourceField | None = None
    diagnostics: OpticalDiagnostics | None = None
    write_info: dict[str, Any] = {}
    before_preview_u8 = None
    after_preview_u8 = None
    diagnostics_paths: dict[str, Path] = {}

    try:
        # -- read ---------------------------------------------------------
        with tracker.stage("read_dng"):
            raw_np, clip_cfa_np, meta = read_bayer_dng(input_path)
        raw_gpu = cp.asarray(raw_np, dtype=cp.float32)
        clip_cfa_gpu = cp.asarray(clip_cfa_np)
        del raw_np, clip_cfa_np
        free_gpu_memory()

        # -- demosaic -----------------------------------------------------
        with tracker.stage("demosaic"):
            rgb_cam, clip_rgb = demosaic_bayer(
                raw_gpu,
                meta.cfa_pattern,
                clip_cfa_gpu,
                backend=str(demosaic_backend),
            )
            del raw_gpu, clip_cfa_gpu
        free_gpu_memory()

        # -- white-balanced highlight recovery -----------------------------
        with tracker.stage("highlight_recovery"):
            rgb_wb = recover_highlights_wb(
                rgb_cam,
                clip_rgb,
                meta.wb_gains(),
                mode=highlight_mode,
            )
            del rgb_cam
        free_gpu_memory()

        # Capture the small "before" preview now, while the optical pipeline has
        # not yet allocated its own full-resolution copies.  Only a <= 1600 px
        # uint8 canvas survives this block.
        if diagnostics_path is not None:
            before_preview_u8 = develop_linear_to_srgb_u8(
                rgb_wb, meta, max_dim=1600, tone_curve="reinhard"
            )

        # -- light source inference --------------------------------------
        with tracker.stage("light_source_estimation"):
            light_field = estimator.estimate(rgb_wb, clip_rgb, meta)
            del clip_rgb
        free_gpu_memory()

        # -- optical pipeline (its four stages are tracked internally) ------
        pipeline = OpticalPipeline(
            profile_obj,
            tracker=tracker,
            max_vram_gb=float(max_vram_gb),
        )
        rgb_wb_out, diagnostics = pipeline.process(
            rgb_wb,
            light_field,
            meta=meta,
            return_diagnostics=True,
        )
        del rgb_wb
        free_gpu_memory()

        if diagnostics_path is not None:
            after_preview_u8 = develop_linear_to_srgb_u8(
                rgb_wb_out, meta, max_dim=1600, tone_curve="reinhard"
            )

        # -- convert back to camera-native linear and write -----------------
        with tracker.stage("write_dng"):
            rgb_cam_out = from_wb_linear(rgb_wb_out, meta.wb_gains())
            del rgb_wb_out
            free_gpu_memory()
            rgb_host = cp.asnumpy(rgb_cam_out)
            del rgb_cam_out
            free_gpu_memory()
            write_info = write_linear_dng(
                output_path,
                rgb_host,
                meta,
                output_format=str(output_format),
                compression=str(compression),
                headroom_scale=headroom_scale,
            )
            del rgb_host
            free_gpu_memory()

        write_info = dict(write_info)
        write_info.update(
            {
                "preset": profile_obj.name,
                "output_path": str(output_path),
                "max_vram_gb": float(max_vram_gb),
            }
        )

        # -- diagnostics bundle ------------------------------------------
        if diagnostics_path is not None:
            with tracker.stage("diagnostics"):
                diagnostics_paths = save_diagnostic_bundle(
                    diagnostics_path,
                    output_path.stem,
                    before_preview_u8,
                    after_preview_u8,
                    light_field,
                    diagnostics,
                    meta,
                    write_info,
                    vram_tracker=tracker,
                )
    finally:
        before_preview_u8 = None
        after_preview_u8 = None
        diagnostics_paths = dict(diagnostics_paths)
        free_gpu_memory()

    if meta is None or light_field is None or diagnostics is None:
        raise RuntimeError("pipeline did not complete")

    stage_times = _stage_times(tracker)
    return {
        "output_path": output_path,
        "preset": profile_obj.name,
        "write_info": write_info,
        "num_sources": int(len(light_field.sources)),
        "light_sources": [
            {
                "x": float(source.x),
                "y": float(source.y),
                "radius_px": float(source.radius_px),
                "estimated_flux": float(source.estimated_flux),
                "flare_strength": float(
                    getattr(source, "flare_strength", 0.0)
                ),
                "core_3ch_fraction": float(
                    getattr(source, "core_3ch_fraction", 0.0)
                ),
                "kind": str(source.kind),
            }
            for source in light_field.sources
        ],
        "peak_pool_gb": float(tracker.peak_used_gb),
        "peak_device_gb": float(tracker.peak_device_used_gb),
        "peak_device_delta_gb": float(tracker.peak_device_delta_gb),
        "baseline_device_gb": float(tracker.baseline_device_used_gb),
        "stage_times_ms": stage_times,
        "diagnostics_paths": diagnostics_paths,
        "input_shape": (int(meta.height), int(meta.width), 3),
        "output_shape": tuple(int(v) for v in write_info.get("shape", (0, 0, 0))),
        "highlight_mode": highlight_mode,
        "demosaic_backend": str(demosaic_backend),
        "output_format": str(output_format),
        "compression": str(compression),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the ``vintage-lens`` argument parser."""

    parser = argparse.ArgumentParser(
        prog="vintage-lens",
        description=(
            "Simulate vintage point-and-shoot lens defects in scene-linear RAW "
            "space and write an Adobe DNG 1.7.1 Linear Raw file."
        ),
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="input Bayer DNG (optional with --list-presets / --dump-preset)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="output Linear DNG (default: outputs/<stem>_<preset>.dng)",
    )
    parser.add_argument(
        "--preset",
        default="vintage_compact_1990s",
        help="built-in lens preset (default: vintage_compact_1990s)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="custom LensProfile YAML (overrides --preset)",
    )
    parser.add_argument(
        "--output-format",
        choices=_OUTPUT_FORMATS,
        default="uint16",
        help="Linear DNG sample format (default: uint16)",
    )
    parser.add_argument(
        "--compression",
        choices=_COMPRESSIONS,
        default="deflate",
        help="Linear DNG compression (default: deflate)",
    )
    parser.add_argument(
        "--highlight-mode",
        choices=_HIGHLIGHT_MODES,
        default=None,
        help="highlight recovery mode (default: profile setting)",
    )
    parser.add_argument(
        "--demosaic",
        choices=_DEMOSAIC_BACKENDS,
        default="rcd_cupy",
        help="demosaic backend (default: rcd_cupy)",
    )
    parser.add_argument(
        "--diagnostics-dir",
        default=None,
        help="write before/after, sources, layers PNGs and a JSON report here",
    )
    parser.add_argument(
        "--max-vram-gb",
        type=float,
        default=12.0,
        help="VRAM budget in GiB (default: 12.0)",
    )
    parser.add_argument(
        "--enforce-vram-limit",
        action="store_true",
        help="raise MemoryError when a tracked stage exceeds --max-vram-gb",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="print built-in preset names and exit",
    )
    parser.add_argument(
        "--dump-preset",
        metavar="NAME",
        default=None,
        help="print the YAML of a built-in preset and exit",
    )
    return parser


def _print_summary(summary: dict[str, Any]) -> None:
    output_path = summary.get("output_path")
    write_info = summary.get("write_info", {})
    print(f"output: {output_path}")
    print(f"preset: {summary.get('preset')}")
    print(
        "shape: "
        f"{summary.get('output_shape')} | "
        f"format={summary.get('output_format')} "
        f"compression={summary.get('compression')}"
    )
    print(
        "headroom_scale="
        f"{float(write_info.get('headroom_scale', 1.0)):.6f} | "
        "BaselineExposure="
        f"{float(write_info.get('baseline_exposure_out', 0.0)):.6f}"
    )
    print(f"light_sources: {summary.get('num_sources', 0)}")
    print(
        "peak_vram: "
        f"pool={float(summary.get('peak_pool_gb', 0.0)):.3f} GiB "
        f"device={float(summary.get('peak_device_gb', 0.0)):.3f} GiB "
        f"delta={float(summary.get('peak_device_delta_gb', 0.0)):.3f} GiB "
        f"(baseline={float(summary.get('baseline_device_gb', 0.0)):.3f} GiB)"
    )
    stage_times = dict(summary.get("stage_times_ms", {}))
    if stage_times:
        total = float(stage_times.get("total", sum(stage_times.values())))
        print(f"total_stage_time: {total:.1f} ms")
    diagnostics_paths = dict(summary.get("diagnostics_paths", {}))
    if diagnostics_paths:
        print("diagnostics:")
        for key in ("before_after", "sources", "layers", "report"):
            if key in diagnostics_paths:
                print(f"  {key}: {diagnostics_paths[key]}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point.  Returns a process exit code."""

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_presets:
        for name in list_presets():
            print(name)
        return 0

    if args.dump_preset is not None:
        try:
            preset = get_preset(args.dump_preset)
        except KeyError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(preset.to_yaml(), end="")
        return 0

    if not args.input:
        parser.error("the following arguments are required: input")

    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"input DNG not found: {input_path}", file=sys.stderr)
        return 2

    profile: LensProfile | str = args.preset
    if args.config is not None:
        config_path = Path(args.config)
        if not config_path.is_file():
            print(f"config file not found: {config_path}", file=sys.stderr)
            return 2
        try:
            profile = LensProfile.load_yaml(config_path)
        except Exception as exc:
            print(f"failed to load config {config_path}: {exc}", file=sys.stderr)
            return 2
    else:
        try:
            profile = get_preset(args.preset)
        except KeyError as exc:
            print(str(exc), file=sys.stderr)
            return 2

    output_path = (
        Path(args.output)
        if args.output is not None
        else Path("outputs") / f"{input_path.stem}_{profile.name}.dng"
    )

    started = time.perf_counter()
    try:
        summary = process_dng(
            input_path,
            output_path,
            profile=profile,
            output_format=args.output_format,
            compression=args.compression,
            demosaic_backend=args.demosaic,
            highlight_mode=args.highlight_mode,
            diagnostics_dir=args.diagnostics_dir,
            max_vram_gb=float(args.max_vram_gb),
            enforce_vram_limit=bool(args.enforce_vram_limit),
        )
    except (FileNotFoundError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except MemoryError as exc:
        print(f"VRAM error: {exc}", file=sys.stderr)
        return 3

    elapsed = (time.perf_counter() - started) * 1000.0
    _print_summary(summary)
    print(f"wall_time: {elapsed:.1f} ms")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
