"""Memory-safe diagnostic previews and layer visualisation.

All preview helpers downsample *before* any colour conversion or tone mapping.  A
61 MP frame therefore never produces a full-resolution float32 XYZ/sRGB temporary
just to make a PNG.  The public helpers accept either NumPy or CuPy arrays and
always return ordinary NumPy ``uint8`` images, ready for :mod:`PIL`.

The colour path mirrors the DNG writer: white-balanced camera-linear RGB is mapped
to XYZ with the camera-to-XYZ ``ForwardMatrix2/1`` when the DNG provides one
(the physically correct DNG 1.7 route), falling back to
``inv(ColorMatrix2/1)`` for files without forward matrices.  XYZ is then mapped to
linear sRGB with the standard D65 matrix.  A gentle shoulder above 0.7 keeps
midtones true to the scene exposure while rolling recovered highlights and flares
off to white without a hard clipping edge.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:  # CuPy is a hard dependency of the project but keep NumPy-only use possible.
    import cupy as cp
except Exception:  # pragma: no cover - environment without CuPy
    cp = None  # type: ignore[assignment]

from .dng_io import DngMetadata
from .light_source import LightSourceField
from .optics.pipeline import OpticalDiagnostics

__all__ = [
    "develop_linear_to_srgb_u8",
    "render_light_sources_overlay",
    "render_layer_preview",
    "save_diagnostic_bundle",
]

# D65 XYZ -> linear sRGB (IEC 61966-2-1).
_XYZ_TO_SRGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float32,
)

_HEADER_BG = (18, 18, 21)
_HEADER_FG = (236, 238, 242)
_HEADER_H = 46
_LABEL_FONT_SIZE = 19


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _is_cupy(array: Any) -> bool:
    return cp is not None and isinstance(array, cp.ndarray)


def _as_small_numpy_rgb(
    rgb: Any,
    max_dim: int,
    *,
    name: str = "rgb",
) -> np.ndarray:
    """Return a downsampled, contiguous ``(H, W, 3)`` float32 NumPy view.

    Downsampling is done with an integer stride on the source device.  Only the
    small result is copied to host memory.
    """

    if max_dim < 1:
        raise ValueError("max_dim must be >= 1")

    if _is_cupy(rgb):
        arr = rgb
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"{name} must have shape (H, W, 3), got {arr.shape}")
        height, width = int(arr.shape[0]), int(arr.shape[1])
        step = max(1, int(math.ceil(max(height, width) / float(max_dim))))
        small = arr[::step, ::step]
        # ``cp.asnumpy`` copies only this small strided view.
        out = cp.asnumpy(small).astype(np.float32, copy=False)
    else:
        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"{name} must have shape (H, W, 3), got {arr.shape}")
        height, width = int(arr.shape[0]), int(arr.shape[1])
        step = max(1, int(math.ceil(max(height, width) / float(max_dim))))
        out = np.asarray(arr[::step, ::step], dtype=np.float32)

    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(out, 0.0, out=out)
    return np.ascontiguousarray(out, dtype=np.float32)


def _camera_to_xyz(meta: DngMetadata) -> np.ndarray:
    """Return the best available camera-WB -> XYZ matrix.

    DNG ``ForwardMatrix1/2`` already maps white-balanced camera-native RGB to
    XYZ.  ``ColorMatrix1/2`` is the inverse direction (XYZ -> camera), so its
    inverse is only a fallback for files that do not carry forward matrices.
    Using ``inv(ColorMatrix)`` on a file that *does* carry a forward matrix
    produces a strong magenta cast, which is exactly what the diagnostic previews
    must avoid.
    """

    forward = (
        meta.forward_matrix2
        if meta.forward_matrix2 is not None
        else meta.forward_matrix1
    )
    if forward is not None:
        matrix = np.asarray(forward, dtype=np.float32).reshape(3, 3)
        if np.all(np.isfinite(matrix)):
            return np.ascontiguousarray(matrix)

    color = (
        meta.color_matrix2 if meta.color_matrix2 is not None else meta.color_matrix1
    )
    if color is None:
        return np.eye(3, dtype=np.float32)
    matrix = np.asarray(color, dtype=np.float32).reshape(3, 3)
    if not np.all(np.isfinite(matrix)):
        return np.eye(3, dtype=np.float32)
    try:
        inv = np.linalg.inv(matrix).astype(np.float32)
    except np.linalg.LinAlgError:
        return np.eye(3, dtype=np.float32)
    if not np.all(np.isfinite(inv)):
        return np.eye(3, dtype=np.float32)
    return np.ascontiguousarray(inv)


def _exposure(meta: DngMetadata, exposure_offset_ev: float) -> float:
    value = float(meta.baseline_exposure) + float(exposure_offset_ev)
    if not math.isfinite(value):
        value = 0.0
    value = max(-20.0, min(20.0, value))
    return float(2.0**value)


def _soft_shoulder(x: np.ndarray, knee: float = 0.7) -> np.ndarray:
    """C1-continuous shoulder above ``knee`` with an asymptote of one.

    ``x <= knee`` is passed through unchanged, so ordinary midtones keep the
    exposure chosen by the photographer.  Above the knee an exponential roll-off
    maps ``x = 1`` to about ``0.89`` and ``x = 2.5`` to about ``0.999`` -- bright
    recovered highlights and flare cores become clean white instead of a hard
    clipped plateau, with no visible kink at the knee.
    """

    knee = float(knee)
    out = np.array(x, dtype=np.float32, copy=True)
    above = out > np.float32(knee)
    if np.any(above):
        excess = out[above] - np.float32(knee)
        span = max(1e-6, 1.0 - knee)
        out[above] = np.float32(knee) + np.float32(span) * (
            np.float32(1.0) - np.exp(-excess / np.float32(span))
        )
    np.clip(out, 0.0, 1.0, out=out)
    return out


def _srgb_oetf(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(
        linear <= np.float32(0.0031308),
        np.float32(12.92) * linear,
        np.float32(1.055) * np.power(linear, np.float32(1.0 / 2.4))
        - np.float32(0.055),
    )


def _font(size: int = _LABEL_FONT_SIZE) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_header(image: np.ndarray, text: str) -> Image.Image:
    """Return a new RGB image with a dark header strip and light label."""

    panel = Image.fromarray(np.ascontiguousarray(image), mode="RGB")
    canvas = Image.new("RGB", (panel.width, panel.height + _HEADER_H), _HEADER_BG)
    canvas.paste(panel, (0, _HEADER_H))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), text, fill=_HEADER_FG, font=_font())
    return canvas


def _side_by_side(
    left: np.ndarray,
    right: np.ndarray,
    left_label: str,
    right_label: str,
    *,
    gap: int = 8,
) -> np.ndarray:
    left_img = _draw_header(left, left_label)
    right_img = _draw_header(right, right_label)
    height = max(left_img.height, right_img.height)
    width = left_img.width + gap + right_img.width
    canvas = Image.new("RGB", (width, height), _HEADER_BG)
    canvas.paste(left_img, (0, 0))
    canvas.paste(right_img, (left_img.width + gap, 0))
    return np.asarray(canvas, dtype=np.uint8)


def _panel_strip(
    panels: list[np.ndarray],
    labels: list[str],
    *,
    gap: int = 8,
) -> np.ndarray:
    """Compose labelled RGB panels into one horizontal diagnostic strip."""

    if not panels:
        raise ValueError("at least one panel is required")
    if len(panels) != len(labels):
        raise ValueError("panels and labels must have the same length")
    images = [
        _draw_header(panel, label)
        for panel, label in zip(panels, labels)
    ]
    height = max(image.height for image in images)
    width = sum(image.width for image in images) + gap * (len(images) - 1)
    canvas = Image.new("RGB", (width, height), _HEADER_BG)
    x = 0
    for image in images:
        canvas.paste(image, (x, 0))
        x += image.width + gap
    return np.asarray(canvas, dtype=np.uint8)


def _safe_preview(
    source: Any,
    meta: DngMetadata,
    max_dim: int,
    *,
    name: str,
    exposure_offset_ev: float = 0.0,
    tone_curve: str = "reinhard",
) -> np.ndarray:
    """Develop ``source`` or pass an already-developed uint8 preview through."""

    if _is_cupy(source):
        if source.dtype == cp.uint8:
            arr = cp.asnumpy(source)
            if arr.ndim != 3 or int(arr.shape[2]) != 3:
                raise ValueError(f"{name} uint8 preview must have shape (H, W, 3)")
            return np.ascontiguousarray(arr, dtype=np.uint8)
    else:
        arr = np.asarray(source)
        if arr.dtype == np.uint8:
            if arr.ndim != 3 or int(arr.shape[2]) != 3:
                raise ValueError(f"{name} uint8 preview must have shape (H, W, 3)")
            return np.ascontiguousarray(arr, dtype=np.uint8)
    return develop_linear_to_srgb_u8(
        source,
        meta,
        max_dim=max_dim,
        exposure_offset_ev=exposure_offset_ev,
        tone_curve=tone_curve,
    )


# ---------------------------------------------------------------------------
# Public preview development
# ---------------------------------------------------------------------------


def develop_linear_to_srgb_u8(
    rgb_wb: np.ndarray | Any,
    meta: DngMetadata,
    max_dim: int = 1600,
    exposure_offset_ev: float = 0.0,
    tone_curve: str = "reinhard",
) -> np.ndarray:
    """Develop white-balanced camera-linear RGB into an sRGB ``uint8`` preview.

    Parameters
    ----------
    rgb_wb:
        ``(H, W, 3)`` white-balanced scene-linear camera RGB, NumPy or CuPy.
    meta:
        DNG metadata providing the colour matrix and ``BaselineExposure``.
    max_dim:
        Maximum width/height of the returned preview.  The image is downsampled
        with an integer stride *before* colour conversion.
    exposure_offset_ev:
        Extra exposure in stops, applied together with ``BaselineExposure``.
    tone_curve:
        ``"reinhard"`` (soft shoulder above 0.7) or ``"clip"``.
    """

    curve = str(tone_curve).strip().lower()
    if curve not in ("reinhard", "clip"):
        raise ValueError("tone_curve must be 'reinhard' or 'clip'")

    small = _as_small_numpy_rgb(rgb_wb, max_dim, name="rgb_wb")
    exposure = _exposure(meta, exposure_offset_ev)

    # Camera WB-linear -> XYZ -> linear sRGB.  Both matrices are 3x3, so these
    # are tiny host-side operations on the already-downsampled canvas.
    camera_to_xyz = _camera_to_xyz(meta)
    data = small * np.float32(exposure)
    xyz = data @ camera_to_xyz.T
    linear = xyz @ _XYZ_TO_SRGB.T
    np.nan_to_num(linear, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(linear, 0.0, out=linear)

    if curve == "clip":
        np.clip(linear, 0.0, 1.0, out=linear)
    else:
        linear = _soft_shoulder(linear, knee=0.7)

    srgb = _srgb_oetf(linear)
    srgb = np.clip(srgb, 0.0, 1.0)
    return np.ascontiguousarray(np.rint(srgb * np.float32(255.0)).astype(np.uint8))


# ---------------------------------------------------------------------------
# Overlays and layers
# ---------------------------------------------------------------------------


def _ring_color(source_rgb: Any) -> tuple[int, int, int]:
    rgb = np.asarray(source_rgb, dtype=np.float64).reshape(-1)
    if rgb.size != 3 or not np.all(np.isfinite(rgb)):
        rgb = np.ones(3, dtype=np.float64)
    rgb = np.clip(rgb, 0.0, None)
    peak = float(np.max(rgb))
    if peak <= 1e-9:
        rgb = np.ones(3, dtype=np.float64)
        peak = 1.0
    rgb = rgb / peak
    # Keep the ring clearly visible on both dark and bright backgrounds.
    rgb = 0.25 + 0.75 * rgb
    return tuple(int(round(255.0 * float(v))) for v in np.clip(rgb, 0.0, 1.0))


def _text_with_backdrop(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    *,
    fill: tuple[int, int, int] = (240, 240, 240),
    background: tuple[int, int, int] = (10, 10, 12),
) -> None:
    x, y = xy
    try:
        bbox = draw.textbbox((x, y), text, font=font)
        width = max(1, bbox[2] - bbox[0])
        height = max(1, bbox[3] - bbox[1])
    except Exception:  # pragma: no cover - very old Pillow
        width, height = (7 * len(text), 12)
    draw.rectangle(
        (x - 3, y - 2, x + width + 3, y + height + 2),
        fill=background,
    )
    draw.text((x, y), text, fill=fill, font=font)


def render_light_sources_overlay(
    preview_u8: np.ndarray,
    light_field: LightSourceField,
) -> np.ndarray:
    """Draw detected sources and the optical centre onto a preview.

    The returned array is a new ``(H_p, W_p, 3)`` ``uint8`` image; the input is
    never modified.
    """

    preview = np.asarray(preview_u8)
    if preview.ndim != 3 or preview.shape[2] != 3:
        raise ValueError(f"preview_u8 must have shape (H, W, 3), got {preview.shape}")
    preview = np.ascontiguousarray(preview, dtype=np.uint8)
    image = Image.fromarray(preview, mode="RGB")
    draw = ImageDraw.Draw(image)
    height_px, width_px = int(preview.shape[0]), int(preview.shape[1])
    font = _font(15)

    image_h, image_w = light_field.image_shape
    if image_h < 2 or image_w < 2:
        image_h, image_w = height_px, width_px
    scale_x = float(width_px) / float(max(1, image_w))
    scale_y = float(height_px) / float(max(1, image_h))

    cx, cy = light_field.optical_center
    cx_p = float(cx) * scale_x
    cy_p = float(cy) * scale_y
    arm = max(7, int(round(0.012 * max(width_px, height_px))))
    draw.line((cx_p - arm, cy_p, cx_p + arm, cy_p), fill=(0, 235, 255), width=2)
    draw.line((cx_p, cy_p - arm, cx_p, cy_p + arm), fill=(0, 235, 255), width=2)
    draw.ellipse(
        (cx_p - 4, cy_p - 4, cx_p + 4, cy_p + 4),
        outline=(0, 235, 255),
        width=2,
    )
    _text_with_backdrop(
        draw,
        (int(cx_p + arm + 4), int(cy_p - 8)),
        "optical center",
        font,
        fill=(0, 235, 255),
    )

    for index, source in enumerate(light_field.sources):
        x = float(source.x) * scale_x
        y = float(source.y) * scale_y
        avg_scale = 0.5 * (scale_x + scale_y)
        radius = max(6, int(round(float(source.radius_px) * avg_scale)))
        radius = min(radius, max(width_px, height_px))
        color = _ring_color(source.color_rgb)
        length_px = float(getattr(source, "length_px", 0.0))
        if source.kind == "strip_light" and length_px > 2.0 * float(source.radius_px):
            half_len = 0.5 * length_px * avg_scale
            half_w = max(5.0, float(source.radius_px) * avg_scale)
            angle = float(getattr(source, "axis_angle_rad", 0.0))
            ca, sa = math.cos(angle), math.sin(angle)
            nx_v, ny_v = -sa, ca
            corners = [
                (x + s_l * half_len * ca + s_w * half_w * nx_v,
                 y + s_l * half_len * sa + s_w * half_w * ny_v)
                for s_l, s_w in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
            ]
            draw.polygon(corners, outline=(5, 5, 5), width=4)
            draw.polygon(corners, outline=color, width=2)
            draw.line(
                (x - half_len * ca, y - half_len * sa, x + half_len * ca, y + half_len * sa),
                fill=color,
                width=1,
            )
            offset_x = max(radius, int(round(abs(half_len * ca) + half_w)))
        else:
            # A dark halo keeps the coloured ring legible over any scene content.
            draw.ellipse(
                (x - radius - 2, y - radius - 2, x + radius + 2, y + radius + 2),
                outline=(5, 5, 5),
                width=3,
            )
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                outline=color,
                width=2,
            )
            offset_x = radius
        draw.line((x - 5, y, x + 5, y), fill=color, width=2)
        draw.line((x, y - 5, x, y + 5), fill=color, width=2)
        flare_val = float(getattr(source, "flare_strength", 0.0))
        label = (
            f"#{index} f={flare_val:.2f} flux={float(source.estimated_flux):.3g} "
            f"{source.kind}"
        )
        text_x = int(min(max(2, x + offset_x + 5), max(2, width_px - 260)))
        text_y = int(min(max(2, y - 9), max(2, height_px - 20)))
        _text_with_backdrop(draw, (text_x, text_y), label, font, fill=color)

    return np.asarray(image, dtype=np.uint8)


def render_layer_preview(
    layer_ds: np.ndarray | Any,
    meta: DngMetadata,
    max_dim: int = 1200,
    gain_ev: float = 2.0,
) -> np.ndarray:
    """Develop an isolated additive optical layer for inspection.

    ``gain_ev`` is added on top of ``BaselineExposure`` and the same soft
    shoulder as the main preview is used, so faint veiling glare, SA rings,
    starbursts, ghosts and arc flares remain visible without blowing out.
    """

    arr = np.asarray(layer_ds) if not _is_cupy(layer_ds) else layer_ds
    if getattr(arr, "ndim", 0) == 2:
        # A monochrome diagnostic layer is a valid additive RGB layer.
        arr = np.repeat(np.asarray(arr)[..., None], 3, axis=-1) if not _is_cupy(arr) else cp.repeat(arr[..., None], 3, axis=-1)
    if getattr(arr, "ndim", 0) != 3 or int(arr.shape[2]) != 3:
        raise ValueError(
            f"layer_ds must have shape (H, W, 3) or (H, W), got {getattr(arr, 'shape', None)}"
        )
    return develop_linear_to_srgb_u8(
        arr,
        meta,
        max_dim=max_dim,
        exposure_offset_ev=float(gain_ev),
        tone_curve="reinhard",
    )


# ---------------------------------------------------------------------------
# Full diagnostic bundle
# ---------------------------------------------------------------------------


def _json_number(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        return 0.0
    return number


def _source_summary(source: Any) -> dict[str, Any]:
    return {
        "x": _json_number(source.x),
        "y": _json_number(source.y),
        "nx": _json_number(source.nx),
        "ny": _json_number(source.ny),
        "radius_px": _json_number(source.radius_px),
        "area_px": _json_number(source.area_px),
        "estimated_flux": _json_number(source.estimated_flux),
        "peak_excess": _json_number(source.peak_excess),
        "color_rgb": [_json_number(v) for v in source.color_rgb],
        "confidence": _json_number(source.confidence),
        "kind": str(source.kind),
        "flare_strength": _json_number(getattr(source, "flare_strength", 0.0)),
        "core_3ch_fraction": _json_number(
            getattr(source, "core_3ch_fraction", 0.0)
        ),
        "aspect_ratio": _json_number(getattr(source, "aspect_ratio", 1.0)),
        "length_px": _json_number(getattr(source, "length_px", 0.0)),
        "axis_angle_rad": _json_number(getattr(source, "axis_angle_rad", 0.0)),
    }


def save_diagnostic_bundle(
    out_dir: str | Path,
    stem: str,
    rgb_wb_before: Any,
    rgb_wb_after: Any,
    light_field: LightSourceField,
    diagnostics: OpticalDiagnostics,
    meta: DngMetadata,
    write_info: Mapping[str, Any],
    vram_tracker: Any | None = None,
) -> dict[str, Path]:
    """Write the before/after, sources, layers and JSON telemetry bundle.

    ``rgb_wb_before`` / ``rgb_wb_after`` may be either white-balanced linear
    arrays or already-developed ``uint8`` previews.  The CLI passes the small
    previews captured around the optical pipeline so two full-resolution frames
    are never resident at once.
    """

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = str(stem).strip() or "preview"

    before = _safe_preview(
        rgb_wb_before, meta, 1600, name="rgb_wb_before", tone_curve="reinhard"
    )
    after = _safe_preview(
        rgb_wb_after, meta, 1600, name="rgb_wb_after", tone_curve="reinhard"
    )
    if before.shape != after.shape:
        height = min(before.shape[0], after.shape[0])
        width = min(before.shape[1], after.shape[1])
        before = before[:height, :width]
        after = after[:height, :width]

    paths: dict[str, Path] = {}

    before_after = _side_by_side(
        before,
        after,
        "Debayer + Highlight Recovery",
        "Vintage Lens Optical Output",
    )
    before_after_path = out_dir / f"{stem}_before_after.png"
    Image.fromarray(before_after, mode="RGB").save(before_after_path, format="PNG")
    paths["before_after"] = before_after_path

    sources_img = render_light_sources_overlay(before, light_field)
    sources_path = out_dir / f"{stem}_sources.png"
    Image.fromarray(sources_img, mode="RGB").save(sources_path, format="PNG")
    paths["sources"] = sources_path

    glare = render_layer_preview(
        diagnostics.glare_layer_ds, meta, max_dim=1200, gain_ev=2.0
    )
    ghosts = render_layer_preview(
        diagnostics.ghost_layer_ds, meta, max_dim=1200, gain_ev=2.0
    )
    caustic_layer = getattr(diagnostics, "caustic_layer_ds", None)
    caustic = None
    if caustic_layer is not None:
        caustic = render_layer_preview(
            caustic_layer, meta, max_dim=1200, gain_ev=2.0
        )
    panels = [glare, ghosts]
    labels = ["Glare / SA Halo (+2 EV)", "Ghosts / Arc Flares (+2 EV)"]
    if caustic is not None:
        panels.append(caustic)
        labels.append("Caustic Rainbow (+2 EV)")
    height = min(panel.shape[0] for panel in panels)
    width = min(panel.shape[1] for panel in panels)
    panels = [panel[:height, :width] for panel in panels]
    layers_img = _panel_strip(panels, labels)
    layers_path = out_dir / f"{stem}_layers.png"
    Image.fromarray(layers_img, mode="RGB").save(layers_path, format="PNG")
    paths["layers"] = layers_path

    peak_pool = (
        float(getattr(vram_tracker, "peak_used_gb", diagnostics.peak_pool_gb))
        if vram_tracker is not None
        else float(diagnostics.peak_pool_gb)
    )
    peak_device = (
        float(getattr(vram_tracker, "peak_device_used_gb", diagnostics.peak_device_gb))
        if vram_tracker is not None
        else float(diagnostics.peak_device_gb)
    )
    if vram_tracker is not None:
        baseline_device = float(
            getattr(vram_tracker, "baseline_device_used_gb", 0.0)
        )
        peak_device_delta = float(
            getattr(
                vram_tracker,
                "peak_device_delta_gb",
                max(0.0, peak_device - baseline_device),
            )
        )
    else:
        baseline_device = 0.0
        peak_device_delta = peak_device
    stage_times = {
        str(name): _json_number(value)
        for name, value in dict(getattr(diagnostics, "stage_times_ms", {})).items()
    }
    if vram_tracker is not None:
        for stage in getattr(vram_tracker, "stages", []):
            stage_times[str(stage.name)] = _json_number(stage.elapsed_ms)

    output_shape = list(write_info.get("shape", (0, 0, 0)))
    input_shape = [int(meta.height), int(meta.width), 3]
    report = {
        "stem": stem,
        "preset": str(write_info.get("preset", "unknown")),
        "input": {
            "shape": input_shape,
            "width": int(meta.width),
            "height": int(meta.height),
        },
        "output": {
            "path": str(write_info.get("output_path", "")),
            "shape": [int(v) for v in output_shape],
            "format": str(write_info.get("output_format", "uint16")),
            "file_size_bytes": int(write_info.get("file_size_bytes", 0)),
        },
        "headroom_scale": _json_number(write_info.get("headroom_scale", 1.0)),
        "baseline_exposure_in": _json_number(meta.baseline_exposure),
        "baseline_exposure_out": _json_number(
            write_info.get("baseline_exposure_out", meta.baseline_exposure)
        ),
        "light_sources": {
            "count": int(len(light_field.sources)),
            "summary": [_source_summary(source) for source in light_field.sources],
            "ds_scale": int(light_field.ds_scale),
            "optical_center": [
                _json_number(light_field.optical_center[0]),
                _json_number(light_field.optical_center[1]),
            ],
        },
        "caustic_layer_energy": (
            _json_number(float(cp.sum(caustic_layer)))
            if caustic_layer is not None
            else 0.0
        ),
        "stage_times_ms": stage_times,
        "peak_cupy_pool_gib": _json_number(peak_pool),
        "peak_cuda_device_gib": _json_number(peak_device),
        "baseline_cuda_device_gib": _json_number(baseline_device),
        "peak_cuda_device_delta_gib": _json_number(peak_device_delta),
        "vram_limit_gib": _json_number(
            getattr(vram_tracker, "max_vram_gb", write_info.get("max_vram_gb", 12.0))
        ),
        "images": {
            "before_after": before_after_path.name,
            "sources": sources_path.name,
            "layers": layers_path.name,
        },
    }
    report_path = out_dir / f"{stem}_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    paths["report"] = report_path
    return paths
