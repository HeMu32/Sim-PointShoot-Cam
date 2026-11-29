"""DNG reading and DNG 1.7.1 Linear DNG writing.

The reader intentionally targets the *Bayer* DNG layout used by the project
samples: a reduced-resolution IFD0 preview and a full-resolution CFA image in
SubIFDs[0].  The writer produces the standard Adobe two-IFD Linear DNG layout:

* IFD0: 8-bit sRGB preview (NewSubfileType = 1) plus root DNG metadata.
* SubIFD0: full-resolution 3-channel LinearRaw (PhotometricInterpretation
  = 34892), with no Bayer-only tags.

All full-resolution output quantization and preview colour math is done in
float32.  Metadata rationalization uses float64 where needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import tifffile

# TIFF / DNG tag codes used by this module.
_TAG_ORIENTATION = 274
_TAG_MAKE = 271
_TAG_MODEL = 272
_TAG_SOFTWARE = 305
_TAG_EXIF_IFD = 34665
_TAG_CFA_REPEAT_PATTERN_DIM = 33421
_TAG_CFA_PATTERN = 33422
_TAG_DNG_VERSION = 50706
_TAG_DNG_BACKWARD_VERSION = 50707
_TAG_UNIQUE_CAMERA_MODEL = 50708
_TAG_CFA_PLANE_COLOR = 50710
_TAG_CFA_LAYOUT = 50711
_TAG_LINEARIZATION_TABLE = 50712
_TAG_BLACK_LEVEL_REPEAT_DIM = 50713
_TAG_BLACK_LEVEL = 50714
_TAG_WHITE_LEVEL = 50717
_TAG_DEFAULT_SCALE = 50718
_TAG_DEFAULT_CROP_ORIGIN = 50719
_TAG_DEFAULT_CROP_SIZE = 50720
_TAG_COLOR_MATRIX1 = 50721
_TAG_COLOR_MATRIX2 = 50722
_TAG_CAMERA_CALIBRATION1 = 50723
_TAG_CAMERA_CALIBRATION2 = 50724
_TAG_ANALOG_BALANCE = 50727
_TAG_AS_SHOT_NEUTRAL = 50728
_TAG_BASELINE_EXPOSURE = 50730
_TAG_BASELINE_NOISE = 50731
_TAG_BASELINE_SHARPNESS = 50732
_TAG_LINEAR_RESPONSE_LIMIT = 50734
_TAG_DNG_LENS_INFO = 50736
_TAG_CALIBRATION_ILLUMINANT1 = 50778
_TAG_CALIBRATION_ILLUMINANT2 = 50779
_TAG_CAMERA_CALIBRATION_SIG = 50931
_TAG_PROFILE_CALIBRATION_SIG = 50932
_TAG_PROFILE_NAME = 50936
_TAG_PROFILE_HUE_SAT_MAP_DIMS = 50937
_TAG_PROFILE_HUE_SAT_MAP_DATA1 = 50938
_TAG_PROFILE_HUE_SAT_MAP_DATA2 = 50939
_TAG_PROFILE_EMBED_POLICY = 50941
_TAG_PROFILE_COPYRIGHT = 50942
_TAG_FORWARD_MATRIX1 = 50964
_TAG_FORWARD_MATRIX2 = 50965
_TAG_PROFILE_LOOK_TABLE_DIMS = 50981
_TAG_PROFILE_LOOK_TABLE_DATA = 50982
_TAG_NOISE_PROFILE = 51041
_TAG_ACTIVE_AREA = 50829

_TAG_EXPOSURE_TIME = 33434
_TAG_FNUMBER = 33437
_TAG_ISO = 34855
_TAG_DATETIME_ORIGINAL = 36867
_TAG_FOCAL_LENGTH = 37386
_TAG_LENS_MODEL = 42036

_PHOTOMETRIC_CFA = 32803
_PHOTOMETRIC_LINEAR_RAW = 34892

_XYZ_TO_SRGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float64,
)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return default
        return float(arr[0])
    except (TypeError, ValueError):
        return default


def _rationals(value: Any) -> np.ndarray:
    """Convert a TIFF RATIONAL/SRATIONAL tag value to float64.

    tifffile may expose a single rational as ``(num, den)``, a flat sequence as
    ``(n0, d0, n1, d1, ...)``, or a 2-D array of shape ``(count, 2)``.  All
    three forms are handled.  Values are returned as ``num / den``.
    """

    if value is None:
        return np.empty(0, dtype=np.float64)
    arr = np.asarray(value)
    if arr.dtype == object:
        flat: list[float] = []
        for item in arr.reshape(-1):
            flat.extend(np.asarray(item, dtype=np.float64).reshape(-1).tolist())
        arr = np.asarray(flat, dtype=np.float64)
    else:
        arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 2:
        num = arr[:, 0]
        den = arr[:, 1]
    elif arr.ndim == 1 and arr.size >= 2 and arr.size % 2 == 0:
        pairs = arr.reshape(-1, 2)
        num = pairs[:, 0]
        den = pairs[:, 1]
    elif arr.ndim == 1 and arr.size == 1:
        return arr
    else:
        return arr.reshape(-1)
    out = np.divide(num, den, out=np.zeros_like(num), where=den != 0)
    return out


def _ints(value: Any) -> np.ndarray:
    if value is None:
        return np.empty(0, dtype=np.int64)
    arr = np.asarray(value)
    if arr.dtype == object:
        flat: list[int] = []
        for item in arr.reshape(-1):
            flat.extend(np.asarray(item).reshape(-1).astype(np.int64).tolist())
        return np.asarray(flat, dtype=np.int64)
    return arr.astype(np.int64).reshape(-1)


def _tag(page: tifffile.TiffPage, code: int) -> tifffile.TiffTag | None:
    try:
        return page.tags.get(code)
    except Exception:
        return None


def _tag_value(page: tifffile.TiffPage, code: int, default: Any = None) -> Any:
    tag = _tag(page, code)
    if tag is None:
        return default
    return tag.value


def _first_tag_value(pages: Iterable[tifffile.TiffPage], code: int, default: Any = None) -> Any:
    for page in pages:
        value = _tag_value(page, code)
        if value is not None:
            return value
    return default


def _matrix(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    vals = _rationals(value).reshape(-1)
    if vals.size != 9:
        return None
    return vals.reshape(3, 3).astype(np.float64)


def _vector3(value: Any, default: Sequence[float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    if value is None:
        return np.asarray(default, dtype=np.float64)
    vals = _rationals(value).reshape(-1)
    if vals.size < 3:
        return np.asarray(default, dtype=np.float64)
    return vals[:3].astype(np.float64)


def _dims3(value: Any) -> tuple[int, int, int] | None:
    if value is None:
        return None
    vals = _ints(value).reshape(-1)
    if vals.size < 3:
        return None
    return (int(vals[0]), int(vals[1]), int(vals[2]))


def _float_array(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    return arr.reshape(-1).copy()


def _cfa_pattern(page: tifffile.TiffPage) -> tuple[int, int, int, int]:
    value = _tag_value(page, _TAG_CFA_PATTERN)
    if value is None:
        return (0, 1, 1, 2)
    if isinstance(value, (bytes, bytearray)):
        arr = np.frombuffer(value, dtype=np.uint8)
    else:
        arr = _ints(value)
    arr = arr.reshape(-1)
    if arr.size < 4:
        return (0, 1, 1, 2)
    return tuple(int(v) for v in arr[:4])


def _black_level(page: tifffile.TiffPage) -> np.ndarray:
    value = _tag_value(page, _TAG_BLACK_LEVEL)
    dims = _tag_value(page, _TAG_BLACK_LEVEL_REPEAT_DIM)
    if value is None:
        return np.zeros((2, 2), dtype=np.float32)
    vals = _rationals(value).reshape(-1).astype(np.float64)
    if dims is None:
        rows, cols = 1, 1
    else:
        d = _ints(dims).reshape(-1)
        rows = int(d[0]) if d.size >= 1 else 1
        cols = int(d[1]) if d.size >= 2 else 1
    rows = max(1, rows)
    cols = max(1, cols)
    if vals.size == 1:
        return np.full((2, 2), float(vals[0]), dtype=np.float32)
    if vals.size == rows * cols:
        tiled = vals.reshape(rows, cols)
        if rows == 2 and cols == 2:
            return tiled.astype(np.float32)
        return np.tile(tiled, (2, 2))[:2, :2].astype(np.float32)
    if vals.size >= 4:
        return vals[:4].reshape(2, 2).astype(np.float32)
    return np.full((2, 2), float(vals[0]), dtype=np.float32)


def _white_level(page: tifffile.TiffPage) -> float:
    value = _tag_value(page, _TAG_WHITE_LEVEL)
    if value is None:
        return 65535.0
    vals = _rationals(value).reshape(-1)
    if vals.size == 0:
        return 65535.0
    return float(np.max(vals))


def _all_pages(tif: tifffile.TiffFile) -> list[tifffile.TiffPage]:
    """Return unique top-level and SubIFD pages, including preview series."""

    pages: list[tifffile.TiffPage] = []
    seen: set[int] = set()

    def add(page: tifffile.TiffPage) -> None:
        key = int(getattr(page, "offset", id(page)))
        if key not in seen:
            seen.add(key)
            pages.append(page)

    for page in tif.pages:
        add(page)
    for series in tif.series:
        for page in series.pages:
            add(page)
    return pages


def _find_bayer_page(pages: Sequence[tifffile.TiffPage]) -> tifffile.TiffPage:
    candidates = [
        page
        for page in pages
        if int(page.photometric) == _PHOTOMETRIC_CFA and int(page.subfiletype) == 0
    ]
    if not candidates:
        candidates = [page for page in pages if int(page.photometric) == _PHOTOMETRIC_CFA]
    if not candidates:
        raise ValueError(
            "No full-resolution CFA IFD (PhotometricInterpretation=32803, "
            "NewSubfileType=0) found in DNG"
        )
    return max(candidates, key=lambda p: int(p.shape[-1]) * int(p.shape[-2]))


def _adjust_phase(
    values: np.ndarray, top: int, left: int
) -> np.ndarray:
    """Re-index a 2x2 phase map for a crop at (top, left)."""

    arr = np.asarray(values)
    if arr.shape != (2, 2):
        arr = arr.reshape(2, 2)
    return np.roll(arr, shift=(-(top % 2), -(left % 2)), axis=(0, 1))


def _clamp_crop(
    origin: Sequence[float],
    size: Sequence[float],
    width: int,
    height: int,
) -> tuple[tuple[float, float], tuple[float, float]]:
    ox, oy = float(origin[0]), float(origin[1])
    sw, sh = float(size[0]), float(size[1])
    if not all(math.isfinite(v) for v in (ox, oy, sw, sh)) or sw <= 0 or sh <= 0:
        return (0.0, 0.0), (float(width), float(height))
    if ox < 0 or oy < 0 or ox + sw > width + 1e-6 or oy + sh > height + 1e-6:
        return (0.0, 0.0), (float(width), float(height))
    return (ox, oy), (sw, sh)


@dataclass
class DngMetadata:
    """Metadata needed to round-trip a Bayer DNG into a Linear DNG."""

    width: int
    height: int
    active_area: tuple[int, int, int, int]
    default_crop_origin: tuple[float, float]
    default_crop_size: tuple[float, float]
    cfa_pattern: tuple[int, int, int, int]
    black_level: np.ndarray
    white_level: float
    as_shot_neutral: np.ndarray
    analog_balance: np.ndarray
    orientation: int = 1
    linear_response_limit: float = 1.0
    linearization_table: np.ndarray | None = None
    color_matrix1: np.ndarray | None = None
    color_matrix2: np.ndarray | None = None
    camera_calibration1: np.ndarray | None = None
    camera_calibration2: np.ndarray | None = None
    forward_matrix1: np.ndarray | None = None
    forward_matrix2: np.ndarray | None = None
    calibration_illuminant1: int | None = None
    calibration_illuminant2: int | None = None
    baseline_exposure: float = 0.0
    baseline_noise: float = 1.0
    baseline_sharpness: float = 1.0
    noise_profile: np.ndarray | None = None
    profile_name: str | None = None
    profile_hue_sat_map_dims: tuple[int, int, int] | None = None
    profile_hue_sat_map_data1: np.ndarray | None = None
    profile_hue_sat_map_data2: np.ndarray | None = None
    profile_look_table_dims: tuple[int, int, int] | None = None
    profile_look_table_data: np.ndarray | None = None
    profile_embed_policy: int | None = None
    profile_copyright: str | None = None
    camera_calibration_sig: str | None = None
    profile_calibration_sig: str | None = None
    make: str = ""
    model: str = ""
    unique_camera_model: str = ""
    dng_lens_info: np.ndarray | None = None
    exposure_time: float | None = None
    f_number: float | None = None
    iso: int | None = None
    focal_length: float | None = None
    lens_model: str | None = None
    datetime_original: str | None = None
    raw_exif_tags: dict[str, Any] = field(default_factory=dict)

    def wb_gains(self) -> np.ndarray:
        """Normalized white-balance gains with the smallest gain set to 1.

        ``g = (1 / AsShotNeutral) / min(1 / AsShotNeutral)``.  This matches
        the project convention: green is normally exactly 1.0 and red/blue are
        greater than 1.0.
        """

        neutral = np.asarray(self.as_shot_neutral, dtype=np.float64).reshape(-1)
        if neutral.size != 3 or not np.all(np.isfinite(neutral)) or np.any(neutral <= 0):
            neutral = np.ones(3, dtype=np.float64)
        gains = 1.0 / neutral
        gains = gains / float(np.min(gains))
        return gains.astype(np.float32)


def read_bayer_dng(
    path: str | Path, clip_margin: float = 0.985
) -> tuple[np.ndarray, np.ndarray, DngMetadata]:
    """Read a full-resolution Bayer DNG.

    Returns ``(raw_norm, clip_mask_cfa, meta)`` where ``raw_norm`` is float32
    scene-referred linear Bayer data normalized by the per-site black level and
    white level, and ``clip_mask_cfa`` is a boolean array marking CFA sites at
    or above ``black + (white - black) * clip_margin``.

    Negative normalized values are clamped to zero.  This is intentional for clean
    linear radiometry: the tiny negative overshoot produced by a few sensors is not
    meaningful scene radiance and would otherwise contaminate later optical stages.
    The clip mask is computed *before* that clamp, from the un-clamped values.
    """

    path = Path(path)
    with tifffile.TiffFile(path) as tif:
        pages = _all_pages(tif)
        raw_page = _find_bayer_page(pages)
        raw = np.asarray(raw_page.asarray())
        if raw.ndim == 3 and raw.shape[-1] == 1:
            raw = raw[..., 0]
        if raw.ndim != 2:
            raise ValueError(f"CFA image has unexpected shape {raw.shape}")

        cfa_pattern = _cfa_pattern(raw_page)
        black_level = _black_level(raw_page)
        white_level = _white_level(raw_page)
        lin_table = _tag_value(raw_page, _TAG_LINEARIZATION_TABLE)
        if lin_table is None:
            lin_table = _tag_value(raw_page, 291)
        if lin_table is not None:
            table = np.asarray(lin_table).reshape(-1)
            if table.size > 1:
                clipped = np.clip(raw.astype(np.int64), 0, table.size - 1)
                raw = table[clipped]

        active_area_raw = _tag_value(raw_page, _TAG_ACTIVE_AREA)
        if active_area_raw is None:
            active_area = (0, 0, int(raw.shape[0]), int(raw.shape[1]))
        else:
            aa = _ints(active_area_raw).reshape(-1)
            active_area = (
                int(aa[0]),
                int(aa[1]),
                int(aa[2]),
                int(aa[3]),
            )
        top, left, bottom, right = active_area
        height_full, width_full = int(raw.shape[0]), int(raw.shape[1])
        top = max(0, min(top, height_full))
        left = max(0, min(left, width_full))
        bottom = max(top, min(bottom, height_full))
        right = max(left, min(right, width_full))
        cropped = (top, left, bottom, right) != (0, 0, height_full, width_full)
        if cropped:
            raw = raw[top:bottom, left:right]
            cfa_pattern = tuple(
                int(v) for v in _adjust_phase(np.asarray(cfa_pattern).reshape(2, 2), top, left).reshape(-1)
            )
            black_level = _adjust_phase(black_level, top, left).astype(np.float32)

        height, width = int(raw.shape[0]), int(raw.shape[1])
        raw_f = raw.astype(np.float32)

        black_map = np.empty((height, width), dtype=np.float32)
        black_map[0::2, 0::2] = black_level[0, 0]
        black_map[0::2, 1::2] = black_level[0, 1]
        black_map[1::2, 0::2] = black_level[1, 0]
        black_map[1::2, 1::2] = black_level[1, 1]

        span = float(white_level) - black_map
        span = np.maximum(span, 1e-6).astype(np.float32)
        clip_mask_cfa = raw_f >= (
            black_map + (float(white_level) - black_map) * float(clip_margin)
        )
        raw_norm = (raw_f - black_map) / span
        raw_norm = np.maximum(raw_norm, 0.0).astype(np.float32)

        make = str(_first_tag_value(pages, _TAG_MAKE, "") or "").strip()
        model = str(_first_tag_value(pages, _TAG_MODEL, "") or "").strip()
        unique_camera_model = str(
            _first_tag_value(pages, _TAG_UNIQUE_CAMERA_MODEL, "") or ""
        ).strip()
        if not unique_camera_model:
            unique_camera_model = " ".join(x for x in (make, model) if x) or "vintage_lens camera"

        exif_value = _first_tag_value(pages, _TAG_EXIF_IFD, None)
        exif_tags: dict[str, Any] = (
            dict(exif_value) if isinstance(exif_value, dict) else {}
        )

        orientation_value = _first_tag_value(pages, _TAG_ORIENTATION, 1)
        orientation = int(_as_float(orientation_value, 1.0)) or 1

        crop_origin_raw = _tag_value(raw_page, _TAG_DEFAULT_CROP_ORIGIN)
        crop_size_raw = _tag_value(raw_page, _TAG_DEFAULT_CROP_SIZE)
        if crop_origin_raw is None:
            crop_origin_raw = _first_tag_value(pages, _TAG_DEFAULT_CROP_ORIGIN)
        if crop_size_raw is None:
            crop_size_raw = _first_tag_value(pages, _TAG_DEFAULT_CROP_SIZE)
        crop_origin = _rationals(crop_origin_raw).reshape(-1) if crop_origin_raw is not None else np.array([0.0, 0.0])
        crop_size = _rationals(crop_size_raw).reshape(-1) if crop_size_raw is not None else np.array([float(width), float(height)])
        if crop_origin.size < 2:
            crop_origin = np.array([0.0, 0.0])
        if crop_size.size < 2:
            crop_size = np.array([float(width), float(height)])
        crop_origin_t, crop_size_t = _clamp_crop(
            crop_origin[:2], crop_size[:2], width, height
        )

        meta = DngMetadata(
            width=width,
            height=height,
            active_area=(0, 0, height, width),
            default_crop_origin=crop_origin_t,
            default_crop_size=crop_size_t,
            cfa_pattern=cfa_pattern,
            black_level=np.asarray(black_level, dtype=np.float32).reshape(2, 2).copy(),
            white_level=float(white_level),
            linear_response_limit=(
                float(_rational_scalar_or_none(_tag_value(raw_page, _TAG_LINEAR_RESPONSE_LIMIT)) or 1.0)
            ),
            linearization_table=(
                np.asarray(lin_table).reshape(-1).copy()
                if lin_table is not None
                else None
            ),
            as_shot_neutral=_vector3(
                _first_tag_value(pages, _TAG_AS_SHOT_NEUTRAL), (1.0, 1.0, 1.0)
            ),
            analog_balance=_vector3(
                _first_tag_value(pages, _TAG_ANALOG_BALANCE), (1.0, 1.0, 1.0)
            ),
            color_matrix1=_matrix(_first_tag_value(pages, _TAG_COLOR_MATRIX1)),
            color_matrix2=_matrix(_first_tag_value(pages, _TAG_COLOR_MATRIX2)),
            camera_calibration1=_matrix(
                _first_tag_value(pages, _TAG_CAMERA_CALIBRATION1)
            ),
            camera_calibration2=_matrix(
                _first_tag_value(pages, _TAG_CAMERA_CALIBRATION2)
            ),
            forward_matrix1=_matrix(_first_tag_value(pages, _TAG_FORWARD_MATRIX1)),
            forward_matrix2=_matrix(_first_tag_value(pages, _TAG_FORWARD_MATRIX2)),
            calibration_illuminant1=(
                int(_as_float(_first_tag_value(pages, _TAG_CALIBRATION_ILLUMINANT1), 0.0))
                if _first_tag_value(pages, _TAG_CALIBRATION_ILLUMINANT1) is not None
                else None
            ),
            calibration_illuminant2=(
                int(_as_float(_first_tag_value(pages, _TAG_CALIBRATION_ILLUMINANT2), 0.0))
                if _first_tag_value(pages, _TAG_CALIBRATION_ILLUMINANT2) is not None
                else None
            ),
            baseline_exposure=_rational_scalar_or_default(
                _first_tag_value(pages, _TAG_BASELINE_EXPOSURE), 0.0
            ),
            baseline_noise=_rational_scalar_or_default(
                _first_tag_value(pages, _TAG_BASELINE_NOISE), 1.0
            ),
            baseline_sharpness=_rational_scalar_or_default(
                _first_tag_value(pages, _TAG_BASELINE_SHARPNESS), 1.0
            ),
            noise_profile=_float_array(_first_tag_value(pages, _TAG_NOISE_PROFILE)),
            profile_name=(
                str(_first_tag_value(pages, _TAG_PROFILE_NAME))
                if _first_tag_value(pages, _TAG_PROFILE_NAME) is not None
                else None
            ),
            profile_hue_sat_map_dims=_dims3(
                _first_tag_value(pages, _TAG_PROFILE_HUE_SAT_MAP_DIMS)
            ),
            profile_hue_sat_map_data1=_float_array(
                _first_tag_value(pages, _TAG_PROFILE_HUE_SAT_MAP_DATA1)
            ),
            profile_hue_sat_map_data2=_float_array(
                _first_tag_value(pages, _TAG_PROFILE_HUE_SAT_MAP_DATA2)
            ),
            profile_look_table_dims=_dims3(
                _first_tag_value(pages, _TAG_PROFILE_LOOK_TABLE_DIMS)
            ),
            profile_look_table_data=_float_array(
                _first_tag_value(pages, _TAG_PROFILE_LOOK_TABLE_DATA)
            ),
            profile_embed_policy=(
                int(_as_float(_first_tag_value(pages, _TAG_PROFILE_EMBED_POLICY), 0.0))
                if _first_tag_value(pages, _TAG_PROFILE_EMBED_POLICY) is not None
                else None
            ),
            profile_copyright=(
                str(_first_tag_value(pages, _TAG_PROFILE_COPYRIGHT))
                if _first_tag_value(pages, _TAG_PROFILE_COPYRIGHT) is not None
                else None
            ),
            camera_calibration_sig=(
                str(_first_tag_value(pages, _TAG_CAMERA_CALIBRATION_SIG))
                if _first_tag_value(pages, _TAG_CAMERA_CALIBRATION_SIG) is not None
                else None
            ),
            profile_calibration_sig=(
                str(_first_tag_value(pages, _TAG_PROFILE_CALIBRATION_SIG))
                if _first_tag_value(pages, _TAG_PROFILE_CALIBRATION_SIG) is not None
                else None
            ),
            make=make,
            model=model,
            unique_camera_model=unique_camera_model,
            dng_lens_info=(
                _rationals(_first_tag_value(pages, _TAG_DNG_LENS_INFO)).reshape(-1).copy()
                if _first_tag_value(pages, _TAG_DNG_LENS_INFO) is not None
                else None
            ),
            exposure_time=_rational_scalar_or_none(
                exif_tags.get("ExposureTime", _first_tag_value(pages, _TAG_EXPOSURE_TIME))
            ),
            f_number=_rational_scalar_or_none(
                exif_tags.get("FNumber", _first_tag_value(pages, _TAG_FNUMBER))
            ),
            iso=(
                int(_as_float(exif_tags.get("ISOSpeedRatings", _first_tag_value(pages, _TAG_ISO)), 0.0))
                if exif_tags.get("ISOSpeedRatings", _first_tag_value(pages, _TAG_ISO)) is not None
                else None
            ),
            focal_length=_rational_scalar_or_none(
                exif_tags.get("FocalLength", _first_tag_value(pages, _TAG_FOCAL_LENGTH))
            ),
            lens_model=(
                str(exif_tags.get("LensModel", _first_tag_value(pages, _TAG_LENS_MODEL)))
                if exif_tags.get("LensModel", _first_tag_value(pages, _TAG_LENS_MODEL)) is not None
                else None
            ),
            datetime_original=(
                str(exif_tags.get("DateTimeOriginal", _first_tag_value(pages, _TAG_DATETIME_ORIGINAL)))
                if exif_tags.get("DateTimeOriginal", _first_tag_value(pages, _TAG_DATETIME_ORIGINAL)) is not None
                else None
            ),
            raw_exif_tags=exif_tags,
        )

    return raw_norm, np.ascontiguousarray(clip_mask_cfa), meta


def _rational_scalar_or_none(value: Any) -> float | None:
    if value is None:
        return None
    vals = _rationals(value).reshape(-1)
    if vals.size == 0:
        return None
    return float(vals[0])


def _rational_scalar_or_default(value: Any, default: float) -> float:
    scalar = _rational_scalar_or_none(value)
    return float(default) if scalar is None else float(scalar)


def _as_rational_pairs(values: Sequence[float] | np.ndarray, signed: bool = False) -> tuple[int, ...]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    out: list[int] = []
    for value in arr:
        if not math.isfinite(float(value)):
            value = 0.0
        if abs(value - round(value)) < 1e-12:
            numerator = int(round(value))
            denominator = 1
        else:
            numerator = int(round(value * 1_000_000.0))
            denominator = 1_000_000
        if not signed:
            numerator = max(0, numerator)
        out.extend((numerator, denominator))
    return tuple(out)


def _extratag(
    code: int,
    dtype: str,
    count: int,
    value: Any,
    writeonce: bool = True,
) -> tuple[int, str, int, Any, bool]:
    return (code, dtype, count, value, writeonce)


def _ascii_tag(code: int, value: str) -> tuple[int, str, int, str, bool]:
    text = str(value).replace("\x00", "")
    return _extratag(code, "s", 0, text)


def _rational_tag(
    code: int, values: Sequence[float] | np.ndarray, signed: bool = False
) -> tuple[int, str, int, tuple[int, ...], bool]:
    pairs = _as_rational_pairs(values, signed=signed)
    count = len(pairs) // 2
    return _extratag(code, "2i" if signed else "2I", count, pairs)


def _long_tag(code: int, values: Sequence[int] | np.ndarray) -> tuple[int, str, int, tuple[int, ...], bool]:
    vals = tuple(int(v) for v in np.asarray(values).reshape(-1))
    return _extratag(code, "I", len(vals), vals)


def _short_tag(code: int, values: Sequence[int] | np.ndarray) -> tuple[int, str, int, tuple[int, ...], bool]:
    vals = tuple(int(v) for v in np.asarray(values).reshape(-1))
    return _extratag(code, "H", len(vals), vals)


def _float_tag(code: int, values: Sequence[float] | np.ndarray) -> tuple[int, str, int, tuple[float, ...], bool]:
    vals = tuple(float(v) for v in np.asarray(values, dtype=np.float64).reshape(-1))
    return _extratag(code, "f", len(vals), vals)


def _double_tag(code: int, values: Sequence[float] | np.ndarray) -> tuple[int, str, int, tuple[float, ...], bool]:
    vals = tuple(float(v) for v in np.asarray(values, dtype=np.float64).reshape(-1))
    return _extratag(code, "d", len(vals), vals)


def _byte_tag(code: int, values: Sequence[int]) -> tuple[int, str, int, tuple[int, ...], bool]:
    vals = tuple(int(v) & 0xFF for v in values)
    return _extratag(code, "B", len(vals), vals)


def _root_extratags(meta: DngMetadata, baseline_exposure_out: float) -> list[tuple[int, str, int, Any, bool]]:
    tags: list[tuple[int, str, int, Any, bool]] = [
        _byte_tag(_TAG_DNG_VERSION, (1, 4, 0, 0)),
        _byte_tag(_TAG_DNG_BACKWARD_VERSION, (1, 4, 0, 0)),
    ]
    if meta.make:
        tags.append(_ascii_tag(_TAG_MAKE, meta.make))
    if meta.model:
        tags.append(_ascii_tag(_TAG_MODEL, meta.model))
    tags.append(
        _ascii_tag(
            _TAG_UNIQUE_CAMERA_MODEL,
            meta.unique_camera_model or " ".join(x for x in (meta.make, meta.model) if x) or "vintage_lens camera",
        )
    )
    tags.append(_short_tag(_TAG_ORIENTATION, (int(meta.orientation),)))
    if meta.color_matrix1 is not None:
        tags.append(_rational_tag(_TAG_COLOR_MATRIX1, meta.color_matrix1, signed=True))
    if meta.color_matrix2 is not None:
        tags.append(_rational_tag(_TAG_COLOR_MATRIX2, meta.color_matrix2, signed=True))
    if meta.camera_calibration1 is not None:
        tags.append(
            _rational_tag(_TAG_CAMERA_CALIBRATION1, meta.camera_calibration1, signed=True)
        )
    if meta.camera_calibration2 is not None:
        tags.append(
            _rational_tag(_TAG_CAMERA_CALIBRATION2, meta.camera_calibration2, signed=True)
        )
    tags.append(_rational_tag(_TAG_ANALOG_BALANCE, meta.analog_balance))
    tags.append(_rational_tag(_TAG_AS_SHOT_NEUTRAL, meta.as_shot_neutral))
    tags.append(_rational_tag(_TAG_BASELINE_EXPOSURE, (float(baseline_exposure_out),), signed=True))
    tags.append(_rational_tag(_TAG_BASELINE_NOISE, (float(meta.baseline_noise),)))
    tags.append(_rational_tag(_TAG_BASELINE_SHARPNESS, (float(meta.baseline_sharpness),)))
    if meta.calibration_illuminant1 is not None:
        tags.append(_short_tag(_TAG_CALIBRATION_ILLUMINANT1, (int(meta.calibration_illuminant1),)))
    if meta.calibration_illuminant2 is not None:
        tags.append(_short_tag(_TAG_CALIBRATION_ILLUMINANT2, (int(meta.calibration_illuminant2),)))
    if meta.forward_matrix1 is not None:
        tags.append(_rational_tag(_TAG_FORWARD_MATRIX1, meta.forward_matrix1, signed=True))
    if meta.forward_matrix2 is not None:
        tags.append(_rational_tag(_TAG_FORWARD_MATRIX2, meta.forward_matrix2, signed=True))
    if meta.profile_name:
        tags.append(_ascii_tag(_TAG_PROFILE_NAME, meta.profile_name))
    if meta.profile_hue_sat_map_dims is not None:
        tags.append(_long_tag(_TAG_PROFILE_HUE_SAT_MAP_DIMS, meta.profile_hue_sat_map_dims))
    if meta.profile_hue_sat_map_data1 is not None:
        tags.append(_float_tag(_TAG_PROFILE_HUE_SAT_MAP_DATA1, meta.profile_hue_sat_map_data1))
    if meta.profile_hue_sat_map_data2 is not None:
        tags.append(_float_tag(_TAG_PROFILE_HUE_SAT_MAP_DATA2, meta.profile_hue_sat_map_data2))
    if meta.profile_look_table_dims is not None:
        tags.append(_long_tag(_TAG_PROFILE_LOOK_TABLE_DIMS, meta.profile_look_table_dims))
    if meta.profile_look_table_data is not None:
        tags.append(_float_tag(_TAG_PROFILE_LOOK_TABLE_DATA, meta.profile_look_table_data))
    if meta.profile_embed_policy is not None:
        tags.append(_long_tag(_TAG_PROFILE_EMBED_POLICY, (int(meta.profile_embed_policy),)))
    if meta.profile_copyright:
        tags.append(_ascii_tag(_TAG_PROFILE_COPYRIGHT, meta.profile_copyright))
    if meta.camera_calibration_sig:
        tags.append(_ascii_tag(_TAG_CAMERA_CALIBRATION_SIG, meta.camera_calibration_sig))
    if meta.profile_calibration_sig:
        tags.append(_ascii_tag(_TAG_PROFILE_CALIBRATION_SIG, meta.profile_calibration_sig))
    if meta.noise_profile is not None:
        tags.append(_double_tag(_TAG_NOISE_PROFILE, meta.noise_profile))
    if meta.dng_lens_info is not None:
        tags.append(_rational_tag(_TAG_DNG_LENS_INFO, meta.dng_lens_info))
    if meta.exposure_time is not None:
        tags.append(_rational_tag(_TAG_EXPOSURE_TIME, (float(meta.exposure_time),)))
    if meta.f_number is not None:
        tags.append(_rational_tag(_TAG_FNUMBER, (float(meta.f_number),)))
    if meta.iso is not None:
        tags.append(_short_tag(_TAG_ISO, (int(meta.iso),)))
    if meta.focal_length is not None:
        tags.append(_rational_tag(_TAG_FOCAL_LENGTH, (float(meta.focal_length),)))
    if meta.lens_model:
        tags.append(_ascii_tag(_TAG_LENS_MODEL, meta.lens_model))
    if meta.datetime_original:
        tags.append(_ascii_tag(_TAG_DATETIME_ORIGINAL, meta.datetime_original))
    return tags


def _sub_extratags(
    width: int,
    height: int,
    meta: DngMetadata,
    output_format: str,
) -> list[tuple[int, str, int, Any, bool]]:
    origin, size = _clamp_crop(
        meta.default_crop_origin, meta.default_crop_size, width, height
    )
    if output_format == "uint16":
        white = _long_tag(_TAG_WHITE_LEVEL, (65535, 65535, 65535))
    else:
        # DNG SDK accepts SHORT or LONG for WhiteLevel.  For float32
        # LinearRaw, LONG 1 is the cleanest representation of 1.0 and avoids
        # non-standard RATIONAL warnings from exiftool.
        white = _long_tag(_TAG_WHITE_LEVEL, (1, 1, 1))
    return [
        _short_tag(_TAG_BLACK_LEVEL_REPEAT_DIM, (1, 1)),
        _rational_tag(_TAG_BLACK_LEVEL, (0.0, 0.0, 0.0)),
        white,
        _rational_tag(_TAG_LINEAR_RESPONSE_LIMIT, (1.0,)),
        _long_tag(_TAG_ACTIVE_AREA, (0, 0, int(height), int(width))),
        _rational_tag(_TAG_DEFAULT_CROP_ORIGIN, origin),
        _rational_tag(_TAG_DEFAULT_CROP_SIZE, size),
    ]


def _make_preview(rgb_cam: np.ndarray, meta: DngMetadata) -> np.ndarray:
    """Render an 8-bit sRGB preview from camera-native linear RGB.

    The full-resolution image is downsampled *before* any colour math so the
    preview path never allocates full-resolution float64 intermediates.  Preview
    brightness uses the scene-linear exposure implied by ``BaselineExposure``
    (``2 ** baseline_exposure``); it deliberately does not divide by the uint16
    headroom scale.
    """

    height, width = int(rgb_cam.shape[0]), int(rgb_cam.shape[1])
    step = max(1, int(math.ceil(max(height, width) / 1024.0)))
    small = np.asarray(rgb_cam[::step, ::step], dtype=np.float32)
    if max(small.shape[0], small.shape[1]) > 1024:
        # Defensive fallback for unusual non-finite shapes.
        small = np.ascontiguousarray(small[:1024, :1024])

    exposure = float(2.0 ** float(meta.baseline_exposure))
    if not math.isfinite(exposure) or exposure <= 0.0:
        exposure = 1.0
    data = np.nan_to_num(
        small * np.float32(exposure), nan=0.0, posinf=1.0, neginf=0.0
    )
    data = np.maximum(data, 0.0)

    gains = meta.wb_gains().astype(np.float32)
    wb = data * gains[None, None, :]

    cm = meta.color_matrix2 if meta.color_matrix2 is not None else meta.color_matrix1
    forward = (
        meta.forward_matrix2
        if meta.forward_matrix2 is not None
        else meta.forward_matrix1
    )
    if forward is not None:
        try:
            fwd = np.asarray(forward, dtype=np.float32).reshape(3, 3)
            xyz = wb @ fwd.T
            rgb_lin = xyz @ _XYZ_TO_SRGB.astype(np.float32).T
        except (ValueError, np.linalg.LinAlgError):
            rgb_lin = wb
    elif cm is not None:
        try:
            inv_cm = np.linalg.inv(np.asarray(cm, dtype=np.float32))
            xyz = wb @ inv_cm.T
            rgb_lin = xyz @ _XYZ_TO_SRGB.astype(np.float32).T
        except np.linalg.LinAlgError:
            rgb_lin = wb
    else:
        rgb_lin = wb

    rgb_lin = np.nan_to_num(rgb_lin, nan=0.0, posinf=1.0, neginf=0.0)
    rgb_lin = np.clip(rgb_lin, 0.0, 1.0)

    srgb = np.where(
        rgb_lin <= np.float32(0.0031308),
        np.float32(12.92) * rgb_lin,
        np.float32(1.055)
        * np.power(np.maximum(rgb_lin, 0.0), np.float32(1.0 / 2.4))
        - np.float32(0.055),
    )
    preview = np.clip(srgb, 0.0, 1.0)
    preview_u8 = np.rint(preview * np.float32(255.0)).astype(np.uint8)
    return np.ascontiguousarray(preview_u8)


def write_linear_dng(
    path: str | Path,
    rgb_cam: np.ndarray,
    meta: DngMetadata,
    output_format: str = "uint16",
    compression: str = "deflate",
    headroom_scale: float | None = None,
    generate_preview: bool = True,
) -> dict[str, Any]:
    """Write a standard two-IFD Adobe Linear DNG.

    ``rgb_cam`` must be ``(H, W, 3)`` float32 in camera-native linear space
    (i.e. already divided back by :meth:`DngMetadata.wb_gains`).  The writer
    scales all channels by one headroom factor ``S`` for ``uint16`` output so
    recovered highlights do not re-clip, and compensates ``BaselineExposure`` by
    ``log2(S)``.  ``float32`` output is scene-referred and defaults to
    ``S = 1`` and unchanged ``BaselineExposure``.

    Returns a summary dict with the actual headroom scale and file size.
    """

    path = Path(path)
    rgb_cam = np.asarray(rgb_cam)
    if rgb_cam.ndim != 3 or rgb_cam.shape[2] != 3:
        raise ValueError(f"rgb_cam must have shape (H, W, 3), got {rgb_cam.shape}")
    rgb_cam = rgb_cam.astype(np.float32, copy=False)
    rgb_cam = np.nan_to_num(rgb_cam, nan=0.0, posinf=0.0, neginf=0.0)
    height, width = int(rgb_cam.shape[0]), int(rgb_cam.shape[1])
    if height < 2 or width < 2:
        raise ValueError("Linear DNG image must be at least 2x2")
    if output_format not in ("uint16", "float32"):
        raise ValueError("output_format must be 'uint16' or 'float32'")
    if compression not in ("deflate", None, "none", "uncompressed"):
        raise ValueError("compression must be 'deflate' or None")

    gains = meta.wb_gains()
    if output_format == "uint16":
        if headroom_scale is None:
            sample = rgb_cam[::4, ::4]
            p = float(np.percentile(sample, 99.995)) if sample.size else 1.0
            if not math.isfinite(p):
                p = 1.0
            scale = max(1.0, float(np.max(gains)), p)
            scale = min(16.0, scale)
        else:
            scale = float(headroom_scale)
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError("headroom_scale must be finite and > 0")
        scaled = rgb_cam * np.float32(1.0 / scale)
        np.clip(scaled, np.float32(0.0), np.float32(1.0), out=scaled)
        np.rint(scaled * np.float32(65535.0), out=scaled)
        out_data = scaled.astype(np.uint16)
        baseline_exposure_out = float(meta.baseline_exposure) + math.log2(scale)
    else:
        scale = 1.0 if headroom_scale is None else float(headroom_scale)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("headroom_scale must be finite and > 0")
        if scale == 1.0:
            out_data = np.maximum(rgb_cam, np.float32(0.0)).astype(
                np.float32, copy=False
            )
        else:
            out_data = rgb_cam * np.float32(1.0 / scale)
            np.maximum(out_data, np.float32(0.0), out=out_data)
        baseline_exposure_out = float(meta.baseline_exposure)
        if headroom_scale is not None:
            baseline_exposure_out += math.log2(scale)

    preview = (
        _make_preview(rgb_cam, meta)
        if generate_preview
        else np.zeros((min(64, height), min(64, width), 3), dtype=np.uint8)
    )

    root_tags = _root_extratags(meta, baseline_exposure_out)
    sub_tags = _sub_extratags(width, height, meta, output_format)
    compression_name = "adobe_deflate" if compression == "deflate" else None

    path.parent.mkdir(parents=True, exist_ok=True)
    with tifffile.TiffWriter(path, bigtiff=False) as tif:
        tif.write(
            preview,
            photometric="rgb",
            subfiletype=1,
            extratags=root_tags,
            subifds=1,
            software="vintage_lens",
            metadata=None,
        )
        tif.write(
            out_data,
            photometric=_PHOTOMETRIC_LINEAR_RAW,
            subfiletype=0,
            planarconfig=1,
            tile=(256, 256),
            compression=compression_name,
            extratags=sub_tags,
            metadata=None,
        )

    return {
        "headroom_scale": float(scale),
        "baseline_exposure_out": float(baseline_exposure_out),
        "output_format": output_format,
        "shape": (height, width, 3),
        "file_size_bytes": int(path.stat().st_size),
    }
