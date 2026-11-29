# AGENTS.md — Sim-PointShoot-Cam (`vintage_lens`)

## 1. Project Mission

Build a GPU-accelerated (**CuPy**) Python prototype (`vintage_lens`) that simulates vintage point-and-shoot and classic camera **lens optical defects** in **scene-referred linear RAW space**:
- **Input**: Adobe Bayer DNG (including 61 MP `9570 × 6376` Sony ILCE-7RM5 lossless-JPEG DNGs in `Samples/`).
- **Processing**: Modern linear debayer (CuPy GPU RCD) → WB-domain highlight recovery → pluggable light source inference from overexposed regions → composable, centrally-symmetric, spatially-varying, large-radius optical defect pipeline (veiling glare, spherical aberration halo, field curvature, astigmatism, coma, lateral/longitudinal chromatic aberration, diffraction starburst, micro-scatter corona, simultaneous multi-path chromatic ghosts, off-axis arc/crescent flares, cover-glass halo, vignetting).
- **Output**: Adobe DNG 1.7.1 spec-compliant **Linear DNG** (`PhotometricInterpretation = 34892`, debayered 3-channel RGB, zero highlight color cast in ACR/Lightroom/darktable) + optional diagnostic preview PNGs.

## 2. Role & Delegation Rules

- **Architect / Supervisor (Antigravity)**: Owns architecture, planning, `AGENTS.md`, task specification, code review, independent verification, and accept/reject decisions.
- **Implementation Worker (`dsh` / DeepSeek Harness)**: Implements assigned Work Packages, writes clean modular Python/CuPy code and unit tests, and runs self-checks before reporting back.
- Do **not** modify read-only assets under `Samples/`, `docs/references/`, or `third_party/dng_sdk/`.

## 3. Environment & Toolchain Rules (CRITICAL)

- **OS / Shell**: Windows, PowerShell.
- **Python Interpreter**: ALWAYS invoke `test311` directly:
  ```powershell
  & 'E:\anaconda3\envs\test311\python.exe' ...
  ```
  - **NEVER** use `conda run -n test311` (base `miniconda3` currently fails with `urllib3`/`brotli` error).
  - **NEVER** use bare `python` on PATH (hits `miniconda3` base without `test311` packages).
- **Available Packages in `test311`**: `cupy 13.6.0` (CUDA 12.9, RTX 5060 Ti), `numpy 2.1.2`, `scipy 1.17.1`, `tifffile 2026.3.3`, `imagecodecs`, `opencv-python`, `pillow`, `torch 2.8.0+cu129`, `PyYAML`, `pydantic`.
  - Note: `pytest` is NOT installed — write all tests using Python's standard **`unittest`** (`& 'E:\anaconda3\envs\test311\python.exe' -m unittest discover -s tests -v`).
  - Note: `rawpy` is NOT installed — decode Bayer DNGs with `tifffile` (+ `imagecodecs`) and demosaic with our CuPy GPU RCD implementation (keeping a pluggable backend interface).
- **Available CLI Tools**: `exiftool.exe`, `dcraw.exe`, `Adobe DNG Converter.exe` (`C:\Program Files\Adobe\Adobe DNG Converter\`).

## 4. Hard Hardware & Memory Invariants (≤ 12 GB VRAM)

- **Hard VRAM Ceiling**: **≤ 12 GB VRAM** on 61 MP (`9570 × 6376`) inputs; target **≤ 4–5 GB peak VRAM**.
- **Mandatory CuPy Memory Hygiene**:
  - One 61 MP `float32` RGB image = **0.73 GB**; one single-channel plane = **0.244 GB**.
  - **NEVER** allocate full-resolution padded `complex64` RGB 3-channel FFTs simultaneously!
  - Use **tile-based / channel-by-channel RFFT** for near-field kernels and **multi-scale downsampled pyramid RFFT** (1/2, 1/4, 1/8 res) for large-radius veiling glare / ghost / flare kernels.
  - Explicitly `del` intermediate GPU arrays and call `cp.get_default_memory_pool().free_all_blocks()` at stage boundaries.
  - Track peak VRAM per stage using `vintage_lens.utils.vram.VramTracker`.

## 5. RAW Color, Highlight Recovery & Linear DNG 1.7.1 Invariants

1. **Zero Magenta/Pink Highlight & Halo Cast**:
   - In camera-native RAW space (`AsShotNeutral ≈ [0.43, 1.0, 0.50]`), Green saturates ~2.3× earlier than Red and ~2.0× earlier than Blue.
   - **NEVER** blur, add glare, or write unrecovered partial-clipped highlights directly in camera-native space — blurred clipped white `(1, 1, 1)` drops below `WhiteLevel`, escapes ACR's clip detector, and turns bright magenta after white balance!
   - Always transform demosaiced linear camera RGB into **White-Balanced Scene-Linear RGB** ($I_{\text{wb}} = I_{\text{cam}} \odot g$, with $g = (1/\text{AsShotNeutral}) / \min(1/\text{AsShotNeutral})$), run **WB-domain highlight recovery**, execute all optical filters in $I_{\text{wb}}$, then convert back via $I_{\text{cam, out}} = I_{\text{wb, out}} / g$.
2. **Headroom Preservation in Linear DNG Output**:
   - **Default `uint16` Linear DNG**: scale $I_{\text{cam, out}}$ uniformly by headroom factor $S \ge \max(g)$ so recovered highlights and optical glare do **not** re-clip any single channel, write `BlackLevel = (0, 0, 0)`, `WhiteLevel = (65535, 65535, 65535)`, `LinearResponseLimit = 1.0`, and compensate `BaselineExposure_out = BaselineExposure_in + log2(S)`.
   - **Optional `float32` Linear DNG**: `SampleFormat = 3`, `BitsPerSample = (32, 32, 32)`, `WhiteLevel = (1.0, 1.0, 1.0)`, `BaselineExposure` unchanged.
3. **DNG 1.7.1 Tag Contract** (reference: `third_party/dng_sdk/DNG_Spec_1_7_1_0.pdf` and `third_party/dng_sdk/dng_sdk/source/`):
   - Full-res IFD: `NewSubfileType = 0`, `PhotometricInterpretation = 34892` (`LinearRaw`), `SamplesPerPixel = 3`, `PlanarConfiguration = 1`.
   - Preserve camera color/profile tags (`ColorMatrix1/2`, `CameraCalibration1/2`, `AnalogBalance`, `AsShotNeutral`, `CalibrationIlluminant1/2`, `ForwardMatrix1/2`, `ProfileHueSatMap*`, `ProfileLookTable*`, `ProfileName`, `Make`, `Model`, `UniqueCameraModel`, `Orientation`, `NoiseProfile`, EXIF exposure/lens metadata).
   - Strip Bayer-only tags (`CFARepeatPatternDim`, `CFAPattern2`, `CFAPlaneColor`, `CFALayout`, `LinearizationTable`, Bayer `OpcodeList1/2`).
   - Write an sRGB 8-bit preview thumbnail in IFD0 (`NewSubfileType = 1`) with the full-res Linear Raw image in `SubIFDs[0]` (matching standard Adobe DNG layout).

## 6. Optical Physics & Architecture Invariants

- Reference literature lives in `docs/references/explore-vintage-halo/` (especially `H01-lens-glare/`, `H07-tone-glow/003,004,006,007`, `H08-measurement/`).
- **Central / Rotational Symmetry**: Every field-dependent lens defect (field curvature, astigmatism, coma, LaCA, ghosts, arc flares, vignetting) must be strictly centrally symmetric around the optical center $\mathbf{c} = (c_x, c_y)$ (rotating a source around $\mathbf{c}$ produces the identically rotated optical response).
- **Non-Uniform & Multi-Type Co-occurrence**: Filters must support non-uniform internal profiles (SA bright rings, asymmetric coma fans, FrFT-ringed aperture polygons, chromatic coating fringes, micro-scatter streaks) and allow multiple glare, halo, ghost, and flare types to co-occur simultaneously.
- **Pluggable Light Source Estimator**: Keep `BaseLightSourceEstimator` cleanly decoupled from the optical engine so alternative estimators (heuristics, ML, manual overrides) can be swapped without modifying optical modules.
- **No NaN/Inf, Non-Negative Linear Radiance**: All optical outputs must be finite and $\ge 0$.

## 7. Repository Layout

- `src/vintage_lens/` — main Python package (`PYTHONPATH=src`)
  - `config.py`, `dng_io.py`, `demosaic.py`, `highlight_recovery.py`, `light_source.py`, `viz.py`, `cli.py`
  - `optics/` — `coords.py`, `aberrations.py`, `glare_halo.py`, `ghosts_flares.py`, `vignetting.py`, `presets.py`, `pipeline.py`
  - `utils/` — `vram.py`, `fft_utils.py`
- `tests/` — `unittest` suites covering DNG I/O, demosaic, highlight recovery, light source inference, optical physics/symmetry, and 61 MP end-to-end tests
- `Samples/` — 7 read-only Sony Bayer DNG test samples
- `docs/references/explore-vintage-halo/` — read-only lens/halo research notes
- `third_party/dng_sdk/` — read-only Adobe DNG SDK 1.7.1 source & specification PDFs
- `outputs/` — generated Linear DNGs and diagnostic previews (gitignored)
