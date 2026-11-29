# 006 — 衍射 PSF（艾里斑）与离焦：点高光周围的环

| Field | Value |
|---|---|
| ID | `H01-lens-glare/006` |
| Title | Physics of Light and Optics（第 10 章 Diffraction、第 11 章 Diffraction Applications） |
| Author / Inventor | Justin Peatross, Michael Ware（Brigham Young University） |
| Assignee | —（开放教科书，CC 授权） |
| Year | 2011c edition（2012-11-14 印刷） |
| Type | book（开放教材） |
| Venue | BYU Department of Physics and Astronomy |
| Identifier | 无 DOI；ISBN 无（免费 PDF） |
| URL | https://optics.byu.edu/docs/opticsbook.pdf |
| Local copy | `_cache/H01-lens-glare-006-peatross-optics-diffraction.pdf` |
| Access | open |
| Era covered | 教科书（1810s-2000s 的经典结果） |
| Halo mechanism | lens glare |

**一句话结论**: 圆孔 PSF 是艾里斑：第一暗环 1.22λN（f/2 约 1.3 µm），环峰 1.75/0.42/0.17%，符号是亮心同心亮环。

## 这篇文献讲的是什么（与光晕相关的部分）

这是 BYU 的开放光学教材。第 10 章讲衍射积分与菲涅耳/夫琅禾费近似，第 11 章 11.2 节 "Resolution of a Telescope" 给出**圆孔 + 透镜的焦面强度分布**（式 11.16）、艾里斑、第一暗环与瑞利判据（式 11.17–11.18），并明确说"恒星的衍射环会把行星的暗弱信号完全淹没"。与光晕相关的是 11.2 节整节，以及 10.1 节关于"衍射图样随离孔径距离演化"的论述（离焦即此机制）。

## 光晕机制

**焦面（合焦）**：半径 `a=D/2` 的圆孔被平面波照明，透镜把远场衍射图样搬到焦面：

```
I(θ) = I0 · [ 2·J₁(α) / α ]² ,   α ≡ k·D·θ/2 = π·D·θ/λ
```

- `α=0` 时 `2J₁(α)/α → 1`，中心最亮；
- `J₁` 的第一个零点在 `α = 1.22` → `θ_min = 1.22 λ/D`；
- 后续零点在 `α = 2.233、3.238、4.241…`，环间距趋于 `Δα = π`，即像面上环间距趋于 `λN`（`N=f/#`）；
- 环峰按 `α⁻³` 衰减（`J₁` 的渐近行为），所以第一环之后迅速变暗。

**离焦**：把点光源移到焦前/焦后 `z`，孔径不再被"傅里叶变换"而是被"菲涅耳衍射"：

```
N_F = a² / (λ·z)      （菲涅耳数）
```

- `N_F ≫ 1`（大离焦）：几何光学成立，弥散圆近似**均匀盘**，边缘因菲涅耳衍射出现**亮边**（一阶近似即"亮环"）；
- `N_F ~ 1`：盘内出现**同心菲涅耳环**，环数 ≈ `N_F`；
- `N_F ≪ 1`：进入夫琅禾费区，回到艾里斑。
- 弥散圆直径（薄透镜、物距 s）：`c = f² / [N·(s−f)]`，背景 `s→∞` 时 `c → f/N`（即孔径直径）。

## 量化

| 参数 | 值 | 含义 |
|---|---|---|
| 第一暗环 | `α = 1.22`，`θ = 1.22 λ/D` | 艾里半径；像面 `r = 1.22 λ N` |
| 后续暗环 | `α = 2.233, 3.238, 4.241 …` | 环间距 → `λN` |
| 环峰强度（相对主峰） | **1.75% / 0.42% / 0.17%**（第 1/2/3 环） | 由 `[2J₁(α)/α]²` 计算；`α⁻³` 衰减 |
| 主瓣能量占比 | ≈**83.8%** | 艾里斑中央瓣占总通量 |
| 主瓣 FWHM | `≈1.03 λN` | 半高全宽（强度） |
| 瑞利判据 | `θ_min = 1.22 λ/D` | 两点刚可分辨 |
| 菲涅耳数 | `N_F = a²/(λ z)` | 离焦程度的无量纲量；`N_F~1` 出环 |
| 弥散圆直径 | `c = f²/[N(s−f)]`，`s→∞` 时 `c=f/N` | 几何离焦盘；`N` 为 F 数 |
| 例（50 mm f/2，λ=550 nm） | `r_Airy = 1.22·0.55 µm·2 ≈ 1.3 µm` | 远小于 6 µm 像素 → 现代相机合焦时看不到艾里环 |
| 例（50 mm f/16，λ=550 nm） | `r_Airy ≈ 10.7 µm` | 与像素同量级 → 小光圈才看得到环 |

## 画面符号

| 维度 | 描述 |
|---|---|
| 亮环 / 暗环 | **亮心 + 同心亮环**（环间是暗环）；离焦盘则是**亮边圆盘**（边缘亮环） |
| 单色 / 彩色 | 单色强度分布；白光下不同 λ 的环半径不同 → 高光带**彩色边**（内紫外红或内红外蓝，取决于校正） |
| 各向同性 / 方向性 | 圆孔 → 各向同性同心环；叶片多边形 → 与叶片数同阶的星芒/多边形环 |
| 尺度 | `r = 1.22 λ N`：f/2 约 1.3 µm，f/16 约 10.7 µm；离焦盘 `c=f/N` 可达数十 µm 到 mm |
| 强度 | 第一环 1.75%，第二环 0.42%，第三环 0.17%；离焦亮边可比盘心亮 |

## 原文引文

> "The intensity pattern described by (11.16) contains the factor 2J₁(α)/α (which we call the jinc²) … The first zero crossing (after the origin) occurs at 1.22."（Section 11.2）

> "The angle that corresponds to this separation of diffraction patterns is found by setting the argument of (11.16) equal to 1.22, the location of the first zero: kD/2f = 1.22 … θmin = 1.22 λ/D"（式 11.17–11.18）

> "This pattern is sometimes called an Airy pattern after Sir George Biddell Airy … the intensity quickly drops at larger radii."（Section 11.2）

> "The diffraction rings in the star's diffraction pattern completely swamp the faint signal from the planet."（Example 11.1）

> "The diffraction pattern can evolve in complicated ways as the distance from an aperture increases."（Section 10 引言）

## 如何复现

1. 合焦 PSF：光瞳网格 ≥1024²，`P=1 (ρ≤1)`；`PSF = |FFT(P)|²`；归一化到峰值。半径用 `r = 1.22 λ N` 换算（`λ` 用 550 nm，`N=f/D`）。
2. 环强度：直接取径向剖面在 `α=1.22, 2.233, 3.238` 附近的局部极大，应得 1.75%、0.42%、0.17%（可用 `scipy.special.j1` 验证）。
3. 离焦：把 `P` 乘以二次相位 `exp(iπ ρ² N_F)`，`N_F = a²/(λ z)`；`N_F` 从 0.5 扫到 20，可看到"环 → 均匀盘 + 亮边"的过渡。
4. 弥散圆：`c = f²/[N(s−f)]`；按 `c` 生成圆盘核，再叠加第 3 步的菲涅耳边缘亮环（环宽 ~`√(λz)`）。
5. 管线位置：镜头 PSF 的衍射分量；在数字管线里它排在几何 PSF（像差/离焦）之后、传感器采样之前。

## Caveats

- 教材的离焦部分讲的是**菲涅耳衍射积分**，没有给出"弥散圆 + 亮边"的工程公式；本笔记的 `c=f²/[N(s−f)]` 是标准薄透镜几何，属推断。
- 1.75%/0.42%/0.17% 与 83.8% 是艾里斑的解析结果，教材只给"intensity quickly drops"，数值由 `[2J₁(α)/α]²` 计算得到。
- 对 35 mm 相机，f/2 的艾里半径只有 ~1.3 µm，远小于像素间距，所以**合焦高光周围的可见环主要不是衍射，而是球差/彗差/离焦/镀膜鬼像**；衍射环只在小光圈、小画幅（8 mm/16 mm 电影、2/3" CCTV）或显微/天文下才主导。
- 教材假设圆孔、单色、标量衍射；真实光圈的叶片多边形、镀膜相位与偏振会改变环的形状与强度。
- 菲涅耳数很大时几何光学成立，但"亮边"的宽度与亮度仍需衍射积分，不能用纯几何射线追踪得到。
