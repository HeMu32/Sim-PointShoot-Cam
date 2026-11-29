# 005 — 切趾（apodization）：压掉艾里环、收窄主瓣

| Field | Value |
|---|---|
| ID | `H01-lens-glare/005` |
| Title | Apodization pupils: design and performance（综述） |
| Author / Inventor | A. N. K. Reddy, M. Hashemi |
| Assignee | Samara National Research University / Fasa University |
| Year | 2019 |
| Type | conference（IOP Conf. Series 1096, 012140） |
| Venue | IV International Conference on Information Technology and Nanotechnology |
| Identifier | DOI 10.1088/1742-6596/1096/1/012140 |
| URL | https://iopscience.iop.org/article/10.1088/1742-6596/1096/1/012140/pdf |
| Local copy | `_cache/H01-lens-glare-005-apodization-pupils-review.pdf` |
| Access | open（CC-BY 3.0） |
| Era covered | 1950s-2010s（综述引文跨 1950s–2018） |
| Halo mechanism | lens glare |

**一句话结论**: 切趾把光瞳硬边抹平，旁瓣电平 SLL 从 0.15 降到 0.03（20%），代价是主瓣变宽，符号是点高光周围的亮环被压暗。

## 这篇文献讲的是什么（与光晕相关的部分）

这是一篇**切趾光瞳的综述**：把光瞳分成 slit（1D）、circular（2D）、complex（振幅+相位）三类，逐类给出 PSF 的变化。与光晕直接相关的是 Section 1–2：Figure 1 明说"消除旁瓣/振铃、锐化中央斑"就是 apodization；Section 2 给出圆光瞳加振幅切趾后 SLL 与 FWHM 的定量变化。它解释了**"高光周围那一圈亮环"为什么可以被光阑形状与透射分布压掉**。

## 光晕机制

艾里斑的环来自**圆形光瞳的硬边**：孔径函数的傅里叶变换是 `2J₁(v)/v`，其旁瓣按 `v⁻³` 衰减，第一环峰值约为峰值的 **1.75%**，第二环 0.4%，第三环 0.2%……这些环就是"点光源周围的同心亮环"。

切趾就是**把光瞳透射率从"0/1 阶跃"改成"边缘平滑降到 0"**：
- 振幅切趾：`P(ρ) = 1 - (ρ/a)^2`（抛物线）或 `exp(-ρ²)`（高斯）；
- 相位切趾（anti-phase apodization）：在光瞳边缘加半波相位环，使边缘衍射与中心反相相消；
- 复切趾：振幅+相位同时设计，用参数 `b`（半圆环宽度）控制不对称性。

数学上，PSF = |FT{P(ρ)}|²。边缘越平滑，FT 的高频分量越弱 → 旁瓣越低、主瓣越宽。这是一条**守恒关系**：环的能量被搬回主瓣，不是凭空消失。

## 量化

| 参数 | 值 | 含义 |
|---|---|---|
| 未切趾旁瓣电平 SLL | 0.15（归一化强度） | 圆光瞳艾里斑第一环附近 |
| 切趾后 SLL | **0.03**，即初值的 **20%** | 抛物线振幅切趾，n=1 |
| 轴向 SLL | 0.32 → **0.2** | 轴向（沿光轴）旁瓣 |
| 远离透镜的轴向 SLL | 完全消失（totally faded away） | 长尾被压掉 |
| 主瓣 FWHM | 小于未切趾情形 | 代价：分辨率下降 |
| 两点分辨极限 | 分离 Z₀=4.0 > 瑞利判据 **3.83** | 归一化到 λf/D 的两点间隔 |
| 抗相位参数 b | 0 / 0.094 / 0.4 / 0.6 | b=0 纯振幅切趾；b=0.6 强不对称 |
| 离焦面 | Yd = 0（焦面）/ Yd = 2（离焦面） | 切趾在离焦面上仍有效 |
| 多项式阶数 n | n=1, 3, 4 → ∞ | n 越大调制越弱，n→∞ 回到未切趾 |

## 画面符号

| 维度 | 描述 |
|---|---|
| 亮环 / 暗环 | **压掉亮环**：同心亮环变暗、变少；主瓣略微变亮/变宽 |
| 单色 / 彩色 | 单色（强度分布）；对彩色高光，三通道环半径按 λ 缩放，故切趾后彩色边也减弱 |
| 各向同性 / 方向性 | 圆对称切趾各向同性；`b≠0` 的复切趾**单侧**压旁瓣、另一侧抬高（不对称） |
| 尺度 | 环半径按 `1.22 λ N`（N 为 F 数）缩放；切趾后第一环可降 5 倍以上 |
| 强度 | 第一环 1.75% → 可压到 0.3% 量级（SLL 0.15→0.03） |

## 原文引文

> "elimination of the sidelobes or ringing effect and sharpening of the central peak or central spot is known as apodization."（Section 1）

> "For b = 0, the pupil function is only subjected to the amplitude apodization. In this case, the sidelobes are suppressed on both sides of the PSF. The FWHM of the resulting PSF is obtained less than that of the unapodized one."（Section 2）

> "SLL reduces from 0.15 to 0.03, which reaches 20% of its initial value, and in the axial direction toward the lens, SLL decays from 0.32 to 0.2 and away from the lens, SLL is totally faded away."（Section 3，引 [57]）

> "the intensity distribution for a separation Z0 = 4.0, which is absolutely greater than that of the incoherent Rayleigh limit (3.83)"（Section 3）

## 如何复现

1. 光瞳采样：半径归一化 `ρ∈[0,1]`，网格 ≥512×512（否则数值衍射自己会产生假环）。
2. 未切趾：`P=1 (ρ≤1)`，`P=0` 其余；FFT 后取 `|·|²`，得艾里斑（第一环 ≈1.75%）。
3. 抛物线振幅切趾：`P(ρ)=1-ρ²`；高斯切趾：`P(ρ)=exp(-(ρ/σ)²)`，`σ≈0.5–0.7`；相位切趾：`P(ρ)=exp(iπ)` 于 `ρ∈[b,1]`（半波环）。
4. 复切趾：`P(ρ)=[1-ρ²]·exp(iπ·H(ρ-b))`，`b=0.094` 为最优抗相位宽度；`b=0.6` 得强不对称。
5. 度量：主瓣 FWHM（像素）、第一环峰值/主峰（%）、SLL = 第一旁瓣/主峰。
6. 管线位置：镜头光阑/光瞳环节；在渲染里等价于把"硬边圆盘核"换成"边缘渐变的圆盘核"再做衍射 FFT。

## Caveats

- 综述的 SLL 0.15→0.03 出自其对金属透镜（metalens）的引用 [57]，不是传统玻璃镜头的实测值；玻璃镜头的振幅切趾效果类似但数值不同。
- 论文不给"第一环 1.75%"这个经典艾里数值；本笔记的 1.75%/0.4% 是标准艾里斑的解析结果，用来对齐量级。
- 切趾必然**加宽主瓣**（分辨率下降），所以老镜头若为了"锐"而全开光圈，厂商并不会用强切趾；真正的切趾镜头（如 Minolta/Sony 的 STF、Fujifilm 的 APD）是为 bokeh 而非为压环。
- 相位切趾（半波环）对波长敏感，宽带白光下会部分失效；本文的复切趾多在单色或窄带下讨论。
- "远离透镜 SLL 完全消失"是数值结果，实验上受限于光瞳边缘的制造误差与杂散光，实际压不到零。
