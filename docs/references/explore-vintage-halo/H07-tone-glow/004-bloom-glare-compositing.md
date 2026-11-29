# H07/004 — 辉光合成：阈值 + PSF 卷积 + 相加，以及它的角度参数

| Field | Value |
|---|---|
| ID | `H07-tone-glow/004` |
| Title | Physically-Based Glare Effects for Digital Images |
| Author / Inventor | Greg Spencer, Peter Shirley, Kurt Zimmerman, Donald P. Greenberg |
| Assignee | Taligent / Cornell University / Indiana University |
| Year | 1995 |
| Type | conference |
| Venue | SIGGRAPH '95, pp. 325–334 |
| Identifier | DOI 10.1145/218380.218466 |
| URL | https://doi.org/10.1145/218380.218466 |
| Local copy | `_cache/H07-tone-glow-004-spencer-glare.pdf` |
| Access | shadow-library mirror（全文已取到） |
| Era covered | 1990s |
| Halo mechanism | tone mapping（bloom/glare 合成的 PSF） |

**一句话结论**: 辉光=高光像素按眼内 PSF（0.384/0.478/0.138 三项）卷积后相加，角半径 1°–10°。

## 这篇文献讲的是什么（与光晕相关的部分）

它把生理光学里的**眩光（glare）**——角膜/晶状体/视网膜散射与衍射造成的"bloom"与"flare"——做成可加进数字图像的 PSF，让渲染出的光源"看起来更亮"。与光晕有关的是 §3.1 "Quantitative Model of Glare"（PSF 的三/四个分量与权重）和 §3.2 "Digital Glare Filter Generation"（怎么把连续 PSF 变成离散滤镜、怎么逐像素积分、怎么加回去）。这正是"阈值 + 模糊 + 相加"这一套 bloom 合成的物理出处。

## 光晕机制

管线位置：后处理/显示端（渲染完成后的图像域）。

```
L_out(x) = L_in(x) + Σ_u  PSF(θ(x,u)) · L_in(u) · dΩ(u)
```
- `f0`：未散射分量，窄高斯（≈ 1.15° 宽），对应"清晰核心"；
- `f1 ∝ 1/(θ+0.02)³`：**θ < 1°–2° 时主导**，决定近距辉光的陡峭衰减；
- `f2 ∝ 1/(θ+0.02)²`：**θ > 1° 之后主导**，形成宽的"雾状"底；
- `f3`：晶状体晕（lenticular halo），在 **568 nm** 处出现，角位置随波长按 `568/436.9` 缩放，形成**彩色环**。
- 三者按观察者适应状态加权：明视觉、中间视觉、暗视觉三套权重。**没有硬阈值**——PSF 的 1/θ³ 衰减本身就让只有高亮度像素才有可见贡献；这就是"阈值"的物理替代。

离散化（§3.2）：把每个像素的 PSF 在一个像素的立体角上积分，中心快变区用 **10000 个采样点**，外围用 **100 个**；每个分量先按单位体积归一，再按 RGB 三刺激变换上色（"each wavelength bleeds into its neighbors"）。

## 量化

| 参数 | 值 | 含义 |
|---|---|---|
| 明视觉 PSF 权重 | **0.384 f0 + 0.478 f1 + 0.138 f2** | 三项分别占 38.4% / 47.8% / 13.8% 的能量 |
| 中间视觉 PSF 权重 | 0.368 f0 + 0.478 f1 + 0.138 f2 + 0.016 f3 | 加 1.6% 的晶状体晕 |
| 暗视觉 PSF 权重 | 0.282 f0 + 0.478 f1 + 0.207 f2 + 0.033 f3 | 暗环境下 flare 更强（"50% more straylight at 0.01 cd/m²"） |
| f0 宽度 | 高斯，特征角 **0.02 rad ≈ 1.15°** | "清晰核心"的角半径 |
| f1 主导区间 | **θ < 1°–2°** | 近距辉光（bloom） |
| f2 主导区间 | **θ > 1°** | 远距雾状底（veiling glare） |
| 晶状体晕角位置 | 568 nm 处，约 **10°–40°** 量级（Figure 7 横轴 −10…+10°） | 彩色环的角半径，随波长缩放到 436.9 nm |
| 逐像素积分采样 | 中心 10000 点 / 外围 100 点 | 复现所需的数值精度 |
| 感知实验窗口 | 300×300 px（1280×1024 屏） | 验证"加辉光后光源显得更亮"的刺激尺寸 |

## 画面符号

| 维度 | 描述 |
|---|---|
| 亮环 / 暗环 | **纯亮晕**（只加不减），核心最亮、向外单调下降；没有暗环 |
| 单色 / 彩色 | 单色核 + **彩色外晕**：晶状体晕在 568 nm 与 436.9 nm 的角半径不同 → 蓝紫/黄绿分离的环 |
| 各向同性 / 方向性 | 各向同性（PSF 只依赖角距离 θ）；晶状体晕因晶状体纤维径向排列而**沿径向拉长** |
| 尺度 | 1.15°（核）到 10°–40°（晕）；对应 4K 画面 20–800 px |
| 强度 | f1 在 1° 处约为核心峰值的 1/10³；f2 在 10° 处仍可见（"the central lobe falls off rapidly, and the scene-wide diffuse veiling glare is very dim"） |

## 原文引文

> "Since each of these filters must have unit volume, we can calculate each filter proportional to a given function, and then renormalize the filter so that all pixels sum to one." — §3.2

> "The second is a function that is roughly proportional to θ³ that is dominant for non-zero θ less than one or two degrees. The third is a term proportional to θ² for θ more than a degree." — §3.1

> "Pp(θ) = 0.384 f0(θ) + 0.478 f1(θ) + 0.138 f2(θ)" — §3.1, Eq. 5

> "the central lobe of glare falls off rapidly, and the scene-wide diffuse veiling glare is very dim" — §3（对 Figure 4 的描述）

## 如何复现

1. 输入线性 HDR 图，取亮度 `L`（cd/m²）。
2. 选适应态（明/中间/暗视觉），按上表取权重。
3. 构造离散 PSF：`f0 = exp(−(θ/0.02)²)`；`f1 = 0.0209/(θ+0.02)³`；`f2 = 0.00843/(θ+0.02)²`；`f3` 按 568/436.9 缩放。
4. 逐像素把 PSF 乘上该像素的 `L·dΩ` 再累加（可用 FFT 卷积，但需先把 PSF 归一化到单位体积）。
5. 复现"阈值+模糊+相加"的工程近似：只对 `L > t` 的像素做第 3 步，`t = 0.8–1.0`（归一化后），再用 `σ = 0.02·短边` 的高斯模糊，最后 `L_out = L + k·blur`，`k = 0.3–0.6`。
6. 复现彩色环：把 f3 单独加到蓝通道，环即偏蓝紫（568 nm 的晶状体晕）。

## Caveats

- 这是**人眼**的 PSF，不是镜头的；把它当"辉光滤镜"用是工程近似，原文的目的是渲染，不是模拟相机。
- 原文没有"阈值"参数——阈值的角色由 1/θ³ 的快速衰减承担；表中 `t = 0.8–1.0` 是本文为工程复现加的，不是原文值。
- f0/f1/f2 的系数在 pdftotext 中被拆散（"0.0209" 显示为 "20:91"），本文只采用能逐字核对的三项权重 0.384/0.478/0.138，函数前系数未引用。
- 视觉角 0.02 rad 与像素无关，可迁移；但"20–800 px"的换算依赖显示视场角，不同焦距/画幅差别很大。
- 原文的感知实验只验证"更亮"，没有测量辉光半径的可见阈值。
