# H07/007 — 杂光（veiling glare）在色调再现中抬高黑电平

| Field | Value |
|---|---|
| ID | `H07-tone-glow/007` |
| Title | Veiling Glare in High Dynamic Range Imaging |
| Author / Inventor | Eino-Ville Talvala, Andrew Adams, Mark Horowitz, Marc Levoy |
| Assignee | Stanford University |
| Year | 2007 |
| Type | conference（ACM TOG 26(3)，SIGGRAPH 2007） |
| Venue | SIGGRAPH 2007; ACM Transactions on Graphics 26(3), Article 37 |
| Identifier | DOI 10.1145/1276377.1276424 |
| URL | https://graphics.stanford.edu/papers/glare_removal/ |
| Local copy | `_cache/H07-tone-glow-007-talvala-glare.pdf` |
| Access | open（作者主页 PDF 已取到） |
| Era covered | 2000s（机制承接 1930s 以来的 veiling glare / glare spread function 文献） |
| Halo mechanism | tone mapping（相机内部杂光 → 全局辉光与黑电平抬升） |

**一句话结论**: 相机内多次散射的杂光把黑电平整体抬亮，形成低频全局辉光，20D 上比点源暗 20 档。

## 这篇文献讲的是什么（与光晕相关的部分）

它测量并去除相机内部的 **veiling glare**——"the tendency of bright objects in the scene to reduce the contrast everywhere within the field of view"，一种由镜头/机身内多次散射造成的**全局照明效应**。与光晕有关的是 §3 "Characterizing Glare"（杂光的频率特性、随视场的变化、幅度）与 §5.3（"small halo artifacts for antialiased edges or due to flare around high-contrast edges"）。本文用它回答 H07 的问题：**为什么画面上有一层抬高了黑位的整体辉光**——因为杂光是一个与场景卷积的**低频加性项**，它把每个像素都加了一点亮，暗部被抬得最明显（相对值最大）。

## 光晕机制

管线位置：镜头/机身 → 传感器（光学与机械的，在 HDR 合成之前）。

```
r(x) = ∫ L(x,u) · s(u) du            # s = 无杂光的理想像，r = 记录到的像
L(x,u) = GSF_u(x)                     # 4D 张量；每个 s 像素有一个 GSF
若近似平移不变：r = gsf ⊗ s
```
- **直接分量**：δ 函数（几何光学的理想成像）；
- **间接分量 b**：低频、宽域的杂光底（"valued low frequency component, b, representing the undesired glare"）；
- 于是 `r = (x + b) ⊗ s`，`b` 就是**黑电平抬升**：即使 s = 0 的像素，r 也不为零。
- 因为 `b` 是低频的，它不能靠"局部对比"去掉，只能靠**测量 GSF 再反卷积**，或用**结构遮挡掩模**把杂光挡掉。

## 量化

| 参数 | 值 | 含义 |
|---|---|---|
| 杂光底相对点源 | **20 个二进数量级（20 f-stops）暗**（Canon 20D） | 均匀杂光比点源暗 10²⁰；即黑电平被抬到点源的 10⁻²⁰ |
| 可记录动态范围（仅点源） | 约 **20 stops**（20D） | 只有点光源时的上限 |
| 可记录动态范围（半视场为扩展源） | 降至 **9 stops**（20D）；A640 仅 **7 stops** | 扩展源把杂光底抬高，动态范围被吃掉 |
| 阵列相机 | 约 **10 stops** | 噪声底盖住了大部分杂光 |
| 遮挡掩模 | **30×30 方格**，方孔 **4 mm**，周期 **1 cm**，厚 **0.2 mm**，遮挡因子 β = **0.16** | 结构遮挡法的几何参数 |
| 动态范围改善（实测） | 560:1 → **22,400:1**；505:1 → **8,850:1** | 去杂光前后的同区域对比（约 40× / 17.5×） |
| 噪声改善 | 1/β ≈ **6.25×**（论文写 "1/β 6"） | 结构遮挡带来的 SNR 增益 |
| 强边缘处的失败 | 高光边缘处"fail to recover"，镜面上沿/蓝蛋变成**黑** | 去杂光在强边缘处的过冲（暗环） |

## 画面符号

| 维度 | 描述 |
|---|---|
| 亮环 / 暗环 | **全局亮雾**（黑位整体抬升）+ 强边缘处的**暗环/暗边**（去杂光后的过冲）；前者是加性亮，后者是减性暗 |
| 单色 / 彩色 | 单色为主（多次散射近似无色散）；但镜头镀膜/IR 截止滤光片会让杂光带**轻微黄/品红** |
| 各向同性 / 方向性 | 近似各向同性（GSF 只依赖角距离）；但**光圈叶片**造成六边形衍射星芒（"hexagonal lens aperture"），沿叶片方向 |
| 尺度 | 全局（整个视场）；核心瓣 1°–2°，宽域底延伸到整个画面；黑位抬升在 14 bit RAW 上约 10–100 DN |
| 强度 | 20D 上杂光底为点源的 10⁻²⁰；扩展源时抬到 10⁻⁹–10⁻⁷；黑位抬升 0.5%–5% 的满量程（推断，见 Caveats） |

## 原文引文

> "The ability of a camera to record a high dynamic range image, whether by taking one snapshot or a sequence, is limited by the presence of veiling glare — the tendency of bright objects in the scene to reduce the contrast everywhere within the field of view. Veiling glare is a global illumination effect that arises from multiple scattering of light inside the camera's body and lens optics." — Abstract

> "Specifically, we can model our GSF as the desired direct component x, a delta function, plus some low-valued low frequency component, b, representing the undesired glare." — §4

> "For the Canon 20D, the uniform glare is 20 binary orders of magnitude (or 20 f-stops) dimmer than the point source." — §3

> "Since most of the glare is low-frequency, we will focus our efforts on removing this component of veiling glare." — §3 末

## 如何复现

1. 取线性 HDR 场景 `s`，先算"无杂光"的参考（如用结构遮挡法或直接取暗帧）。
2. 加全局辉光：`r = s + b`，其中 `b = k · G_σ ⊗ s`，`σ = 0.02–0.1 × 图像短边`，`k = 1e-4 – 1e-2`（对应 20D 的 10⁻²⁰ 到扩展源的 10⁻⁷，按场景亮度定）。
3. 复现"黑位抬升"：把 `s` 整体加 `b0 = 0.005–0.05`（归一化后），暗部相对变化最大、亮部几乎看不出 → 这就是"全局辉光"。
4. 复现"强边缘暗环"：用去卷积 `s ≈ r − b`，在强边缘处 `b` 估计不足 → 边缘外侧出现一条比背景暗的细环（论文的 "become black after glare removal"）。
5. 复现六边形星芒：给 `b` 加一个 6 重对称的核（对应光圈叶片），星芒沿 6 个方向。
6. 复现彩色边：把 `b` 按波长缩放（`σ ∝ λ`），蓝光杂光比红光宽 → 高光周围偏蓝紫。

## Caveats

- 20 f-stops / 10⁻²⁰ 是 **Canon 20D + 28–135 mm 镜头 @ f/8、28 mm** 的测量值，不能直接迁移到其他机身/镜头；论文自己说 GSF 因相机而异。
- 黑位抬升的"0.5%–5% 满量程"是按 20 f-stops 与扩展源时的 7–9 stops 反推，**论文没有给这个百分比**。
- 论文的 "halo" 指去杂光后强边缘处的**过冲/欠冲**（暗环），不是本文开头说的"全局亮雾"；两者是同一 GSF 的两个分量（低频 b 与高频残差），本文做了区分，原文没有明确分开命名。
- GSF 近似平移不变，可迁移；但 30×30 / 4 mm / 1 cm 的掩模参数只适用于该实验装置，与像素网格无关。
- 论文的"20 stops"是**上限**（只有点源），不是典型场景的动态范围；典型场景只有 9–10 stops，杂光底更高。
