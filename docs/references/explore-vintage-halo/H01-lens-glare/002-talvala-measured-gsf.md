# 002 — 实测 GSF：三台相机的杂光扩散函数（Talvala et al. 2007）

| Field | Value |
|---|---|
| ID | `H01-lens-glare/002` |
| Title | Veiling Glare in High Dynamic Range Imaging |
| Author / Inventor | Eino-Ville Talvala, Andrew Adams, Mark Horowitz, Marc Levoy |
| Assignee | Stanford University |
| Year | 2007 |
| Type | conference（SIGGRAPH 2007 / ACM TOG 26(3)） |
| Venue | ACM Transactions on Graphics 26(3), Article 37 |
| Identifier | DOI 10.1145/1276377.1276424 |
| URL | https://graphics.stanford.edu/papers/glare_removal/glare_removal.pdf |
| Local copy | `_cache/H01-lens-glare-002-talvala-veiling-glare-hdr.pdf` |
| Access | open |
| Era covered | 2000s |
| Halo mechanism | lens glare |

**一句话结论**: 实测 GSF 中央叶约 30 px，均匀底比点源暗 20 档（≈10⁻⁶），高光旁杂光可达真值 15 倍，符号为彩色鬼像亮斑与星芒。

## 这篇文献讲的是什么（与光晕相关的部分）

论文主题是**如何测掉镜头杂光（veiling glare）并从 HDR 图里把它减掉**。Section 3 "Characterizing Glare" 是光晕的核心：作者把相机装在转台上、让一个白色 LED 扫过整个视场，用多曝光合成 HDR，从而直接测出**每台相机、每个光源位置的 2D GSF**（Figure 3/4）。Section 4 讨论两种去除法（GSF 反卷积、遮挡掩模），其中 4.2 的反卷积失败与 4.3 的掩模法都依赖同一套 GSF 数值。Figure 4 的等值线（每档一条蓝线）就是本笔记要的"实测曲线"。

## 光晕机制

把成像写成线性变换：`r = L s`，其中 `L(x,u)` 是 4D 张量，`L` 的每一列 `L_u` 就是像素 `u` 的 GSF（`L` 的每一行是 GTF）。若 GSF 平移不变则退化为卷积 `r = s ⊛ gsf`。

GSF 的物理来源在同一篇里被拆成三类可分辨的成分：
1. **中央散射叶**：镜片表面/体内的散射与多次内反射，紧贴光源，衰减最快；
2. **光圈鬼像**：光圈多边形（六边形）被前后组成像，出现"六边形亮斑"与从光圈叶片边缘来的衍射条纹；
3. **全场均匀抬升**：远离光源后 GSF 趋于平台，这就是 VGI 意义上的"雾"。

作者进一步用 **若干不同宽度高斯之和** 来手工拟合 GSF（4.2 节），这也解释了为什么它不是单幂律。

## 量化

| 参数 | 值 | 含义 |
|---|---|---|
| 点源动态范围 | ≈20 stops | Canon 20D + 28–135 mm @ f/8、28 mm，仅点光源时的可用 DR |
| 扩展源占半视场 | 9 stops（20D）/ 7 stops（A640） | 一半视场被亮场覆盖后剩下的 DR |
| 均匀杂光底 | 比点源暗 **20 个二进数量级（20 f-stops）** | 即峰值归一化为 1 时平台 ≈2⁻²⁰ ≈ 9.5×10⁻⁷（≈10⁻⁴ %） |
| 相机间差异 | A640 比 20D 多约 **4 stops** | 廉价卡片机杂光高约 16 倍 |
| 高光旁单像素 | 杂光 `g` 可达真值 `d` 的 **15 倍** | 掩模法动机：遮挡后 SNR 才够 |
| GSF 中央叶宽度 | **≈30 px**（该机身+镜头） | 掩模孔需 ≥90 px 才不被绕射糊掉 |
| 掩模不透明度 | **90%** 遮挡 | 掩模法参数 α |
| 掩模孔/散焦格 | 孔 90 px、格栅散焦模糊 30 px | 掩模必须近乎合焦 |
| 鬼像结构 | 20D 六边形光圈鬼像 + 六重对称衍射条纹；A640 有 **3×3 网格鬼像** | 面数越多鬼像越多 |
| GSF 拟合 | 若干高斯之和（多尺度） | 无单一幂律；中央叶快衰减 + 平滑长尾 |

## 画面符号

| 维度 | 描述 |
|---|---|
| 亮环 / 暗环 | 亮斑：六边形/多边形"光圈鬼影"；不是同心亮环，而是**高光周围的多层亮斑与放射状条纹** |
| 单色 / 彩色 | 彩色。鬼像经镀膜后带色（干涉色），衍射条纹亦随波长缩放 |
| 各向同性 / 方向性 | 中央叶各向同性；光圈鬼像与衍射条纹带 **光圈叶片数** 的对称性（六边形、3×3 网格） |
| 尺度 | 中央叶 ≈30 px；鬼像跨整个像幅；均匀杂光铺满全画幅 |
| 强度 | 峰值→均匀底跨 20 档；单像素杂光可达真值 15 倍 |

## 原文引文

> "For the Canon 20D, the uniform glare is 20 binary orders of magnitude (or 20 f-stops) dimmer than the point source."（Section 3，Figure 4 讨论）

> "The A640 has similar artifacts, though notably it also has a 3x3 grid pattern of ghosts surrounding the point source. The number of ghosts and other artifacts increases with the number of surfaces in a lens system"（Section 3）

> "the glare g at that pixel could be 15 times greater than the true image"（Section 4.3）

> "the GSF of the camera lens is roughly 30 pixels wide"（Section 4.3）

## 如何复现

1. 造 HDR 点源序列：固定 ISO 与光圈，只变快门（30 s … 1/8000 s），合成为 radiance map；转台每步记录光源相对光轴的角度。
2. 对每个角度，取以光源像为中心、边长 ≥512 px 的窗口，除以光源总通量（由最亮几帧积分得到），得到 `GSF(θ)`，单位 sr⁻¹ 或 px⁻²。
3. 拟合：`GSF(r) = Σ_i a_i · exp(-r²/(2σ_i²))`，σ 取 ~1–3 px（中央叶）、~30 px（叶）、>100 px（长尾）；平台项 `a_∞ ≈ 2⁻²⁰`。
4. 应用：`r = s ⊛ gsf`，在频域用 `1/(GSF+ε)` 做一步梯度下降反卷积；注意 GSF 随视场变化，单一 gsf 只能近似。
5. 管线位置：镜头出口 → 传感器之前，属于"光学"环节；对合成图，等价于在 sensor 线性域加一次大核加性叠加。

## Caveats

- 论文测的是**整机**（镜头+机身+传感器）的 GSF，不是纯镜头；ISO 9358 的镜头级 GSF 会小一些。
- 20 档 / 30 px 是 Canon 20D + 28–135 mm 在 f/8、28 mm 的特定组合，不能当作通用常数；A640 就高 4 档。
- 作者自认 GSF 不是平移不变的（Figure 3 三个位置不同），因此单一卷积核只能近似；他们用掩模法绕开这一点。
- 高斯和拟合是"手工调"的（by hand），没有给出拟合参数表；本笔记的 σ 区间是从 30 px 叶宽反推的，属于推断。
- 论文的 12 bit RAW 在 20 档动态范围下已量化，暗部杂光测量本身受量化限制。
