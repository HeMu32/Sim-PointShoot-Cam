# 005 — 星敏器遮光罩的杂散光衰减实测：10⁻¹@20° → 10⁻⁵@85°

| Field | Value |
|---|---|
| ID | `H08-measurement/005` |
| Title | On the Testing and Validation of Stray Light Attenuation for Microsatellite Star Tracker Baffles |
| Author / Inventor | Martin Marciniak（B.Eng., Aerospace Engineering） |
| Assignee | Ryerson University（Toronto Metropolitan University），MASc thesis |
| Year | 2014 |
| Type | thesis |
| Venue | Ryerson University, Dept. of Aerospace Engineering |
| Identifier | DOI 10.32920/ryerson.14665248 |
| URL | https://torontomu.scholaris.ca/bitstreams/5d0bcf6e-c768-44a0-a1c9-18107743d8d3/download |
| Local copy | `_cache/H08-measurement-005-startracker-baffle.pdf` |
| Access | open（institutional repository, gold） |
| Era covered | 2010s |
| Halo mechanism | lens glare |

**一句话结论**: 4 片叶片遮光罩把离轴衰减从 20° 的 10⁻¹ 压到 85° 的 10⁻⁵，太阳规避角约 29°。

## 这篇文献讲的是什么（与光晕相关的思路）

这是一篇**遮光罩（baffle）工程测量**论文，但它给出的正是"光晕在系统级如何被量化"：星敏器怕的不是画质下降，而是**亮星/太阳在视场外时仍漏进视场形成假星**。所以它把眩光写成"衰减曲线 A(θ)"：θ 是离轴角（boresight offset angle），A 是进入系统的通量比例。

与光晕有关的那一段在 **§4.1 Baffle Attenuation Verification（Figure 4.2）** 与 **§5.1 Determining Exclusion Angles（Figure 5.1）**：前者是实测 vs 光线追迹的对比，后者把"衰减够不够"翻译成"要离目标多少度才安全"。

## 光晕机制

遮光罩用**叶片（vane）**把视场外光线挡在探测器之外，每片叶片是一个刀口（knife edge），靠几何遮挡 + 内壁吸收（阳极氧化黑化）压衰减：

```
A(θ) = Φ_detector(θ) / Φ_entrance(θ)
```

θ 小 → 光线能直接看到内壁/叶片正面 → A 大（10⁻¹ 量级）；θ 大 → 光线要经多次散射才能进视场 → A 小（10⁻⁵ 量级）。

**关键工程变量**：叶片的**刀口半径**（不是"越尖越好"）与内壁**反射率**。作者发现：CAD 里默认的"完美尖"太乐观，实际研磨刀口约 **0.05 mm**；标称 4% 反射率的阳极氧化面，实测要用 **8%** 才吻合。

发生在**镜头前级（遮光/杂光抑制）**，属于 001/002 的"离轴"分支。

## 量化

| 参数 | 值 | 含义 |
|---|---|---|
| 叶片数 | **4 片**，紧贴 **15° 全角 FOV** 之外 | 视场内不遮挡，视场外逐级挡光 |
| 遮光罩体积 | **41 × 66 × 99 mm** | ST-16 工程模型 |
| 内壁反射率 | 阳极氧化，标称 **4%**；实测需 **8%** 才吻合 | 表面处理的真实吸收能力 |
| 刀口半径 | 研磨 **≈0.05 mm**；金刚石铣削小 **一个数量级以上** | 决定高角度段的曲线斜率 |
| 测量角度范围 | **0°–85°，每 1° 一点** | 完整的 A(θ) 曲线 |
| 遮光罩单独衰减 | 20° 处约 **10⁻¹**；85° 处约 **10⁻⁵** | 从 10⁻¹ 平滑降到 10⁻⁵ |
| 系统衰减（遮光罩 + 镜头） | 交叉点 **≈10⁻⁵·²⁵** | 判定规避角的阈值 |
| 太阳规避角 | **≈29°** | 与假探测率曲线交点 |
| 月球规避角 | **≈10°**（月球一出 FOV 即可） | 月球比太阳暗约 **5×10⁵** 倍（m ≈ −12.6 等） |
| 假探测判据 | **每幅图 5 个假探测** | 把"衰减"翻译成"虚警率" |
| 文献比较基准 | 大气散射背景下 **10⁻⁷** 是可用测量的下限 | 本文实测均高出它 **≥2 个数量级** |
| 探测器 | Aptina（ST-16），ILT1400 辐照计（2 Hz 采样） | 测量链路 |

## 画面符号

| 维度 | 描述 |
|---|---|
| 亮环 / 暗环 | 无环；视场外亮源在像面形成**离散鬼影/亮斑**（叶片边缘的衍射与散射） |
| 单色 / 彩色 | 取决于光源；太阳为宽谱，叶片刀口可产生彩色衍射边 |
| 各向同性 / 方向性 | **强方向性**：A 只随离轴角 θ 变，绕光轴近似旋转对称 |
| 尺度 | 鬼影在像面上是**局部亮斑**（几个到几十像素），不是均匀雾 |
| 强度 | 相对轴上 **10⁻¹（20°）→ 10⁻⁵（85°）**；视场内为 1 |

## 原文引文

> "baffle performance refers to the stray light rejection, or attenuation, ... usually represented as a curve where attenuation levels increase (get better) at increasing offset angles relative to the source."（§1.x 定义段）

> "for the anodized plate baffle design, the solar exclusion angle is therefore approximately 29°."（§5.1）

> "The assumed reflectivity also appeared to be too optimistic; by varying this parameter, a reflectivity of around 8% at visible wavelengths matched the laboratory measurements."（§4.1）

> "Pancrazzi et al. report that grinding techniques produce edges of around the order of 0.05 mm and diamond milling techniques produce edge radii at least an order of magnitude smaller."（§4.1）

## 如何复现

1. 把"离轴衰减"写成角函数：`A(θ) = 10^(−0.05·θ)` 近似（20°→10⁻¹，85°→10⁻⁵，即每 10° 掉约 0.6 个数量级）。
2. 合成时把视场外亮源按 `A(θ)` 加权后加到像面：`I' = I + A(θ_src)·Φ_src·k_psf`，`k_psf` 是叶片/刀口造成的局部点扩散（几个像素的高斯 + 沿叶片边的亮线）。
3. 若只关心"有没有漏光"，用阈值判据：`A(θ) < 10⁻⁵·²⁵` 时判为"看不见"。
4. 若做"假星"效果：把漏进来的点光源画成**离散亮斑 + 沿叶片边缘的短亮线**（各向异性、方向性），不要画成均匀雾。
5. 管线位置：镜头/遮光阶段，线性域；这是"外部亮源进入视场"的建模，不是"视场内高光外溢"。

## Caveats

- 这是**航天星敏器**的遮光罩，`A(θ)` 是**几何遮挡**主导，不是镜片间多次反射主导；数值不能直接搬到摄影镜头（摄影镜头没有 4 片长叶片，靠镀膜与镜筒挡板）。
- 曲线数值来自 Figure 4.2 / 5.1 的**图轴读数**（10⁻¹、10⁻⁵、10⁻⁵·²⁵ 是图上的对数轴刻度），不是表格里的精确值。
- 0.05 mm 刀口与 8% 反射率是**单台样件**的拟合结果，不是通用材料参数。
- 本文测的是**辐照度（W/m²）**，不是亮度；把 A(θ) 搬到图像上要额外假设光源的角尺寸与像面照度换算。
- 规避角依赖**假探测率模型**（5 个/幅），是任务相关的判据，不是普适的可见性阈值。
