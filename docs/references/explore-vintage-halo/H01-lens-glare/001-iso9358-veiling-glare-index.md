# 001 — ISO 9358:1994：veiling glare 的定义、VGI 与 GSF

| Field | Value |
|---|---|
| ID | `H01-lens-glare/001` |
| Title | Optics and optical instruments — Veiling glare of image-forming systems — Definitions and methods of measurement |
| Author / Inventor | ISO/TC 172/SC 1（Fundamental standards） |
| Assignee | International Organization for Standardization |
| Year | 1994（第一版，1994-07-15） |
| Type | standard |
| Venue | ISO 9358:1994(E) |
| Identifier | ISO 9358:1994 |
| URL | https://www.iso.org/standard/17042.html |
| Local copy | `_cache/H01-lens-glare-001c-iteh9358.pdf`（官方预览，clause 2 + 4.1，共 5 页正文）；`_cache/H01-lens-glare-001-iso9358-veiling-glare.pdf`（normsplash 预览） |
| Access | abstract-only（官方预览页，正文需购买） |
| Era covered | 1990s |
| Halo mechanism | lens glare |

**一句话结论**: VGI = 黑斑照度/均匀场照度（%），典型镜头 1–10%，GSF 归一化到单位通量（m⁻²），符号是全场均匀雾状提亮。

## 这篇文献讲的是什么（与光晕相关的部分）

这是 ISO 关于**成像系统杂光（veiling glare）**的测量标准，全部内容都围绕光晕。它做了三件事：(1) 在 clause 2 给出 veiling glare、VGI、VGIB、GSF、GSFR 五个定义；(2) 在 Introduction 列出镜头内杂光的七类物理来源；(3) 在 clause 4 给出两套测量几何——**积分法（integral / black patch）**与**解析法（analytical / glare spread function）**，并规定被测件按物距/像距分为 A/B/C 三类（Table 1、Table 2）。

与光晕直接相关的段落是 Introduction（来源清单与两种测量哲学）与 2.1–2.5（定义），其中最关键的一句是：GSF 只在光源一次像之外才有意义——这正是"高光周围的光晕"在标准里的正式身份。

## 光晕机制

镜头把视场内/视场外的强光按下列路径送进像面：镜片表面之间的多次内反射（a）、表面划痕/灰尘/油污/劣质镀膜的散射（b）、玻璃体内气泡与条纹的体散射（c）、胶合层散射（d）、镜片磨边与镜筒内壁的散射与反射（e）、光阑与快门叶片的反射（f）、玻璃与胶合的荧光（g）。这些光最终叠加在一次像上，形成**与像内容无关的加性本底**。

两种测量对应两种机制模型：

- 积分法：目标 = 均匀亮场（理想 2π sr）中央一小块完美黑区。黑区像上的照度完全来自杂光，因此
  `VGI = E_black / E_field × 100%`。
- 解析法：目标 = 暗背景上的小光源。像面照度分布按"光源一次像内的总通量"归一化，得 GSF：
  `GSF(x) = E_glare(x) / Φ_source`，单位 m⁻²；对无焦系统改用 GSFR，单位 sr⁻¹。
- 由 GSF 可以卷积+积分预测任意场景的 VGI，反之不成立（标准明说）。

## 量化

| 参数 | 值 | 含义 |
|---|---|---|
| 扩展源张角 | 2π sr | 积分法要求亮场近似半球全包围（单积分球/双半球/球+准直器/矩形箱四种装置） |
| VGI 定义式 | E_black / E_field，以 % 表示 | 黑区像中心照度 ÷ 移走黑区后同点照度 |
| VGIB | 沿像幅对角线黑带的中心线照度比，% | 带状靶（black band），用于快速扫过多个视场位置 |
| GSF 单位 | m⁻² | 归一化到光源一次像的总通量（unit total flux） |
| GSFR 单位 | sr⁻¹ | 无焦系统的等价量（出瞳处的等效杂光源辐射强度） |
| GSF 有效域 | 仅在光源一次像之外 | 一次像内部由成像光主导，GSF 无定义 |
| 物距下限 | > 10 × f | 视为"无穷远"的判据（Classification A） |
| 试件分类 | A/B/C 三类 | 按物距（无穷远/有限可达/有限不可达）× 像距（有限/不可达） |
| 相机镜头 VGI 实测区间 | 1–10%（McCann & Rizzi 引述） | 随镜头与光圈变化；本文档本身不给数值 |

## 画面符号

| 维度 | 描述 |
|---|---|
| 亮环 / 暗环 | 无环。均匀亮场中的黑区被"填灰"，是**均匀雾状提亮**，不产生环 |
| 单色 / 彩色 | 单色（照度比），但实际镜头因镀膜与色散带轻微色调 |
| 各向同性 / 方向性 | 各向同性（积分球几何）；离轴时随视场角变化 |
| 尺度 | 全画幅（2π sr 源）；黑区尺寸决定局部尺度 |
| 强度 | VGI 1–10%（商用镜头），即黑区被抬到亮场的 1–10% |

## 原文引文

> "The veiling glare index (VGI) is specified as the ratio of the irradiance in the image of the black area to the irradiance in the image of the extended source."（Introduction，积分法定义）

> "GSF = irradiance due to veiling glare / total flux in image of source … GSF is expressed in units of reciprocal square metres (m⁻²)."（2.4）

> "The GSF only has meaning outside the primary image of the Source."（2.4 后注）

> "This unwanted radiation is referred to as 'veiling glare'. In lens Systems it usually arises from one or more of the following Causes: a) internal multiple reflections between the lens surfaces; b) scatter from the surfaces of the lens elements due to scratches and other imperfections in the polish, dirt and dust, fingerprints, grease, poor antireflection coatings …"（Introduction）

## 如何复现

1. 造靶：哑光白背景（照度不均匀度 ≤ 20%），中心放黑绒内衬的开口箱作为"绝对黑"，旁边放 IT8.7/2 灰阶卡；均匀照明，全开光圈拍摄。
2. 取黑箱内像素均值 `B`，取灰阶卡最亮若干级（像素值处于最亮区 0.1–0.6 的位置）均值 `W`；`VGI = B / W × 100%`（Imatest 式简化，等价于 ISO 积分法）。
3. 若要做 GSF：把点光源（LED/星点）置于暗背景，拍 HDR 曝光堆栈，测各半径 `r` 处照度 `E(r)`，归一化 `GSF(r) = E(r)/Φ`；以 `r` 的幂律或若干高斯之和拟合，再把 GSF 与场景辐亮度卷积得到每像素杂光。
4. 管线位置：镜头/光圈环节的输出端，在传感器之前；等价于对理想像做一次大尺度低通加性叠加。

## Caveats

- 本地只有官方预览（前 5 页），VGI 的具体靶标尺寸（黑区直径与视场比）、探测器张角、精度要求等在付费正文里，本笔记不给这些数字。
- "1–10%" 来自本文档引用的 McCann & Rizzi 综述，不是 ISO 9358 自身的限值；ISO 9358 只定义方法，不规定合格阈值。
- 标准针对的是**镜头或镜头+机身**，其 VGI 不能直接搬到像素网格：GSF 的 m⁻² 需要按像素立体角换算，且现代 CMOS 的微透镜与滤色片会引入标准未覆盖的串扰。
- 2024 年的 ISO/DIS 9358 修订版把 PST（point source transmittance）并入，与本笔记的 1994 版不完全等价。
