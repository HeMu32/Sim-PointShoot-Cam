# 001 — ISO 9358:1994：veiling glare 的定义、VGI 与 GSF

| Field | Value |
|---|---|
| ID | `H08-measurement/001` |
| Title | Optics and optical instruments — Veiling glare of image-forming systems — Definitions and methods of measurement |
| Author / Inventor | ISO/TC 172/SC 1（Optics and optical instruments, Fundamental standards） |
| Assignee | ISO |
| Year | 1994-07-15（第一版；2014 确认继续有效） |
| Type | standard |
| Venue | ISO 9358:1994(E) |
| Identifier | ISO 9358:1994 |
| URL | https://www.iso.org/standard/17042.html |
| Local copy | `_cache/H08-measurement-001-iso9358-sample.pdf`（仅前 7 页 preview） |
| Access | abstract-only（iTeh 预览含 Introduction + 2 Definitions + 4.1 前段） |
| Era covered | 1990s |
| Halo mechanism | lens glare |

**一句话结论**: ISO 9358 用积分球 + 黑斑把眩光定义成 VGI = 黑斑处辐照度/亮场辐照度，商用镜头典型 1–10%。

## 这篇文献讲的是什么（与光晕相关的部分）

这是**唯一**把"亮处向外扩散的雾状辉光"变成可测数字的标准。它不管这叫 halo，而叫 veiling glare（杂散光/纱幕眩光），并把成因列成 6 条：镜片表面多次内反射、表面划伤/灰尘/指纹/镀膜不良造成的散射、玻璃内部气泡与条纹的体散射、镜片磨边与镜筒内壁的散射、光阑与快门叶片的反射、光学胶的荧光。标准明确区分"镜头本身"与"镜头+机身"两种眩光——后者包含感光材料（胶片/传感器）把成像光反射回镜头再散射的贡献，这一条正是后来 CCD blooming / 传感器反射鬼影的测量入口。

与光晕有关的那一段在 **Introduction（第 iii 页）与 4.1.1**：先给出两种测量哲学（integral / analytical），再给出积分球几何。

## 光晕机制

镜头/机身的杂散光把能量从亮区搬到全画面，形成**加性低频雾**。数学上写成线性叠加：

```
R(x,y) = S(x,y) + (GSF * S)(x,y)
```

其中 GSF 是归一化到"单位总通量"的点源响应。标准明确指出二者关系是**单向**的：

> "the VGI can be predicted from the GSF (e.g. by convolution and integration of the GSF with the radiance distribution in the scene) whilst the reverse is not possible."

即：可以从 GSF 积分出任意场景的 VGI，但不能从 VGI 反解 GSF。这是"光晕可测但不可逆"的标准级表述。

发生在端到端链路的**第一环（镜头/光圈）**；标准也把影像增强管的管内散射、荧光屏回流、微通道板电子背散射算进同一框架。

## 量化

| 参数 | 值 | 含义 |
|---|---|---|
| 扩展场张角 | **2π sr** | 积分法要求黑斑被"半球全天空"包围，模拟无限大均匀亮场 |
| 积分球直径 / 镜头焦距 | **> 10 × EFL** | 标准推荐的几何比例（Optikos 对 ISO 9358 的解读）；150 mm 球测 <15 mm 镜头，250 mm 测 <25 mm，500 mm 测 <50 mm |
| 黑斑（light trap） | 吸收腔，可与"同反射率的球壁段"互换 | 互换后测亮场信号，两者之比即 VGI |
| VGI 定义 | VGI = E(黑斑像中心) / E(同点无黑斑时) × 100% | 无量纲百分比；**越小越好** |
| VGIB（band target） | 黑带沿画幅对角线贯通 | 用于长条靶，避免圆形黑斑在大像差下失焦 |
| GSF 单位 | **m⁻²** | 单位总通量下的辐照度分布；只在"源的一次像之外"有定义 |
| GSFR 单位 | **sr⁻¹** | 无焦系统的等价形式（像空间辐射强度/总通量） |
| 离轴能力 | 0°（标准）～ ±45°（Optikos 扩展） | 黑斑绕入瞳旋转，测 VGI(θ) |
| 商用镜头典型 VGI | **1–10%** | McCann & Rizzi 给出的经验区间（经 Tomić 等转述） |
| 标准未规定的量 | 黑斑大小、测量区域占比、环境暗度 | 标准要求"shall be specified"，但**不给数值**——这是跨文献比较困难的根源 |

## 画面符号

| 维度 | 描述 |
|---|---|
| 亮环 / 暗环 | 无环；**全画面均匀提亮**（雾），黑斑位置被"填灰" |
| 单色 / 彩色 | 通常近中性白/灰；镀膜与胶层荧光可带黄绿或紫色偏色 |
| 各向同性 / 方向性 | 积分法各向同性；鬼影（ghost）是方向性的、镜像对称的离散亮斑 |
| 尺度 | 全画幅；GSF 的核（aperture ghost）几个像素，翼展到全幅 |
| 强度 | 相对高光 10⁻²～10⁻⁶（见 002）；VGI 1–10% |

## 原文引文

> "The veiling glare index (VGI) is specified as the ratio of the irradiance in the image of the black area to the irradiance in the image of the extended source."（Introduction, p. iii）

> "veiling glare index (VGI): Ratio of the irradiance at the centre of the image of a small, circular, perfectly black area superimposed on an extended field of uniform radiance, to the irradiance at the same point of the image plane when the black area is removed."（2.2）

> "glare spread function (GSF): Irradiance distribution in the image plane, produced by a small source object, normalised to unit total flux in the on-axis image of the small source."（2.4）

## 如何复现

1. 造一张合成图：全画面均匀亮场 `L=1`，中心放半径 `r_b` 的纯黑圆盘（黑斑），黑斑像素值置 0。
2. 用归一化核 `k` 卷积：`k = (1-a)·δ + a·g`，其中 `a = VGI`，`g` 为归一化 GSF 翼（如 `1/(1+(r/r0)^2)` 或若干高斯之和）。
3. 读出黑斑中心像素 `p_black`，与亮场 `p_white` 相除，得 `VGI_meas = p_black/p_white`；校验 `VGI_meas ≈ a`。
4. 若要做离轴：把黑斑移到 `(θ, φ)`，核的翼在画面坐标上仍各向同性（镜头眩光近似 shift-invariant），但强度随 θ 变化。
5. 管线位置：镜头阶段（RAW 之前）。合成时应加在**线性域**，不要在 gamma 之后加，否则 VGI 的百分比含义会漂移。

## Caveats

- 我只有标准的**前 7 页预览**（Introduction、2 定义、4.1.1 积分球几何），第 5 章"设备子单元性能规范"与附录（若有数值表格）没拿到；因此"典型 VGI 数值"来自二手（McCann & Rizzi 1–10%，Tomić 等 2014 转述），不是标准原文。
- 标准**不给** VGI 的合格阈值，也不给"多大算可见"；它只规定测法。
- 标准只管**镜头**（lens assembly），明确说镜头+机身是另一回事；把 VGI 直接搬到"含传感器的相机"会低估眩光（机身/传感器反射可显著增加）。
- `2π sr` 与 `10× EFL` 是测量装置约束，不是画面上的尺度；不能当成图像里的像素半径。
- VGI 是**单个标量**，不能描述空间分布；要空间分布必须走 GSF（002）。
