# 004 — 四支尼柯尔镜头的 veiling glare 实测：镀膜只值 0.7%

| Field | Value |
|---|---|
| ID | `H08-measurement/004` |
| Title | Practical assessment of veiling glare in camera lens system |
| Author / Inventor | Ivana Tomić, Igor Karlović, Ivana Jurić |
| Assignee | University of Novi Sad, Dept. of Graphic Engineering and Design |
| Year | 2014 |
| Type | journal |
| Venue | Journal of Graphic Engineering and Design, Vol. 5(2), pp. 23–28 |
| Identifier | DOI 10.24867/jged-2014-2-023 |
| URL | http://jged.uns.ac.rs/index.php/jged/article/download/542/616/1286 |
| Local copy | `_cache/H08-measurement-004-veiling-glare-camera-lens.pdf` |
| Access | open（diamond OA） |
| Era covered | 2010s |
| Halo mechanism | lens glare |

**一句话结论**: 用 Imatest 黑箱法实测四支尼柯尔，85 mm 的 VGI 随光圈无趋势，镀膜差异仅 0.7%。

## 这篇文献讲的是什么（与光晕相关的部分）

这是把 ISO 9358 的积分球测法**降级成摄影师可做的桌面测法**的一次实测。他们不用积分球，而用：白色哑光背景 + Agfa IT8.7/2 灰阶靶（26 级）+ 一个内衬黑色长毛绒的纸盒当"绝对黑洞"。然后按 Imatest 的公式算 veiling glare 百分比。

与光晕有关的那一段在 **Methods and materials（靶与黑箱的构造）** 与 **Results and discussion（四支镜头 × 七档光圈的曲线）**。结论有两条对"光晕度量"很重要：①**光圈对 VGI 没有显著影响**（与 Wang 1994 的结论相反）；②**新镀膜（Nano Crystal）只把 VGI 降低约 0.7%**，肉眼几乎看不出。

## 光晕机制

机制与 001 相同（镜片间多次反射 + 表面散射 + 镜筒内壁散射），但这里多了一条**可操作的工程结论**：镜筒内壁加挡板（baffle）与清洁镜片能压掉"表面散射"那一项；剩下压不掉的是镜片间多次反射，只能靠镀膜。

测量公式（Imatest 定义，本文正文以文字给出，印刷公式为图片未能提取）：

```
V = ( L_black − L_black,ideal ) / ( L_white − L_black ) × 100 %
```

- `L_black`：黑箱孔洞处的像素值（最暗点）。
- `L_white`：由"最亮区域的 0.1–0.6 之间的像素"推断出的白电平（避免用饱和峰值）。
- `gamma`：由灰阶靶的参考值与实测值比对求出，用于把像素值变回线性。

发生在**镜头环**（本文不含传感器反射的分离，虽然 D700 有机身）。

## 量化

| 参数 | 值 | 含义 |
|---|---|---|
| 测试镜头 | Nikkor 35/2D、35/1.4G、85/1.8D、85/1.4G | 两支焦距 × 两种镀膜 |
| 镀膜 | Super Integrated（D 系）vs **Nano Crystal**（G 系） | 唯一自变量 |
| 光圈档位 | **f/2, 2.8, 4, 5.6, 8, 11, 16** | 7 档，逐档测 |
| 85/1.8D 最低 VGI | **f/4** | 该镜头最优光圈 |
| 85/1.8D 峰值 | **f/5.6**（"drastically changed, reaching its maximum"） | 小光圈反而更差 |
| 85/1.4G 最低 / 峰值 | **f/8** / **f/2.8** | 与 1.8D 趋势不同 |
| 两种镀膜的最大差 | **0.7%** | 作者判为 "negligible" |
| 光圈的总趋势 | 无清晰趋势；"aperture did not affect veiling glare value significantly" | 与 Wang 1994 相反 |
| 场景照度均匀性 | 背景最大偏差 **10%**（相对靶心，Sekonic L-358 测） | 远严于 Imatest 允许的 20% |
| 黑箱尺寸 | **200 × 85 × 100 mm**，内衬黑色长毛绒 | "absolute black hole" |
| 背景板 | **70 × 45 cm**，300 g 哑光纸（ISO 12647-2 type 2） | 靶纸外扩约 2 倍宽高 |
| 相机设置 | ISO **200**，**1/250 s**，RAW → 无损 TIFF（dcraw） | 降噪、保留线性 |
| 拍摄距离 | **2 m**；三支 SB-900，两支 45° 侧打 | Imatest 未规定距离 |
| 分析软件 | Imatest 3.8 Master，Stepchart 模块 | 26 级灰阶 |
| 35 mm 的结果 | **不可用**（视角装不下整块背景，无法同时全清晰） | 方法的适用边界：短焦失效 |

## 画面符号

| 维度 | 描述 |
|---|---|
| 亮环 / 暗环 | 无环；黑箱孔被"填灰"，全画面提亮 |
| 单色 / 彩色 | 近中性；Nano 镀膜样本略偏冷（未量化） |
| 各向同性 / 方向性 | 各向同性（积分量），无方向信息 |
| 尺度 | 全画幅；单张 4256×2832 |
| 强度 | VGI 量级 **1–10%**（McCann & Rizzi 区间）；本文差异 **≤0.7%** |

## 原文引文

> "It was shown that presented method is not applicable for testing the lenses with short focal length and that the new generation of lenses, equipped with Nano crystal coatings are less susceptible to veiling glare. Aperture did not affect veiling glare value significantly."（Abstract）

> "In this case, smaller aperture leaded to the higher glare, but there was no clearly defined trend."（Results, 85 mm f/1.8D）

> "if order of the magnitude of these values is assessed, the biggest difference is only 0.7%, which can be characterized as negligible."（Results and discussion）

> "Veiling glare values for the most of commercial camera lenses are in the range of 1 to 10 %, depending on the lens and the aperture (McCann and Rizzi, 2006)."（Introduction）

## 如何复现

1. 造合成场景：`L = 1` 的均匀亮背景（覆盖全画幅 2 倍宽高），中心放 `0` 的黑箱孔（边长约画幅 1/20），旁边放 26 级灰阶条。
2. 加眩光：`L' = L + V·mean(L_white)`，`V = 1–10%`（按 001/002 的核做空间分布，不要只加常数）。
3. 用"黑孔像素 / 白场像素"反算 `V_meas`；若要模拟本文的对比，跑 `V = 3%` 与 `V = 2.3%` 两组，差异 0.7%。
4. 若要模拟光圈趋势：不施加光圈依赖（本文结论），或按 Wang 的"光圈越大 VGI 越大"做对照实验。
5. 管线位置：镜头环，RAW 线性域；测法本身在 sRGB 编码后读像素（与相机一致）。

## Caveats

- 印刷公式是图片，`pdftotext` 未提取；我给出的 `V` 公式是**按正文文字重建**的 Imatest 定义，不是原文排版。
- 四支镜头都是 **D700（12 bit RAW）**；现代 BSI 传感器与计算摄影的机内锐化会改变结论，不能直接迁移。
- 只测了 **85 mm** 能用的两组；**35 mm 全部作废**，所以"焦距影响"在本文里没有数据，只有"短焦此法失效"这一条定性结论。
- 0.7% 的镀膜差异在 **VGI 的测量不确定度附近**（Optikos 标称 0.1% 绝对精度，但本文未做不确定度分析）；"negligible" 是作者判断，不是统计检验。
- 本文的靶是**反射式**（打光拍摄），与透射式积分球不同；黑箱的"绝对黑"依赖长毛绒与箱深，实际残余反射未量化。
