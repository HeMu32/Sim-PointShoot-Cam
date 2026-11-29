# 002 — GSF 的测量与衰减：点源扫描法、20 f-stop 动态范围

| Field | Value |
|---|---|
| ID | `H08-measurement/002` |
| Title | Veiling Glare in High Dynamic Range Imaging（+ Optikos LensCheck GSF 测量规程） |
| Author / Inventor | Eino-Ville Talvala, Andrew Adams, Mark Horowitz, Marc Levoy |
| Assignee | Stanford University（论文）；Optikos Corp.（仪器文档） |
| Year | 2007（论文）/ 2020-2022（Optikos） |
| Type | conference（SIGGRAPH 2007）/ technical doc |
| Venue | ACM SIGGRAPH 2007, Trans. Graphics 26(3), Art. 37；Optikos LensCheck 白皮书 |
| Identifier | DOI 10.1145/1276377.1276424 |
| URL | https://graphics.stanford.edu/papers/glare_removal/ ；https://www.optikos.com/blog/stray-light-measurement-on-lenscheck-lens-measurement-systems/ |
| Local copy | `_cache/H08-measurement-002-talvala-glare.pdf`；`_cache/H08-measurement-002-optikos-gsf.pdf` |
| Access | open（Stanford 作者页）/ open（厂商白皮书） |
| Era covered | 2000s |
| Halo mechanism | lens glare |

**一句话结论**: GSF 用点源扫描测出，中心瓣迅速衰减、弥散底约比峰值低 20 f-stop（≈10⁻⁶），20D 比 A640 少约 4 档。

## 这篇文献讲的是什么（与光晕相关的部分）

Talvala 等做的是**把 GSF 当成可测的二维函数**：用 LED 点光源在全黑环境里扫过视场，用多曝光 HDR 合成把 GSF 的动态范围吃下来，得到三台相机（Canon 20D + 28–135 mm f/8、Canon A640、Stanford Multi-Camera Array 单瓦片）的 GSF 曲面。与光晕有关的那一段在 **§4 之前的三段（Figure 3/4 的描述）**：他们不仅量了"多暗"，还量了**衰减的形状**——中心瓣、六边形光圈鬼影、衍射条纹、弥散底。

Optikos 的白皮书给的是同一件事的**工业测法**：ISO 9358 框架下，准直光源 + 旋转台设定入射角，像面扫描仪逐点平移，输出"归一化强度 vs 位置"曲线。

## 光晕机制

GSF 是"点光源在像面的响应"，把镜头当作线性 shift-invariant 系统：

```
r(x) = (s * gsf)(x) = Σ_u s(u) · gsf(x - u)
```

实测 GSF 分解成两段：

```
gsf(r) = a·δ(r) + b(r)
```

`a·δ` 是直接成像（几何像），`b(r)` 是眩光翼。`b` 再拆成"近场高频核（光圈鬼影/衍射条纹）+ 远场低频雾"。Talvala 明确说眩光**同时含高频与低频成分**：靠近亮边的陡降给出高频，远处平滑给出低频。

发生在**镜头环**；传感器 blooming 不在 GSF 内（Optikos 与 Talvala 都强调 lens-only）。

## 量化

| 参数 | 值 | 含义 |
|---|---|---|
| Canon 20D 弥散底 | 比点源峰值暗 **20 f-stop**（≈2⁻²⁰ ≈ 10⁻⁶） | 全画面均匀雾的相对强度 |
| 20D vs A640 | 20D 总眩光比 A640 **少约 4 档**（约 16×） | 镜头表面数/镀膜质量的直接后果 |
| A640 鬼影结构 | **3×3 网格**鬼影环绕点源 | 多片镜组的寄生像（parasitic image） |
| 相机阵列瓦片 | 噪底只能撑到 **10 f-stop** | 便宜镜头 GSF 被噪声淹没 |
| 测量动态范围 | 曝光 **30 s ～ 1/8000 s** | 覆盖 GSF 全动态范围所需的曝光栈 |
| 测量角度 | **0° 与 15°**（Optikos 典型曲线） | GSF 随入射角变化；标准可测多角度 |
| Optikos 系统动态范围 | 相对强度低到 **10⁻⁵** | HDR CCD + 曝光算法；GSF Kit 标称 "better than 10⁻⁵" |
| 寄生像个数 | **[2n² − n]**，n = 镜片数 | 9 片 → **153** 个寄生像（McCann 引 Sowerby） |
| GSF 归一化 | 单位总通量，单位 **m⁻²** | 与 ISO 9358 §2.4 一致 |

## 画面符号

| 维度 | 描述 |
|---|---|
| 亮环 / 暗环 | 亮：点源周围的亮雾 + 离散鬼影亮斑；鬼影可呈六边形（光圈形状） |
| 单色 / 彩色 | 鬼影常带镀膜色偏（绿/紫）；弥散雾近中性 |
| 各向同性 / 方向性 | 弥散翼各向同性；鬼影/衍射条纹沿光圈多边形边方向，六重对称 |
| 尺度 | 中心瓣 1–3 px；鬼影 10–200 px；雾延伸到全画幅 |
| 强度 | 峰值 1 → 10⁻²（1–10 px）→ 10⁻⁴（100 px）→ 10⁻⁶（全幅底） |

## 原文引文

> "For the Canon 20D, the uniform glare is 20 binary orders of magnitude (or 20 f-stops) dimmer than the point source."（§4.1 前的测量描述，Figure 4 段）

> "The central lobe of glare falls off rapidly, and the scene-wide diffuse veiling glare is very dim."（同段）

> "the steep falloff in glare magnitude around a bright region evident in the figures gives glare a high frequency component near sharp luminance edges. However, in regions farther away from bright sources, glare is smooth."（同段）

> "OpTest systems use a combination of high-dynamic range CCD cameras and exposure algorithms that allow characterization of image artifacts with relative intensities down to 10-5."（Optikos, GSF limitations 节）

## 如何复现

1. 建核：`k(r) = (1-ΣA_i)·δ(r) + Σ_i A_i·G_σi(r)`，`G_σ` 为归一化二维高斯。
2. 定标：令 `ΣA_i = VGI`（001 的标量），并让 `σ_i` 覆盖 **1–2 px / 10 px / 100 px / 半幅** 四个尺度，使 `k` 的翼在 10 px 处约为 `10⁻²`、100 px 处约为 `10⁻⁴`、全幅底约为 `10⁻⁶`。
3. 在高光中心额外叠加**光圈形状的鬼影**：把光圈多边形（6 或 9 边）缩放 0.3–0.6 倍，做镜像翻转，乘以 `10⁻³`～`10⁻²`。
4. 在**线性域**卷积，再走后续管线；不要在 gamma 后卷积，否则 10⁻⁶ 的底会被压成 0。
5. 度量验证：对合成图取单点高光，`GSF_meas(r) = I(r)/ΣI`，画 log-log 曲线，读 1/10/100/1000 px 处的值。
6. 管线位置：镜头阶段，RAW 线性域，先于去马赛克与色调映射。

## Caveats

- "20 binary orders of magnitude (or 20 f-stops)" 是原文措辞，**20 f-stop = 2⁻²⁰ ≈ 9.5×10⁻⁷**；不要读成 20 个十进制数量级（那是 10⁻²⁰）。
- Talvala 的 20D 数据是 f/8、28 mm 单一条件；光圈、焦距改变时 GSF 形状改变（原文自己说 GSF 随视场变化，"no one gsf will work for the entire image"）。
- GSF 是**镜头**的；相机（含传感器）的总眩光可显著更大，Optikos 明确警告 "these two tests can produce very different results"。
- Optikos 的 10⁻⁵ 是**仪器能力**（能测到多低），不是镜头指标；不要把它当成典型镜头的 GSF 底。
- 数值衰减曲线在原文里是**图**，正文只给措辞；上面 10⁻²/10⁻⁴/10⁻⁶ 的三点是我按 "20 f-stop 底 + 中心瓣迅速衰减" 内插的**推断**，不是逐点读数。
