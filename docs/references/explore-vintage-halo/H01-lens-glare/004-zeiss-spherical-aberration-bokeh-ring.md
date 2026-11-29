# 004 — 球差与焦外高光的亮环：Zeiss 的 bokeh 技术文档

| Field | Value |
|---|---|
| ID | `H01-lens-glare/004` |
| Title | Depth of Field and Bokeh |
| Author / Inventor | H. H. Nasse（Carl Zeiss Camera Lens Division） |
| Assignee | Carl Zeiss AG |
| Year | 2010（2011 英译流传版） |
| Type | technical doc（厂商技术白皮书） |
| Venue | Carl Zeiss Camera Lens Division, Technical Article |
| Identifier | —（无 DOI；Zeiss 官方 PDF） |
| URL | https://lenspire.zeiss.com/photo/app/uploads/2022/02/technical-article-depth-of-field-and-bokeh.pdf |
| Local copy | `_cache/H01-lens-glare-004-zeiss-nasse-dof-bokeh.pdf` |
| Access | open |
| Era covered | 1930s-2000s（文中以 Sonnar 1.5/50 ZM、Biotar 等历史镜头为例） |
| Halo mechanism | lens glare |

**一句话结论**: 球差欠校正使焦外弥散圆外缘被亮环包围（半径 0.1–0.6 mm），过校正反转，收小光圈即消失。

## 这篇文献讲的是什么（与光晕相关的部分）

这篇 70 余页的 Zeiss 技术文章前半讲景深公式（允许弥散圆、超焦距、格式换算），后半（约 pp. 36–42）专门讲**"bokeh"的物理来源**：球差如何让弥散圆的亮度分布从"均匀盘"变成"亮环盘"，以及过校正如何把它反转。与光晕直接相关的是 pp. 36–39 的球差小节（"This image defect is called spherical aberration"）与 pp. 40–42 的亮度剖面图。它是把"高光周围亮环"讲得最直白的工程文献。

## 光晕机制

理想镜头：从同一物点发出的所有光线交于**同一点**，焦外弥散圆是**亮度均匀的盘**。

真实镜头有球差：不同孔径带（zonal）的光线有**各自的交点**，且都在光轴上但位置不同。对简单正透镜，**边缘光线（marginal rays）的交点比近轴光线更靠近镜头**——这叫**球差欠校正（under-corrected）**。

后果（焦外、即背景一侧）：
1. 边缘光线在更靠近镜头处会聚，随后发散，落到像面时已经"越过"自己的焦点 → 它们落在**弥散圆的外圈**；
2. 内部光线落在**内圈**；
3. 于是**外圈亮、内圈暗**：弥散圆"外缘被一圈亮环包围"（clearly bordered by a bright ring）。
4. 在焦前（前景）一侧则相反：外圈暗、内圈亮，并且盘更小。所以同一支欠校正镜头**前景边缘发暗、背景边缘发亮**。

过校正（over-corrected）把符号反转：边缘光线交点在近轴焦点**之后**，于是**背景**变成"亮心暗边"、前景出现亮环。

另外两个叠加因素：
- **色差**：不同色光的焦点不同，绿光焦点最近，于是外缘出现"细绿边"；
- **光圈缩小**：把最外的孔径带切掉，球差突然变小（"reversal point" 被排除），亮环消失——这就是"收一档光圈 bokeh 变干净"的物理原因。

## 量化

| 参数 | 值 | 含义 |
|---|---|---|
| 孔径带高度 h | 0–25 mm（图轴） | 纵球差图的自变量：光线在光瞳上的高度 |
| 纵向球差 ds' | −0.25 … 0 mm（欠校正示例） | 边缘光线相对近轴焦点的偏移 |
| 边缘光线"越过"点 | 近轴焦点前 **0.4 mm** | 该处边缘光线追平内部光线 → 环最亮 |
| 弥散圆半径 | 0.1 … 0.6 mm | 背景弥散圆随离焦增大 |
| 亮度偏差 | 约 −1 … 0 EV（图轴） | 边缘相对理想均匀盘的亮度差；离焦越大偏差越小 |
| 光圈档位 | 全开 → 收一档 | 收一档即把球差反转点排除，环消失 |
| 弥散圆判据 | 允许弥散圆（格式相关） | 景深公式用，不是光晕阈值 |

## 画面符号

| 维度 | 描述 |
|---|---|
| 亮环 / 暗环 | **亮环**（背景弥散圆外缘）；前景则是外缘变暗、中心亮。过校正反转 |
| 单色 / 彩色 | 基本单色亮度环；外缘常带**细绿边**（绿光焦点最近） |
| 各向同性 / 方向性 | 各向同性（旋转对称）；环的宽度随视场与孔径带变化 |
| 尺度 | 弥散圆半径 0.1–0.6 mm（35 mm 格式像面）；亮环宽度约为半径的百分之几到十几 |
| 强度 | 边缘相对理想盘最多亮约 1 EV；"光晕"（halo）即外圈亮带 |

## 原文引文

> "This image defect is called 'spherical aberration.'"（p. 36）

> "the circle is smaller in front of the focal point and is clearly bordered by a bright ring around the outside."（p. 37）

> "There are so many rays that overlap in this zone of intersection that a ring with increased brightness results. This means that the circle of confusion is not a disk with homogenous brightness."（p. 37）

> "Because the outside rays form a halo surrounding the spot where the inner rays form a small image point, the contrast is reduced."（p. 37）

> "On the outside, the circle of confusion has a thin green border because on the outside we see the rays of light whose focal point is closest to the lens."（p. 37）

## 如何复现

1. 点光源放在**背景**（远离焦平面），取弥散圆半径 `r_c` 由景深公式给出（`r_c = f²/(N·s)` 量级）。
2. 把弥散圆内的亮度写成半径的函数：`B(ρ) = 1 + k·(ρ/r_c)^p`，`p≈2–4`；欠校正取 `k>0`（外缘亮），过校正取 `k<0`（外缘暗）。`k` 的幅度按 1 EV 标定，即 `k ≈ 1`（以 2 为底的对数域）。
3. 环宽 `w_ring ≈ 0.05–0.15·r_c`；环外亮度迅速回落（不是无限延伸的辉光）。
4. 收小光圈：把 `k` 乘以 `(N_0/N)^2`（球差随孔径带截断而下降），`N` 为 F 数；收一档 `k→0`。
5. 色边：在 R/G/B 三个通道用不同 `r_c`（绿最短），叠加后外缘偏绿。
6. 管线位置：镜头 PSF 的一部分，属于"焦外/近焦高光"的渲染；对数字合成，等价于对高光做一次"亮环核"卷积，而不是高斯模糊。

## Caveats

- 本文是**厂商技术文章**，不是同行评议论文；数值（0.4 mm、0.1–0.6 mm）来自具体 Zeiss Sonnar/Biotar 示例，不可直接搬到其他镜头。
- **没有讨论彗差（coma）**：grep 全文无 "coma"；彗差造成的"彗星状/单侧拖尾"需另找文献，本笔记不覆盖。
- 亮环幅度只用 EV 图给出，原文没给"环/盘"的精确强度比；本笔记的 `k≈1 EV` 是从图轴刻度推断。
- 环的绝对宽度取决于球差校正程度与光圈，原文用"mild/strong under-correction"定性分级，没有给出统一公式。
- 结论对**大光圈**最明显；f/5.6 以下多数镜头已看不出亮环，这与老镜头（多为 f/2.8–f/4 全开）的实际观感需要分开看。
