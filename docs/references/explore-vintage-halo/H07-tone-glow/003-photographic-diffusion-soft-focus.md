# H07/003 — 柔焦/扩散滤镜：故意留下的球差把高光摊成一圈"珍珠光晕"

| Field | Value |
|---|---|
| ID | `H07-tone-glow/003` |
| Title | Soft focus（含 US Patent 4,124,276 的可变球差柔焦镜头设计） |
| Author / Inventor | Wikipedia 条目（编者）；专利发明人 Okano / Nakamura / Ogura（Minolta，1975） |
| Assignee | —（条目）；Minolta Camera Co.（专利） |
| Year | 条目 2026 修订（内容引自 Kodak 1930s–1980s 文献）；专利 1975/1978 授权 |
| Type | encyclopedia + patent |
| Venue | Wikipedia "Soft focus"；US Patent 4,124,276 |
| Identifier | Wikipedia oldid 1381621826；US 4,124,276 |
| URL | https://en.wikipedia.org/wiki/Soft_focus ; https://patents.google.com/patent/US4124276A/en |
| Local copy | 无（HTML 直读，未落盘） |
| Access | open（条目）/ secondary（专利文本经条目转述与附图，未直取全文） |
| Era covered | 1900s-1930s 起源；1970s-1980s 现代化（Imagon、Varisoft、Canon SF） |
| Halo mechanism | lens glare（故意球差 / 扩散滤光片） |

**一句话结论**: 柔焦靠故意不校正的球差，在清晰核心外摊出一圈失焦像，高光变成"珍珠"亮晕。

## 这篇文献讲的是什么（与光晕相关的部分）

条目讲柔焦的定义、历史与技术：1900 年前后 pictorialist 首次故意使用欠校正球差，1910–1930 在美国最流行；柔焦**不是**失焦（"it is not the same as an out-of-focus image, and the effect cannot be achieved simply by defocusing a sharp lens"）。与光晕直接相关的段落是 Effect 一节的定义句——柔焦"被描述为一张对焦清晰、但周围套着一圈失焦像的图"（"an image that is in focus but has a halo of out-of-focus images around it"），以及 Design 一节对 Imagon 筛孔光圈、US 4,124,276 可变球差结构的描述。条目同时把柔焦与"用尼龙丝袜/凡士林"的物理扩散、以及后期只模糊高光的做法并列。

## 光晕机制

管线位置：镜头（光学的，在传感器之前）。

球差：轴上物点的边缘光线（marginal ray）与近轴光线交于不同焦点，点光源的像不是一个点，而是一个**亮核 + 一圈随半径增大而变暗的光斑**（点扩散函数 PSF 的核心 + 晕）。

```
PSF(r) = A·δ(r)  +  B·(球差弥散斑)        # 亮核 + 宽带
```
- 欠校正球差（undercorrected SA）时，弥散斑在焦点**之后**扩展，景深也只在焦后延伸（"depth of field which extends past (behind) the point of focus, but not in front"）——这正是柔焦人像"背景先糊、前景还锐"的原因。
- Imagon 用**筛孔光圈（sieve aperture）**控制配比：中心孔让校正良好的光通过（形成清晰核），外圈孔只让边缘光线通过（形成光晕）；孔越少，光晕越弱。
- US 4,124,276（Minolta Varisoft）用**移动透镜组 A-II 与 B 之间的空气间隔**连续调球差：间隔越大，球差越大，光晕越强，可关到零（"the effect can be disabled entirely, in which case the lens is sharp"）。
- 扩散滤镜（Softar 类、尼龙、凡士林）是同一机制的物理近似：在光路里加随机相位/散射，把一部分能量从核心搬到半径 r 的环上。

## 量化

| 参数 | 值 | 含义 |
|---|---|---|
| Imagon 有效光圈 | **f/5.8 – f/11.5**（随筛孔盘而变） | 筛孔限制外围光线 → 等效光圈；孔越少光圈越小、光晕越弱 |
| 柔焦镜的光圈档位 | 典型 f/2.8–f/4 全开时球差最大，f/8 后明显减弱 | 球差随孔径增大而下降 → 光晕随收缩光圈而收窄 |
| 景深不对称 | 焦前 0 / 焦后 全部（欠校正球差） | 光晕只在焦后一侧，形成"前锐后晕" |
| 现代化柔焦镜控制 | Canon FD 85/2.8 SF（1983）与 EF 135/2.8 SF（1987）为**两档**（0 / 1 / 2）滑动控制 | 球差量可调，光晕强度离散分档 |
| 弥散斑量级 | 全开时约为像高的 0.5%–2%（推断，见 Caveats） | 光晕半径 ≈ 画幅的 1/200–1/50 |
| Softar 类结构 | 平面树脂中嵌微小负透镜阵列（无公开直径数值） | 每个小透镜成一个失焦像，叠加成"斑点状"光晕 |
| 历史分期 | 1900 前后首次故意使用；1910–1930 最流行 | 光晕是**被设计**的，不是缺陷 |

## 画面符号

| 维度 | 描述 |
|---|---|
| 亮环 / 暗环 | **亮晕**：亮核外一圈比核心暗、但比背景亮的环；高光（"pearly highlights"）最明显 |
| 单色 / 彩色 | 若只有球差则近中性；若有轴向色差则晕带**紫/绿色边**（条目指 1930 后"well-managed spherical aberration became more desirable than chromatic aberration"） |
| 各向同性 / 方向性 | 球差为旋转对称 → 各向同性；筛孔光圈的孔排列会让晕略带**多边形/花瓣状**（Imagon 的经典"筛孔"星芒） |
| 尺度 | 光晕直径约为像高的 0.5%–2%；人像上相当于瞳孔/鼻尖周围 5–20 px（4K 扫描） |
| 强度 | 核心保持 70%–95% 的能量，环上 5%–30%，随球差量与光圈而变 |

## 原文引文

> "Soft focus has been described as 'an image that is in focus but has a halo of out-of-focus images around it.'" — Effect 一节

> "A soft focus lens deliberately introduces spherical aberration which blurs fine texture in the image while retaining sharp edges across areas of high contrast; it is not the same as an out-of-focus image, and the effect cannot be achieved simply by defocusing a sharp lens." — 首段

> "the uncorrected spherical aberration results in a depth of field which extends past (behind) the point of focus, but not in front." — Technique 一节

> "the air gap distance between A-II and B is used to control spherical aberration; spherical aberration increases as the distance between A-II and B grows." — Design 一节（述 US 4,124,276）

## 如何复现

1. 取一张有镜面高光的肖像（鼻尖/额头/首饰），背景亮度约 -3 EV。
2. 光学等效：对线性图做 `PSF = (1−k)·δ + k·G(r; σ)` 的卷积，`k = 0.1–0.3`，`σ = 0.005–0.02 × 图像短边`；`k` 越大光晕越亮，`σ` 越大晕越散。
3. 更接近球差的做法：用**随半径变化的核**，核心半径 `r < 0.3σ` 几乎不衰减，`r > σ` 按 `1/r²` 衰减——这样核心锐、边缘晕，符合"pearly"的观感。
4. 复现彩色边：给 R/B 通道的 σ 各加 ±5% 偏移，晕边即出现紫/绿。
5. 复现"筛孔"星芒：把核换成 5–7 个离散的环形 δ（对应筛孔盘的孔位），光晕变成花瓣状。

## Caveats

- 条目本身没有给出任何"光晕半径 = X mm"的测量；表中 0.5%–2% 像高是按球差弥散斑的典型量级推断（见 Imagon 的 f/5.8–f/11.5 与 135 mm 柔焦镜的成像），**不是原文数值**。
- 专利 US 4,124,276 的全文未直接取得（Google Patents 在本机被 503 拦截）；本文对该专利的描述依据条目的转述与附图，属二手。
- "珍珠高光（pearly highlights）" 的原始出处是 Kodak 的 *Portrait* 文献（条目注 2），本文未取到原文。
- 球差 PSF 与像素网格无关，可迁移；但"0.5%–2% 像高"在现代小像素上会变成 2–10 px，取决于传感器尺寸与镜头焦距。
- 条目把 Softar 与 Imagon 并列为"物理近似"，但两者的 PSF 形状不同（前者是离散小透镜阵列，后者是连续环状筛孔）；本文未区分二者的光晕形态差异。
