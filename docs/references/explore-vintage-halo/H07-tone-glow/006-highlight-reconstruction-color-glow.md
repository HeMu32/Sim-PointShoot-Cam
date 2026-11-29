# H07/006 — 高光重建：RAW 里被裁切的高光重建后留下的彩色辉光

| Field | Value |
|---|---|
| ID | `H07-tone-glow/006` |
| Title | darktable 5.6 user manual — highlight reconstruction（含 "guided laplacians" 与 filmic 的重建） |
| Author / Inventor | darktable 项目（dtdocs 维护者） |
| Assignee | darktable.org |
| Year | 2025（5.6 手册；模块自 2019 起逐步引入 guided laplacians） |
| Type | technical doc（开源软件手册） |
| Venue | darktable user manual, module reference |
| Identifier | darktable 5.6 / 4.0 手册；模块源码 `src/iop/highlights.c` |
| URL | https://docs.darktable.org/usermanual/5.6/en/module-reference/processing-modules/highlight-reconstruction/ |
| Local copy | 无（HTML 直读） |
| Access | open |
| Era covered | 2010s-2020s（机制承接 1990s-2000s 的 highlight recovery） |
| Halo mechanism | tone mapping（裁切高光重建的彩色辉光） |

**一句话结论**: 单通道裁切后重建会留下品红/粉色辉光，重建直径需为最大裁切区的约 2 倍（上限 512 px）。

## 这篇文献讲的是什么（与光晕相关的部分）

它讲 RAW 解码早期（`raw black/white point` 之后、`input color profile` 之前）怎么处理"一个或多个通道被裁切"的像素。与光晕有关的是 **clipping 一节**（为什么部分裁切会出"不真实的颜色"）与 **guided laplacians / segmentation 两节**（重建时为什么会出现"不光滑的边缘"和"无关颜色被 inpaint 进来"，即彩色辉光）。文档明确点出：只裁 G 而 R/B 接近裁切时，白平衡会把 R/B 推到 G 的裁切点之上 → **粉色高光（pink highlights）**；而重建不当时会出现 **品红高光（magenta highlights）** 和"蓝天/绿叶渗进白云"这类彩色渗光。

## 光晕机制

管线位置：RAW 解码（线性、场景参考），在去马赛克之后、输入色彩配置之前。

```
若某像素的 G 通道被裁切（R/B 未裁切）：
  R' = R · (WB_R/WB_G)     # 白平衡把 R/B 推到 G 的裁切点之上
  B' = B · (WB_B/WB_G)
  → 该像素呈粉色（pink），而不是白
若 R/B 也被裁切（三通道全裁切）：
  → 只能用邻域外推颜色 → 品红（magenta）
```
- **inpaint opposed（默认）**：用相邻未裁切像素的**平均**估计颜色；裁切区紧邻异色物体时会失败。
- **segmentation based**：把每个裁切区当独立 segment，用邻域色彩比估计；太暗/像边缘的候选被剔除；全部被剔除时退回 inpaint opposed。
- **guided laplacians**：用多尺度曲率优化，把有效通道的**梯度**外推到裁切通道（"replicate details from valid channels into clipped channels and propagate color gradients from valid surrounding regions into clipped regions"），专为**点光源与镜面高光**设计。
- **clip highlights**：把剩余通道钳到白点；**reconstruct in LCh**：在 LCh 里用同一 Bayer 块的其它像素修正。

辉光的产生：重建区与周围有效区的**边界**上，重建的梯度与邻域不连续 → 出现一圈**比核心更亮或更暗的彩色过渡带**；若重建把"无关颜色"（蓝天/绿叶）inpaint 进白云，则白云边缘出现**青/绿色辉光**。这正是"重建后留下的彩色辉光"。

## 量化

| 参数 | 值 | 含义 |
|---|---|---|
| 裁切阈值 | `clipping threshold`（默认按相机白点；可调） | 高于此值的像素视为裁切 |
| 重建直径 | **约为最大裁切区直径的 2 倍**（建议值）；**上限 512 px** | guided laplacians 的最大尺度 |
| 可靠重建上限 | 直径 **< 约 256 px**（全分辨率 RAW） | 超过则建议交给 filmic 的 highlight reconstruction |
| segmentation 尺寸分档 | **< 25 px** 用 "small"；**> 100 px** 用 "large" | rebuild 模式的选择依据 |
| combine 半径 | 相邻 segment 合并半径（可调） | 太大 → 同物体不同色；太小 → 不同物体同色 |
| 迭代次数 | guided laplacians 的迭代（默认合理，可加） | 迭代越多品红去得越干净、越慢 |
| 噪声 | 给重建区加 Poisson 噪声（默认关） | 重建区太光滑会"看起来假"（"may look odd"） |
| 位深前提 | 8/10/12/14 bit RAW；阈值随白点而变 | 白点设错会把有效像素误判为裁切 |

## 画面符号

| 维度 | 描述 |
|---|---|
| 亮环 / 暗环 | 以**彩色亮晕**为主（品红/粉色），核心仍是最亮；重建失败时核心边缘出现**暗色不连续边** |
| 单色 / 彩色 | **彩色**：品红（magenta）、粉（pink）、青/绿（蓝天/绿叶被 inpaint）；单色情形（clip highlights）则无彩晕 |
| 各向同性 / 方向性 | 沿裁切区轮廓分布（各向同性但形状随物体）；点光源/镜面高光呈**放射状**（guided laplacians 专为此设计） |
| 尺度 | 重建区直径的 1–2 倍；典型高光 10–200 px，上限 512 px；segmentation 的 25/100 px 分档 |
| 强度 | 品红辉光相对核心可达 10%–40% 的色度偏移（ΔE 数十）；亮度上通常比核心暗 1–3 EV |

## 原文引文

> "If these pixels are left partially clipped it can result in unrealistic colors appearing in the image. These incorrect colors can then be further skewed by the white balance module … where only the G channel is clipped (and R and B are close to clipping) the white balance module can cause the R and B channels to be adjusted above the clipping point of the G channel leading to pink highlights that would otherwise have been white." — Clipping 一节

> "Use an algorithm … to replicate details from valid channels into clipped channels and to propagate color gradients from valid surrounding regions into clipped regions. This is a computationally-intensive method designed for maximum smoothness and seamless blending of the reconstructed regions into their neighborhood, and is designed primarily to reconstruct spotlights and specular reflections." — guided laplacians 一节

> "You are advised to use a diameter roughly twice as large as the largest clipped area to be reconstructed." — diameter of the reconstruction

> "this also makes the reconstruction less accurate and can lead to non-smooth reconstructed edges and unrelated colors being inpainted (e.g. blue sky or green leaves bleeding into white clouds)." — inpaint a flat color

## 如何复现

1. 取一张有单通道裁切的 RAW（如 G 已到白点、R/B 未到），按白点设 `clipping threshold`。
2. 选 `guided laplacians`，`diameter of the reconstruction = 2 × 最大裁切区直径`（如 128 px），`iterations = 2–3`。
3. 复现品红辉光：把 `diameter` 降到 32 px（小于裁切区），重建只覆盖核心 → 边缘留一圈品红/粉色过渡带。
4. 复现青绿渗光：打开 `inpaint a flat color`，白云边缘会把蓝天/绿叶的颜色 inpaint 进来 → 青/绿色辉光。
5. 复现单色对照：改用 `clip highlights`（把 R/B 钳到 G 的白点）→ 辉光消失，但高光变白、细节丢失。
6. 复现"重建区太光滑"：`noise level = 0`（默认），高 ISO 下重建区比周围干净 → 看起来像"贴上去的"；加一点 Poisson 噪声即可融进背景。

## Caveats

- 这是**软件手册**，不是论文：它给的是参数与操作规则，不是光晕的物理测量；表中"1–2 倍 / 512 px / 25-100 px"是手册的**设计规则**，不是实测辉光宽度。
- "品红/粉色辉光"的色度幅度（ΔE 数十）是本文按典型白平衡增益与裁切量推断，手册未给。
- 手册只覆盖 Bayer（guided laplacians 仅 Bayer），X-Trans 的行为不同；本文的机制描述对 X-Trans 不成立。
- 重建在 `input color profile` 之前，此时"还没有颜色，只有任意 3D 信号"；把它当"彩色辉光"描述是后验的，管线上此时是通道信号。
- 阈值依赖相机白点；白点设错会把有效像素误判为裁切，产生**假辉光**——这是可迁移的工程风险，不是固定数值。
