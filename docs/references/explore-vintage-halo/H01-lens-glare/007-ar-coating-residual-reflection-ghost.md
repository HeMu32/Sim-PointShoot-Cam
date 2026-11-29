# 007 — 残余反射与鬼像：AR 镀膜把鬼像压到 10⁻⁴ 量级

| Field | Value |
|---|---|
| ID | `H01-lens-glare/007` |
| Title | Ghost Image Reduction in Lens Systems with Nano-Structured AR-Coatings（应用说明） |
| Author / Inventor | Synopsys Optical Solutions Group |
| Assignee | Synopsys, Inc.（案例为 Canon EF 24 mm F1.4L II USM） |
| Year | 2019 |
| Type | technical doc（厂商应用说明/会议报告） |
| Venue | Synopsys CODE V / LightTools / RSoft 技术报告 |
| Identifier | —（无 DOI） |
| URL | https://www.synopsys.com/content/dam/synopsys/photonic-solutions/documents/pdf-demos/ghost-image-reduction-lens-systems.pdf |
| Local copy | `_cache/H01-lens-glare-007-synopsys-ghost-ar-coating.pdf` |
| Access | open |
| Era covered | 2000s-2010s（数码时代的镜头镀膜） |
| Halo mechanism | lens glare |

**一句话结论**: 残余反射率决定鬼像亮度：MgF₂ 1.33%→0.2%，探测器 36%，鬼像 1.2×10⁻⁴（约 3000 倍弱），符号是彩色小亮斑+雾。

## 这篇文献讲的是什么（与光晕相关的部分）

这是一份 Synopsys 的应用说明，讲**如何用 CODE V 的鬼像分析（@GHOST/GHO）+ LightTools 的 Monte Carlo 杂光仿真**把一个手机镜头里的鬼像找出来，再用**亚波长结构（纳米锥/纳米金字塔）镀膜**把它压下去。与光晕直接相关的是 "Ghost Images"（鬼像来自光路中两个面的多次反射）、"Reflection off the Detector Structure"（探测器自身 36% 反射）、"Effect of the Cover Plate"（MgF₂ 1.33% → 0.2% 使 halo 大幅下降）与 "Ghost Image Reduction"（1.2×10⁻⁴ → 4.3×10⁻⁵）。它给出了本 cluster 里最直接的**"镀膜残余反射率 → 鬼像相对亮度"**链条。

## 光晕机制

鬼像 = **两次反射**（偶次反射）后仍回到像面的光：

```
光源 → 面 i（反射率 R_i）→ 面 j（反射率 R_j）→ 传感器
I_ghost / I_main ≈ R_i · R_j · T_rest · (几何集光比)
```

- `R` 由镀膜决定：未镀膜玻璃的菲涅耳反射约 **4.25%/面**；单层 MgF₂ 约 **1.33%**；多层/纳米结构可到 **0.2%**。
- 所以两面 1.33% 的鬼像 ≈ `0.0133² ≈ 1.8×10⁻⁴`，与文中的 **1.2×10⁻⁴** 同量级；把一面换成 0.2% → `0.0027×...` 再乘几何因子，得 **4.3×10⁻⁵**。
- 传感器/盖板是高反射面：CMOS 表面反射率 **36%**，它把光反射回镜头、再被某个面反射回传感器 → **盖板鬼像 3.3×10⁻⁴**。这就是"大面积杂光/雾状 halo"的来源（"Much of the large area stray light seen around the primary image is due to the wide-angle reflection from the detector reflecting back off the two flat, coated surfaces of the cover plate"）。
- 反射率随波长变化（镀膜干涉）→ 鬼像带颜色；反射率随入射角变化 → 鬼像只在某些视场角出现。

## 量化

| 参数 | 值 | 含义 |
|---|---|---|
| 未镀膜玻璃反射率 | **4.25%**/面（可见光） | 菲涅耳反射，n≈1.5 |
| 单层 MgF₂ 残余反射 | **≈1.33%**（法向） | 四分之一波长单层膜，仍太高 |
| 改进镀膜 | **0.2%**（法向） | 文中"upgrading the coating … to reflect 0.2%" |
| 探测器反射率 | **36%**（550 nm，法向） | 盖板鬼像的第二个反射面 |
| BSDF 总反射 | **≈36%**（法向，550 nm） | 其中 30% 朗伯、70% 高斯（σ=15° 半宽） |
| 面 #12 鬼像（标准四分之一波长 AR） | **1.2×10⁻⁴**，约 **3000 倍**弱于主像 | CODE V GHO 结果 |
| 盖板鬼像（标准 AR） | **3.3×10⁻⁴**，约 **1000 倍**弱 | 大面积 halo |
| 面 #12 加纳米结构 | **4.3×10⁻⁵**，约 3 倍更弱，约 **8000 倍**弱于主像 | 亚波长结构把 R 从 1.33% 压到 0.2% |
| 盖板加纳米结构 | **1.4×10⁻⁴**，>2 倍更弱 | 盖板鬼像被压一半 |
| 入射角范围 | 0°–10°（示例光源 10°） | 大角度时盖板反射最明显 |
| 设计波长 | 550 nm；镜头 656/589/434 nm | 镀膜与探测器 BSDF 的参考波长 |

## 画面符号

| 维度 | 描述 |
|---|---|
| 亮环 / 暗环 | 鬼像是**亮斑/亮环**，可带"环状"轮廓（光圈形状的像）；大面积盖板鬼像是**雾状亮区**（halo） |
| 单色 / 彩色 | 彩色。镀膜反射率随 λ 振荡 → 鬼像偏绿/紫/品红；不同波长的鬼像位置因色散略错开 |
| 各向同性 / 方向性 | 鬼像位置由两面的曲率中心连线决定 → **沿光源与光轴连线方向**排列；盖板雾近似各向同性 |
| 尺度 | 鬼像可小到几十像素、大到覆盖像幅；盖板 halo 为大面积（视场角的量级） |
| 强度 | 面鬼像 10⁻⁴–10⁻⁵（相对主像）；盖板鬼像 3.3×10⁻⁴；未镀膜老镜头可达 10⁻³–10⁻² |

## 原文引文

> "Ghost images arise from multiple reflections off of surfaces in the primary optical path … Light is then re-imaged back onto the image plane. If that light is near focus, then the resulting ghost image can be substantial."（Ghost Images）

> "The single layer MgF₂ coating on these flat surfaces gives a ~1.33% reflectivity at normal incidence. This, coupled with the 36% reflectivity of the detector is much too high. By upgrading the coating on the cover plate to reflect 0.2% we can achieve a substantial reduction in the halo."（Effect of the Cover Plate）

> "With standard quarter-wavelength AR-coating on lens surface #12, the ghost image from it is at the level of 1.2x10-4, ~3000 time weaker than the main image"（Ghost Image Reduction）

> "With lens surface #12 textured, the ghost image from it is suppressed to the level of 4.3x10-5, about 3x weaker than before, ~8000 weaker than the main image"（Ghost Image Reduction）

## 如何复现

1. 取镜头处方（面数 n、每面曲率半径、间隔、玻璃 nd/vd、光阑位置），标出每个面的孔径与镀膜反射率 `R_i(λ,θ)`。
2. 枚举双反射对 (i,j)：`I_ghost = I_src · R_i · R_j · T_rest · Ω_j/Ω_pupil`；只保留共轭像落在像面附近的对。
3. 求该对的共轭像位置与放大率：`1/s' = 1/f_ij − 1/s`（两面组合的等效焦距），鬼像直径 `d_g = |m| · D_pupil`。
4. 颜色：在 400–700 nm 内以 5–10 nm 步长重复 1–3，按 `R(λ)` 加权叠加。
5. 盖板 halo：把探测器当作 `R=36%` 的朗伯+高斯混合反射面（30% 朗伯 / 70% 高斯 σ=15°），做一次 Monte Carlo，统计回到像面的照度分布。
6. 管线位置：镜头/光圈与传感器之间；对数字合成，等价于在强光源处叠加一个"小尺寸彩色亮斑 + 大面积低幅雾"的加性层。

## Caveats

- 这是**厂商应用说明**，不是同行评议论文；数值来自 Canon EF 24 mm F1.4L II USM 这一个处方，不能当作通用常数。
- 1.2×10⁻⁴、3.3×10⁻⁴ 是**CODE V 的一阶鬼像分析**（"based on a first-order analysis for the on-axis field so accuracy may be limited for highly aspheric or off-axis systems"），离轴与强非球面时偏差可能很大。
- 纳米结构镀膜（SWC/纳米锥）是 2010s 的技术，**1930s–1990s 的老镜头只有单层 MgF₂ 或未镀膜**，其鬼像应按 1.33%–4.25% 估算，比本文的 10⁻⁴ 高 1–2 个数量级。
- 文中把 30% 朗伯 + 70% 高斯（σ=15°）当作探测器 BSDF 的模型，这是拟合值，不是实测 BRDF。
- 鬼像的"环"来自光圈形状与衍射，本文的几何追迹不含衍射振铃；要得到彩色细环需叠加 003/006 的衍射项。
