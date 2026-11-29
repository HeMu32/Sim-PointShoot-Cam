# 003 — 多次内反射的鬼像路径与光圈形状（Hullin et al. 2011）

| Field | Value |
|---|---|
| ID | `H01-lens-glare/003` |
| Title | Physically-Based Real-Time Lens Flare Rendering |
| Author / Inventor | Matthias B. Hullin, Elmar Eisemann, Hans-Peter Seidel, Sungkil Lee |
| Assignee | —（MPI Informatik / TU Delft / SKKU） |
| Year | 2011 |
| Type | conference（SIGGRAPH 2011 / ACM TOG 30(4)） |
| Venue | ACM Transactions on Graphics 30(4), 108:1–9 |
| Identifier | DOI 10.1145/1964921.1965003 |
| URL | https://cg.skku.edu/pub/papers/2011-hullin-siggraph-flare-cam.pdf |
| Local copy | `_cache/H01-lens-glare-003-hullin-lens-flare-ghost-paths.pdf` |
| Access | open（作者自存 preprint） |
| Era covered | 2000s（镜头处方为 1970s–2000s 的 Canon EF 镜头） |
| Halo mechanism | lens glare |

**一句话结论**: 鬼像=两表面偶数次内反射，n 面有 n(n−1)/2 条路径（14 面 91 条），亮度∝1/N²，符号是带衍射振铃的彩色光圈亮斑。

## 这篇文献讲的是什么（与光晕相关的部分）

这是一篇**把镜头光晕（lens flare）当作可渲染物理量**的论文：Section 3 逐项拆解 Fresnel 反射/透射、色散、光圈形状、**镀膜**、**衍射振铃**；Section 4.1 的 "Ghost Enumeration" 给出鬼像路径的计数与筛选规则，Figure 6 展示"每个鬼像轮廓周围的振铃"。与光晕最相关的就是 3.1（反射产生 ghosting）、3.3（Fraunhofer/FrFT 振铃）、4.1（哪些反射序列能到传感器）。

## 光晕机制

光线在镜筒里走"非预期路径"：进入 → 在某个面反射 → 反向传播 → 在另一面再反射 → 到达传感器。**只有偶数次反射**能回到像面，所以最小单元是"双反射"。

- 计数：n 个 Fresnel 界面 → 双反射序列 `N = n(n−1)/2`；论文的示例镜头有 91 条双反射路径（即 n = 14 个界面）。
- 更多次反射（4 次、6 次…）亮度按每次反射率相乘迅速衰减，通常忽略。
- 每条路径的鬼像是**光圈（iris）的像**：因为反射面把光阑平面共轭到传感器上，所以鬼像的形状 = 光圈多边形（叶片数决定边数）。
- 当反射路径的共轭面不在传感器上时，鬼像退化为"光圈像的傅里叶变换/分数阶傅里叶变换"——这就是**轮廓振铃**的来源；论文用 FrFT 的分数阶 β 把"空间像"连续变到"频域"。
- 镀膜决定每次反射的权重：四分之一波长单层膜在 532 nm 设计时 `n_glass=1.5、n_coating=1.38、d=96.4 nm`，反射率随波长振荡 → 鬼像带颜色。

## 量化

| 参数 | 值 | 含义 |
|---|---|---|
| 双反射路径数 | `N = n(n−1)/2`；n=14 → **91** | 每条独立渲染一个鬼像 |
| 参与成像的反射次数 | 偶数次（2、4、6…） | 奇数次反射不回传感器 |
| 鬼像尺寸 | `w = h = w0 / N`（N 为 F 数） | 与光圈直径成反比 |
| 鬼像强度 | `I = I0 · I_RGB / N²` | 与 F 数平方成反比 |
| 振铃分数阶 | `β = 0.15 · (λ/400 nm) · (N/18)` | λ 越长、光圈越小，振铃越强 |
| 光谱采样 | **5 nm** 步长 | 叠加多波长功率谱以模糊径向振铃 |
| AR 膜设计 | 532 nm 四分之一波长，d=96.4 nm，n=1.38/1.5 | 单层 MgF₂ 型，反射率随 λ 振荡 |
| 有效光圈 | f/1.4–f/22（Canon EF 24/1.4L II 等） | 决定 N 与鬼像尺度 |

## 画面符号

| 维度 | 描述 |
|---|---|
| 亮环 / 暗环 | 鬼像本身是**亮斑/亮环**；其轮廓上有**明暗交替的振铃**（衍射环），不是单个亮环 |
| 单色 / 彩色 | 彩色。镀膜残余反射随波长变化 → 鬼像偏绿/紫/品红；色散使不同波长的鬼像错位 |
| 各向同性 / 方向性 | 沿光源-光轴连线排列（一串鬼像）；单个鬼像带**光圈叶片数的对称性**（六边形/八边形）与叶片数相关的星芒 |
| 尺度 | 鬼像可跨整个像幅；振铃周期随 β 与光圈尺寸变化（几十像素量级） |
| 强度 | 双反射鬼像约为光源的 10⁻³–10⁻⁵（镀膜反射率 1.33% 量级的两面之积）；4 次以上反射可忽略 |

## 原文引文

> "For n Fresnel interfaces in an optical system, there are N = n(n - 1)/2 such sequences that are treated independently to render one ghost at a time."（4.1 Ghost Enumeration）

> "Only sequences involving an even number of reflections impinge on the sensor. Those with more than two reflections can usually be ignored"（4.1）

> "we can use the FrFT code ... to embellish given aperture functions with plausible ringing patterns (Figure 6)"（3.3）

> "Heuristically, we found the following to work well (longer wavelength and smaller aperture leads to stronger ringing): β = 0.15 · (λ/400 nm) · (N/18)"（3.3，式 5）

## 如何复现

1. 建镜头处方：N 个球面（半径、厚度、玻璃 nd/vd、口径），标出每个面的曲率中心与光阑位置。
2. 枚举双反射：对每一对 (i, j)，i≠j，按"入→i 反射→j 反射→出"求该序列在传感器上的共轭像位置与放大率；只保留落在像幅内的。
3. 鬼像形状：把光圈多边形（叶片数 k）投影到该共轭面上；若共轭面不在传感器上，用 FrFT（分数阶 β）在"光圈像"与"其傅里叶变换"之间插值，得到带振铃的多边形。
4. 亮度：`I_ghost = I_source · R_i · R_j · T_rest`，R 由 Fresnel 公式或镀膜曲线给出（单层膜按 96.4 nm 四分之一波长算）。
5. 颜色：在 400–700 nm 内以 5 nm 步长重复 3–4，叠加得彩色鬼像。
6. 管线位置：镜头/光圈环节，在传感器之前；等价于对每个强光源做一次"光圈形状 × 反射率权重"的卷积叠加。

## Caveats

- 论文的 91 条路径是对**某个特定 14 面镜头**的计数；n(n−1)/2 是上界式计数，不含 4 次以上反射与散射。
- 论文自认 4 次以上反射"通常可忽略"，但在强激光或太阳直射下，多次反射的鬼像仍可能出现。
- FrFT 的 β 是**启发式**参数（式 5），不是从波动光学严格推出的；振铃的绝对强度需外部标定。
- 镀膜数据来自厂商数据库（Schott 等），老镜头（1930s–1970s）多为单层 MgF₂ 或未镀膜，反射率远高于论文的现代多层膜，鬼像会强得多。
- 论文面向渲染，不给出真实相机的绝对鬼像亮度百分比；本笔记的 10⁻³–10⁻⁵ 是按两面 1.33% 反射率相乘的推断。
