# INDEX

> Generated from each note's one-sentence conclusion. Do not edit by hand;
> re-run `_tools/gen_index.ps1` after adding notes.

## H01-lens-glare (7)

| file | title | conclusion |
|---|---|---|
| 001-iso9358-veiling-glare-index.md | 001 — ISO 9358:1994：veiling glare 的定义、VGI 与 GSF | VGI = 黑斑照度/均匀场照度（%），典型镜头 1–10%，GSF 归一化到单位通量（m⁻²），符号是全场均匀雾状提亮。 |
| 002-talvala-measured-gsf.md | 002 — 实测 GSF：三台相机的杂光扩散函数（Talvala et al. 2007） | 实测 GSF 中央叶约 30 px，均匀底比点源暗 20 档（≈10⁻⁶），高光旁杂光可达真值 15 倍，符号为彩色鬼像亮斑与星芒。 |
| 003-hullin-ghost-reflection-paths.md | 003 — 多次内反射的鬼像路径与光圈形状（Hullin et al. 2011） | 鬼像=两表面偶数次内反射，n 面有 n(n−1)/2 条路径（14 面 91 条），亮度∝1/N²，符号是带衍射振铃的彩色光圈亮斑。 |
| 004-zeiss-spherical-aberration-bokeh-ring.md | 004 — 球差与焦外高光的亮环：Zeiss 的 bokeh 技术文档 | 球差欠校正使焦外弥散圆外缘被亮环包围（半径 0.1–0.6 mm），过校正反转，收小光圈即消失。 |
| 005-apodization-suppress-airy-rings.md | 005 — 切趾（apodization）：压掉艾里环、收窄主瓣 | 切趾把光瞳硬边抹平，旁瓣电平 SLL 从 0.15 降到 0.03（20%），代价是主瓣变宽，符号是点高光周围的亮环被压暗。 |
| 006-diffraction-airy-psf-defocus.md | 006 — 衍射 PSF（艾里斑）与离焦：点高光周围的环 | 圆孔 PSF 是艾里斑：第一暗环 1.22λN（f/2 约 1.3 µm），环峰 1.75/0.42/0.17%，符号是亮心同心亮环。 |
| 007-ar-coating-residual-reflection-ghost.md | 007 — 残余反射与鬼像：AR 镀膜把鬼像压到 10⁻⁴ 量级 | 残余反射率决定鬼像亮度：MgF₂ 1.33%→0.2%，探测器 36%，鬼像 1.2×10⁻⁴（约 3000 倍弱），符号是彩色小亮斑+雾。 |

## H02-sensor-blooming (7)

| file | title | conclusion |
|---|---|---|
| 001-ccd-blooming-charge-overflow.md | 001 — CCD 溢出（blooming）：饱和势阱的过剩电荷流入邻像素 | 满阱后过剩电荷翻过势垒沿列扩散成白色亮柱（无漏极时），LOD 占去约 30% 像素面积换防溢出，亮柱长度随过曝倍数线性增长。 |
| 002-vod-bias-overflow-threshold.md | 002 — 垂直溢出漏（VOD）：衬底偏压 +10 V 保持势垒、+20 V 穿孔泄放 | 衬底 +10 V 挡电荷、+20 V 穿孔泄放，势垒随偏压漂移使各像素饱和点不一致，溢出成边界不规则的白色斑块。 |
| 003-vertical-smear-frame-transfer.md | 003 — 垂直 smear（帧转移 smear）：亮像素在读出期间把电荷涂满整列 | 帧转移期间每行仍在收光，亮点把电荷均匀抹满整列成亮条，20 ms 帧 / 1 µs 行下亮度约为过曝量的 1/20000。 |
| 004-pixel-lateral-crosstalk.md | 004 — 像素串扰（lateral crosstalk）：单像素激发后仅 73.6% 留在本像素 | 单像素激发后仅 73.6% 留在本像素，26.4% 扩散进邻居，形成 1–3 px 各向近似同性辉光，对比度再降 29%。 |
| 005-ir-bleed-ir-cut-filter.md | 005 — 红外渗漏（IR bleed）：IRCF 切掉 700 nm 以上，否则近红外把画面洗成灰白 | IRCF 切 700 nm 以上；800–1000 nm 三通道等灵敏，去掉后成一层去饱和白雾，平均色差 5.4→7–8。 |
| 006-light-guide-crosstalk.md | 006 — 光导（light guide）串扰：3.0 µm 像素在 10° 入射角下串扰降 30% | 3.0 µm 像素在 10° 斜入射下串扰降 30%，串扰随视角增大，边缘视场亮源辉光比中心更宽。 |
| 007-cte-trailing-tail.md | 007 — 电荷转移效率（CTE）拖尾：亮斑身后被俘电荷延迟释放的尾巴 | 陷阱俘获电子后延迟释放，亮斑沿转移方向身后拉出指数尾巴，CTI 1e-4、4500 次转移延迟约 36%。 |

## H03-sharpen-halo (7)

| file | title | conclusion |
|---|---|---|
| 001-usm-halo-mechanism.md | H03/001 — Unsharp Masking: 过冲宽度由半径决定，幅度由量决定 | USM 差分放大产生对称过冲/欠冲；σ=2、k=1 时峰值过冲 +21%，亮环在边缘内 1.4 px、暗环在外 1.4 px，环宽约 1.8σ。 |
| 002-us7809208-halo-suppression.md | H03/002 — US7809208B2：用局部极值钳位"完全"消除锐化光晕 | 局部最小/最大钳位抑制光晕；10 px 窗口内边缘像素输出被夹在原图局部极值内，亮环与暗环同时消失，残余仅由容差决定。 |
| 003-deconvolution-ringing.md | H03/003 — 反卷积振铃：维纳/RL 在亮点周围的环 | 维纳/RL 反卷积的振铃；第一负瓣在 r≈2σ_psf 处、幅度 −6%~−11% 峰值，表现为高光外的暗环加同心亮环。 |
| 004-local-contrast-clarity.md | H03/004 — 大半径 USM（清晰度/局部对比）：为什么光晕被拉宽 | 大半径 USM（清晰度）把光晕拉宽；半径 20–80 px、锐化因子 ≤1.8 时亮/暗环宽约 1.5–2.1σ，可达上百 px 的宽带。 |
| 005-overshoot-measurement.md | H03/005 — 实测锐化过冲：w1=1 / w2=6 px 的过冲度量 | 实测相机锐化的过冲度量；沿垂直边缘取 w1=1、w2=6 px 的横切序列，过冲阈值 Td=11 灰阶，大斜率边缘过冲更强。 |
| 006-guided-filter-halo-free.md | H03/006 — 导向滤波/双边滤波：局部线性模型为何"少"光晕、又在哪里漏 | 导向滤波用局部线性模型替代模糊；r=16、ε=0.12 时梯度反转消失，但局部线性假设在强边缘仍漏出光晕。 |
| 007-scanner-aperture-usm.md | H03/007 — 扫描/印刷端的 USM：双孔径把"光晕"做成物理量 | 扫描/印刷端的 USM 用双孔径取"模糊"信号；250 线/英寸下 .004″ 细孔径对 .008″ 粗孔径，差值即 1 行宽的亮/暗环。 |

## H04-crt-display (7)

| file | title | conclusion |
|---|---|---|
| 001-beam-spot-vs-beam-current.md | 001 — 束斑直径随束流增大（CRT 的 spot growth） | 束斑直径随束流从 0.2 mm 涨到 0.6 mm（5% 宽度），亮处因此向外长出约 0.3 mm 的软边"光晕"。 |
| 002-blooming-eht-regulation.md | 002 — Blooming：束流拉低 EHT，整幅/亮带外扩 | 束流把 EHT 拉低，整幅或亮带外扩约 10%（黑→全白 >1–2% 即故障），亮块周围被整体推出去。 |
| 003-phosphor-halation-rings.md | 003 — 荧光粉光晕环：玻璃面板全反射造成的 halation 环系 | 荧光粉只有 14% 与玻璃光导接触，其余光在临界角 41.5° 内全反射，于 r=2t·tanθc≈14 mm 处形成 1:2:3 的同心亮环。 |
| 004-scan-velocity-modulation.md | 004 — 扫描速度调制（SVM）：在边缘故意制造亮/暗描边 | SVM 在亮度跃变前把束流"跳前"、在边缘"驻停"，在 0.036 in 行距上留下 1–2 像素的亮/暗描边与过冲。 |
| 005-shadow-mask-sampling.md | 005 — 荫罩/栅网：采样、摩尔纹与亮区局部串色 | 荫罩以 0.8 mm 节距采样（10.67 MHz），亮区与栅距拍频出摩尔纹并在局部把三色束斑串到一起。 |
| 006-vertical-aperture-correction.md | 006 — 显示端垂直孔径校正：Kell 因子与过冲亮/暗线 | 显示端的垂直孔径校正给行边缘加负瓣，Kell 因子 0.7，在每条水平边缘上下各留一条过冲亮/暗线。 |
| 007-crt-mtf-and-veiling-glare.md | 007 — CRT 的 MTF 与 veiling glare 的测量方法 | CRT 的 MTF 用 20% 调制正弦条测，2.5 TVL 处对比指数约 1.1，并叠加黑窗法测出的大面积 veiling glare。 |

## H05-film-halation (7)

| file | title | conclusion |
|---|---|---|
| 001-halation-back-reflection.md | 001 — 光晕（halation）：穿过乳剂、被片基/后背反射回来的二次曝光 | 光穿过乳剂后由片基/后背反射回红感层，形成 σ≈65 µm、红通道约 5%（绿 1.5%、蓝 0）的各向同性红色辉光。 |
| 002-antihalation-backing-patent.md | 002 — 防光晕背层（anti-halation backing）专利：染料的吸收带、以及它留下的残余光晕 | 背层用等分子酸碱两态的靛酚染料把 460–560 nm（或 630 nm）吸收带铺宽，但染料在显影中被亚硫酸盐漂白，残余未被吸收的强光仍返回红层形成红晕。 |
| 003-irradiation-emulsion-scatter.md | 003 — 辐照效应（irradiation）：乳剂内部的散射，与 halation 的区别和它的 µm 尺度 | 乳剂内部的前向散射把光束逐渐摊开，α=861.7 mm⁻¹（平均自由程 1.16 µm）、厚度 1.6–6.6 µm 时 MTF 在 0–40 cycles/mm 内可算，是各向同性、无色的软化而非红晕。 |
| 004-adjacency-eberhard-kostinsky.md | 004 — 邻接效应：Eberhard 效应与 Kostinsky 效应（显影期间亮暗交界处的密度改变） | 显影时高密度区耗尽显影液、溴离子向低密度区扩散，在亮暗交界外侧留下 0.1 mm 量级的亮暗双线，线状高光处的密度可被高估 6 倍。 |
| 005-dye-diffusion-colour-edge.md | 005 — 染料扩散与彩色片边缘效应：彩色负片的分层如何产生彩色光晕 | 反射光在片基处折返时已被上层滤成红色，而显影抑制剂又跨层扩散 20 µm（尾 200 µm），于是彩色负片的高光晕是"红晕 + 青/品红镶边"的复合色边。 |
| 006-film-mtf-granularity.md | 006 — 胶片 MTF 与颗粒度：已经含 irradiation 的那条曲线，以及它的数字 | 胶片实测 MTF 是光学项（含 irradiation 与 halation）与化学项之积，0–40 cyc/mm 内有效、50% 点约 75–140 cyc/mm；颗粒度是独立的 Wiener 谱噪声，不随 MTF 下降。 |
| 007-film-scanning-telecine.md | 007 — 胶片扫描 / telecine：扫描仪在胶片自身的光晕之上再加一层光晕 | 漫射照明（积分球）把胶片光晕的出射角全部收进来、CCD 像素孔径再加约 12 µm 的箱式模糊，于是扫描件的光晕 = 胶片 65 µm ⊛ 扫描仪 12 µm，且比放映机看到的更"平"。 |

## H06-compression-ringing (7)

| file | title | conclusion |
|---|---|---|
| 001-lukose-dct-truncation-ripple.md | 001 — DCT 系数截断为什么变成"一串环"：解析形式与实测 PSNR | DCT 高频系数被截断等价于在空域卷积一个离散正弦核，波纹幅度随旁瓣能量衰减、8 px 周期；实测仅 0.1–0.3 dB PSNR 变化。 |
| 002-fenimore-mosquito-noise.md | 002 — 蚊子噪声（mosquito noise）：间歇性的边缘高频失真与它的量级 | 蚊子噪声是 GOP 周期的边缘高频抖动，帧间变化约 0.9 GL（RMS 48.4 dB）、FLATS 23.9–35.5 dB；范围限于 8×8 块内、随 GOP 3–6 帧循环。 |
| 003-unterweger-block-ringing-interaction.md | 003 — 块效应与振铃的耦合：贴在块边界上的"轮廓状阴影" | 8×8 DCT 量化同时产生块效应与振铃，过/欠冲被限制在一个变换块（8 px）内，形成平行于边缘的"轮廓状阴影"，去块滤波又会把块效应换成模糊。 |
| 004-zhang-adaptive-bilateral-deringing.md | 004 — 自适应双边去振铃，以及"过度应用"后残留的那条内移光环 | 双边滤波用 r=20 px、d=3 同时压块效应与振铃，PSNR 29.47→30.49 dB；若只在块边界滤波，不连续会内移一个块（8 px）留下假边界。 |
| 005-yuan-mpeg2-dvd-ringing.md | 005 — MPEG-2/DVD 固定量化下的振铃："外环"是过度量化的签名 | DVD/MPEG-2 在 720×480、3–7 Mb/s 固定平均码率下，8×8 DCT 高频被过度量化，边缘外侧出现一圈或多圈"外环"，PSNR 却几乎不变（主观 20/20 变 3/20）。 |
| 006-fang-jpeg2000-wavelet-ringing.md | 006 — JPEG 2000 小波振铃：没有 8 px 网格，光环随分解级数成倍变宽 | JPEG 2000 的小波系数截断不产生块效应，而是在陡边两侧产生随分解级数成倍变宽的对称振铃；0.257–0.614 bpp 下 PSNR 仅 +0.03～0.26 dB。 |
| 007-marziliano-ringing-metric.md | 007 — 怎么把"光环"变成一个数：边缘支撑宽度 × 差值峰谷 | 振铃度 = 环内 \|max−min\| 差 × 环宽，JPEG 2000 上与人眼主观评分线性相关 85%、秩相关 86%。 |

## H07-tone-glow (7)

| file | title | conclusion |
|---|---|---|
| 001-local-tone-mapping-halo.md | H07/001 — 局部色调映射的光晕：基/细节分解与"暗环" | 局部算子把强边缘的能量摊进基层，压缩基层即在高光外侧留下一圈暗环，宽度≈最粗尺度 43 px。 |
| 002-highlight-compression-knee-glow.md | H07/002 — 高光压缩与 knee：把被压弯的高光"还原"出来就发亮 | 摄像机在 OETF 里加 knee 把高光压到 300%，显示端一反演，被压平的高光就鼓成一圈可见的辉光与等高线。 |
| 003-photographic-diffusion-soft-focus.md | H07/003 — 柔焦/扩散滤镜：故意留下的球差把高光摊成一圈"珍珠光晕" | 柔焦靠故意不校正的球差，在清晰核心外摊出一圈失焦像，高光变成"珍珠"亮晕。 |
| 004-bloom-glare-compositing.md | H07/004 — 辉光合成：阈值 + PSF 卷积 + 相加，以及它的角度参数 | 辉光=高光像素按眼内 PSF（0.384/0.478/0.138 三项）卷积后相加，角半径 1°–10°。 |
| 005-gradient-reversal-halo.md | H07/005 — 梯度反转：梯度域压缩的招牌伪影 | 梯度域只压大梯度再解泊松，边缘两侧梯度被压到低于邻近小梯度，符号翻转成亮带与暗带。 |
| 006-highlight-reconstruction-color-glow.md | H07/006 — 高光重建：RAW 里被裁切的高光重建后留下的彩色辉光 | 单通道裁切后重建会留下品红/粉色辉光，重建直径需为最大裁切区的约 2 倍（上限 512 px）。 |
| 007-veiling-glare-tone-reproduction.md | H07/007 — 杂光（veiling glare）在色调再现中抬高黑电平 | 相机内多次散射的杂光把黑电平整体抬亮，形成低频全局辉光，20D 上比点源暗 20 档。 |

## H08-measurement (7)

| file | title | conclusion |
|---|---|---|
| 001-iso9358-vgi-gsf.md | 001 — ISO 9358:1994：veiling glare 的定义、VGI 与 GSF | ISO 9358 用积分球 + 黑斑把眩光定义成 VGI = 黑斑处辐照度/亮场辐照度，商用镜头典型 1–10%。 |
| 002-gsf-measurement-decay.md | 002 — GSF 的测量与衰减：点源扫描法、20 f-stop 动态范围 | GSF 用点源扫描测出，中心瓣迅速衰减、弥散底约比峰值低 20 f-stop（≈10⁻⁶），20D 比 A640 少约 4 档。 |
| 003-iso12233-esfr-overshoot.md | 003 — ISO 12233 与 slanted-edge SFR：过冲如何藏在边缘剖面里 | e-SFR 由斜边 ESF 求导得 LSF 再 FFT，锐化过冲表现为 ESF 在平台之上多出的百分比台阶高度。 |
| 004-veiling-glare-four-nikkors.md | 004 — 四支尼柯尔镜头的 veiling glare 实测：镀膜只值 0.7% | 用 Imatest 黑箱法实测四支尼柯尔，85 mm 的 VGI 随光圈无趋势，镀膜差异仅 0.7%。 |
| 005-baffle-straylight-attenuation.md | 005 — 星敏器遮光罩的杂散光衰减实测：10⁻¹@20° → 10⁻⁵@85° | 4 片叶片遮光罩把离轴衰减从 20° 的 10⁻¹ 压到 85° 的 10⁻⁵，太阳规避角约 29°。 |
| 006-halo-metric-formula.md | 006 — 定量 halo 度量：亮度 halo、对比度 halo、阶梯、隔室化 | 亮度 halo 用边缘两侧 40 px 窗口内过冲平方和度量，把"多宽、多高"合成一个标量。 |
| 007-mach-band-visibility-threshold.md | 007 — Mach 带的可见阈值：过冲多大才"看得见" | Mach 带（感知过冲）由亮度的"斜率变化"决定，暗带阈值落在等斜率变化直线上。 |

**TOTAL: 56 notes.**
