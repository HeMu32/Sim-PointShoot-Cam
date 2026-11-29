# explore-vintage-halo — 老电视/老相机的画面光晕研究

独立于 `docs/explore-vintage-algo/` 的第二套语料。目标：把**最终画面里"亮处向外扩散"的现象**
拆成端到端链路中真正产生它的那些环节，并给出可复现的量化参数。

## 为什么单独立项

`explore-vintage-algo` 关心"每个环节怎么处理"，本项目只关心"哪一环把光晕放进了画面"。
两者重叠但不相同：同一个锐化算法在那边是"锐化阶段"，在这里是"halo 的来源"。
按用户要求**分开存储**，等明确指令再合并。

## 方法

**不按 "halo" 关键词检索**。单篇聚焦光晕的文献很少；有价值的内容藏在讨论一组问题的
技术文献里（镜头杂光、CCD 溢出、锐化过冲、CRT 束斑、胶片光晕、压缩振铃、色调映射）。
所以每个 cluster 都用**机制词**检索，再在文献里找它讨论光晕的那一段。

## 目录

| 目录 | 环节 | 笔记 |
|---|---|---|
| `00-overview/` | 光晕的端到端分类与尺度阶梯 | 1 |
| `H01-lens-glare/` | 镜头杂光、鬼影、球差、衍射 | 7 |
| `H02-sensor-blooming/` | CCD blooming、smear、串扰、IR bleed | 7 |
| `H03-sharpen-halo/` | USM 过冲、coring、反卷积振铃、局部对比 | 7 |
| `H04-crt-display/` | 束斑、CRT blooming、荧光粉 halation、SVM | 7 |
| `H05-film-halation/` | halation、抗光晕层、irradiation、邻接效应 | 7 |
| `H06-compression-ringing/` | DCT 振铃、蚊噪、deringing | 7 |
| `H07-tone-glow/` | 局部 tone mapping、knee、柔焦/扩散滤镜、bloom | 7 |
| `H08-measurement/` | VGI/GSF、e-SFR 过冲、halo 度量、Mach 带 | 7 |
| `90-synthesis/` | 横向综合：两族、累积顺序、合成配方 | 1 |

## 怎么用

1. 先读 `00-overview/halo-taxonomy.md`：端到端清单 + **尺度阶梯**（µm 级物理扩散 vs px 级算法过冲）。
2. 再读 `INDEX.md`：每篇文献一行结论，按 cluster 分组。
3. 需要细节时进各 cluster 的笔记；每篇含机制、量化表、画面符号、复现配方。
4. 取文路线见 `_BRIEF.md`（Google Patents 直连、`scihub.ps1` 镜像、`oa.py` 摘要、`fetch-pdf.ps1`）。

## 与 `explore-vintage-algo` 的合并计划（暂不执行）

| 本目录 | 合并到 |
|---|---|
| `H01` `H02` `H05` | `07-optics-artifacts`、`08-film-analog-video` |
| `H03` `H07` | `03-sharpening`、`05-tone-color` |
| `H04` | 新增"显示层"（原语料没有 CRT） |
| `H06` | `06-compression` |
| `H08` | `90-synthesis/validation-protocol.md` 的测量补充 |

## 工具

| 工具 | 用途 |
|---|---|
| `_tools/fetch-pdf.ps1` | 下载 PDF 并转文本（**不要用 web_fetch 抓 PDF**，会触发 IDM） |
| `_tools/oa.py` | OpenAlex 摘要 / 开放副本 |
| `_tools/scihub.ps1` | DOI → 镜像 → PDF → 文本（用户已授权） |
| `_tools/audit.ps1` | 各 cluster 的笔记/登记/待补统计 |
| `_tools/gen_index.ps1` | 从每篇笔记的「一句话结论」生成 `INDEX.md` |

## 统计

```
notes = 56        (8 cluster x 7)
registered sources = 96
non-fetched = 29  (全部登记，未排除)
all markdown = 63
```

- **56 篇笔记**，每篇对应一篇已读文献（≥50 的要求已满足）。
- **96 条已登记文献**，其中 29 条未取（付费墙 / 站点 403 / 无文本层 / 摘要成篇），
  全部留在各 cluster 的 `_sources.tsv` 里，**没有因为下载失败而排除**。
- `INDEX.md` 由 `_tools/gen_index.ps1` 从每篇的「一句话结论」自动生成，按 cluster 分组。
