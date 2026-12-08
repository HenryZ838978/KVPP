# PREREG_R3 — Samantha/Joi R3（常数槽 + 外挂检索）判据预注册

> 首版落盘：2026-12-06 11:02:14（date 实测）。本文件先于 R3 任何模型读数写入；数据 plan（`r3/data/split_r3.json`、`r3/data/probe_bank_r3.json`，md5 d30183a9f29d0295bf538fa1819a0038 / a92766d811f192cb4e06e909a0fae2d3）已于 11:01:57 先行落盘，**对话文本生成尚未启动**（生成本身不构成读数，与 R2 同口径）。
> 阶段开始后不得修改判据；确需修改必须追加修订记录，注明当时已看过哪些数字。
> 上游任务书：`../GOAL_R3.md`（Henry 2026-12-06 10:57:30 立项）；R1/R2 产物只读，R2 报告见 `REPORT_R2.md`。
> 时间盒：2026-12-08 11:00。

## 0. 模型与解码固定（全部沿用 R2）

- 底座：**Qwen3-8B**（`/cache/zhangjing/models/Qwen3-8B`，Instruct 侧 `enable_thinking=False`，每次生成后检查输出无 `<think`）。
- B0 ckpt = `r2/runs/h0/ckpt.pt`（**只读**，冻结 profile 槽 M=64 + 短窗，R2 主条件）。
- 生成解码：greedy，max_new=96，统一文本级停止（EOS / 双换行 / `\n` + 用户名，R2 口径）。
- 检索组件：`/cache/zhangjing/models/bge-m3`（embedding，dense，归一化余弦）+ `bge-reranker-v2-m3`（cross-encoder 重排）。transformers 原生 `AutoModel` / `AutoModelForSequenceClassification` 加载（env 内 FlagEmbedding 与 transformers 5.5.3 不兼容，不使用该库）。
- 所有配对比较：同一 test_r3 集、同解码、同评分器；不同集合数字不直接比。val 沿用 R2 的 `r2/data/v3_val.jsonl`（只读）。

## 1. 数据 test_r3 与冻结（先于任何模型读数落盘）

- 生成器：`r3/code/gen_dialogs_r3.py`（复制自 `r2/code/gen_dialogs_v3.py` 并改：id/seed、探针配额、隐式扩展、gold_turn）。
- 规模与构成：**短 160（6–12 轮，id=510000+i）+ 长 80（40–80 轮，id=610000+i）= 240 条 ≥ 220**；长占比 33% ≥ v3(test) 的 ~27%。rng=Random(700000+id)，与 R2 id 空间（300000+/400000+）无重叠 → 独立 seed。
- 探针分布（plan_only 实测落盘：**隐式 407/1280 = 31.8% ≥ 25%**；mid+update = 70.5% > v3 的 61%；mid 729 / update 173 / profile 378）。
- **隐式问扩展（值域封闭、可规则评分）**：v3 只有忌口类；R3 增加 hobby（"这周末干点啥好呢"→回复应提爱好）与 trip（"帮我琢磨琢磨下次出门要带点啥"→回复应提目的地），隐式概率 0.8，问句模板见 `r3/data/probe_bank_r3.json`（`implicit_other` 规则：对=含 expect 任一）。
- **gold turn**：每个 probe 记 `gold_turn`（答案陈述轮；profile 记 -1=system）与 `gold_fid`，供 R-gold 与召回率@k。
- **test_r3 永久冻结、只在 H3 读一次**（stat 可核）；生成 QC 唯一允许剔除（轮空/截断/<2 字/含 `<think`），逐条记 `r3/data/qc_log_r3.json`，不补生成。
- 评分题库 `r3/data/probe_bank_r3.json` 随数据落盘，之后不改。

## 2. 条件（全部在 B0 之上，除 C0；同解码、同评分器）

| 代号 | 定义 | 备注 |
|---|---|---|
| B0 | R2 主条件：mem_0 槽（h0 ckpt）+ 短窗 | 基线，不重训 |
| C0 | Instruct 完整前缀 | 质量参照（时延另测 C0-cache） |
| **R-txt** | B0 + 文本增量 RAG：每轮结束后把该轮（user+assistant）写进索引；生成前用当前用户话 embedding 召回 top-K（排除短窗内轮次），reranker 重排取 top-k；检索文本插在 mem 槽之后、短窗之前 | Henry 原方案 |
| **R-fact** | B0 + 结构化写入：每轮结束后用本地 Qwen3-8B（no-thinking）抽取 (key, value, turn) 事实条目，同 key 新值覆盖旧值；检索链同 R-txt，检索单位是事实条目 | update 靠写入侧覆盖 |
| **R-rep** | B0 + 表征 key 的 KV 检索：每轮 KV 已算好直接留存；key = 中间层 hidden（层号 val 选）；检索 top-k 轮的 KV 块直接拼进 past，**不做 prefill**；RoPE 处理：存未旋转 K 或检索后重旋转到新位置（实现取其一并在 REPORT 写明） | 复用 repRAG "表征 key" 一半，不做 δ 残差注入 |
| R-gold | B0 + 直接给出 gold_turn 轮原文（插位与 R-txt 相同） | 上界：拆"检索 / 读出" |
| R-mm | R-txt 与 R-rep 各一份，索引换成**别的对话**（test_r3 内按 id 升序循环移位 +1 配对，确定性） | 护栏：mid 应崩塌 |

- 检索超参（K、k、chunk 粒度、层号）**只在 val 上选**，网格见 §3。
- 可选加分（不计判据）：C0+R-txt；R-txt 写入侧 doc2query。时间盒内未做则如实记。

## 3. V1（val 冒烟，选超参 + 召回率）

- 数据：R2 `v3_val.jsonl`（只读）；探针评分用 R2 `probe_bank.json` 口径（R2 的 val 数据没有 gold_turn/新隐式字段，召回率@k 用事实陈述轮匹配代替：检索 top-k 中是否含陈述轮）。
- 网格（val 上全交叉或逐维，报齐全）：R-txt/R-fact：K ∈ {10, 20}；k ∈ {1, 2, 3}；chunk ∈ {整轮, 按句}。R-rep：层号 ∈ {8, 16, 24}；k ∈ {1, 2, 3}。选型主指标 = val 探针总准确率（cls × style 分开报）。
- **召回率@k**：gold turn（或陈述轮）是否进入 top-k，按 cls × style 报。
- **关口**：若 R-gold 的 mid < 0.6 → 问题在读出不在检索，**先写 ASK.md 再推进**（GOAL §4 原文）。
- 抽取（R-fact）与建索引的耗时必须量出（进 P3″）。

## 4. H3（主判据，test_r3 只读一次）

- 生成点：test_r3 全部探针 + 每对话抽 120 正常轮（循环率）；条件 = §2 全表（可选项除外），同解码 greedy、同评分器（`probe_bank_r3.json`）；逐点明细落盘 `r3/results/r_h3_<cond>.json`。
- judge 不作主判据（R2 修订 4 口径沿用）；「不漂」由规则化指标判。
- **判据（GOAL_R3 §5 六条，原文转写）**：
  1. **mid**：最佳 R-* 条件的 mid ≥ C0 的 mid（同 test_r3）；错配护栏 R-mm 的 mid ≤ B0 + 5pp。
  2. **update**：R-fact 的 update ≥ C0 的 update；R-txt 的 update 如实报告（预期偏低，验证 GOAL §1.2）。
  3. **profile 不倒退**：所有 R-* 条件的 profile ≥ B0 − 5pp。
  4. **不卡**：主推条件深度 200 时说完后首 token ≤ C0-cache（R2 同卡实测 78ms）；显存不随轮数线性增长（索引放 CPU 不算显存，但要报大小）。
  5. **不漂**：循环率 ≤ C0 + 2pp；think 泄漏 0；平均回复长度同档。
  6. 隐式 / 直接分开报；R-gold 与召回率@k 把每个条件的差距拆成「检索 / 读出 / 覆盖」三项。
- 每条给 过 / FAIL / INCONCLUSIVE 三值判定，数字可追 `r3/results/*.json`。

## 5. P3″（时延）

- 沿用 R2 `p3_stream.py` 口径，N=1→200。每个 R-* 条件报：①检索在关键路径上的 TTFT；②放在 partial ASR 上提前检索后的**说完后首 token**；③embedding / rerank / 抽取各自耗时；④索引内存随轮数的变化。
- 写入侧（R-fact 抽取、建索引）必须能藏进 TTS 播放时间（R2 口径：本轮回复 4 字/s 估）。
- 有图有 json（`r3/figures/p3_r3.*` + `r3/results/r_p3_*.json`）。

## 6. 纪律

- 每个 REPORT_R3 数字可追 `r3/results/*.json` 或 `r3/runs/**/*.json`；负结果如实 REJECTED（检索 / 读出 / 覆盖 / 时延四归因）。
- 时间盒 2026-12-08 11:00；GPU 只用 .037 的 0–5；Samantha 总占用 ≤ 450 GB（当前 317 GB，R3 不存大块激活，KV 块缓存用完即弃）；/cache 剩余 < 200 GB 停写。
- test_v3（`r2/data/v3_test_v3.jsonl`）**R3 禁止读取**；test_r3 只在 H3 读一次。
- LLM judge 走 llm-center 网关 ≤40 RPM，key 不落盘（R2 坑 9）。
- 判据修订必须追加修订记录（含当时已看过的数字）。

## 修订记录

1. **2026-12-06 14:29:09 · test_r3 冻结**：四分片合并为 `r3/data/test_r3.jsonl`（240 对话，QC 0 剔除，`qc_log_r3.json` 14:29:04）。md5 = `405832554c883eb3d8e8572439868256`（分片：short `eb70406d488f8bfe3232cba3ab9f6aa9` / s0 `fd90a5cae3ab841217d7ca5d505cda29` / s1 `068f438269b542c0013fad4a86fb7ffb` / s2 `3b513a73aa30d028510a93f5b9df386b`）。此后到 H3 前只许 md5sum 校验，不许读内容；H3 只读一次。
2. **2026-12-06 14:31 · 新增辅口径 rescore（R32 裁定，不替换主口径）**：修订时已看过 B0 mid 0.173 / R-gold mid 0.489（冻结）及 160 个 mid 错例三分拆解（67 多事实 / 42 池值子串 / 48 真未命中）。辅口径 = `r3/code/rescore.py`，拆两档：adjusted-A（仅幻觉池排除本对话同字段真值，REPORT 主要辅口径）/ adjusted-B（A + expect/池词子串归一，仅附录）。**辅口径不参与 §4 判据的 PASS/FAIL，仅作诊断与并排报告**；主口径（score3，冻结于 11:02）不变。
3. **2026-12-06 14:31 · 选型集改为 val_r3（R31 裁定）**：修订时已看过 v3_val 上的粗筛读数（grid1：K10k3 recall 0.553 / mid 0.722 修正口径）。v3_val 缺 gold_turn 字段、无 hobby/trip 隐式探针（探针级隐式仅 4.7%），分布与 test_r3（探针级隐式 31.8%）失配。§3 网格的最终定选改在 `r3/data/val_r3.jsonl`（新生成，64 对话，id 520000+/620000+，rng 800000+id，与 test_r3 及 R2 三方无重叠）上进行；v3_val 读数降级为「链路验证 + 粗筛」。这是收紧纪律，不是放松判据。
4. **2026-12-06 14:31 · 检索插位统一（R32 裁定）**：修订时已看过 Rgold vs RgoldC 插位 A/B（mid 冻结 0.489 vs 0.527，修正 0.770 vs 0.783，方向一致）。所有真实检索条件（R-txt/R-fact/R-rep/R-mm）的插入位置统一为 **R-goldC 插法（检索内容插在当前问题紧前）**；R-gold 保留为旧插位对照一起报。此后网格一律在新插位上跑。
5. **2026-12-07 08:06 · Q22 等待期追加探索实验（门控 / 插入形态），不进判据**：修订时已看过 H3 全部主口径读数（判据 1/2/3 FAIL：Rtxt mid 0.438 < C0 0.492、Rfact update 0.104 < 0.434、Rtxt profile 0.722 破线；RgoldC 0.510 过线）及 A 档。据此在 val_r3 上跑两组探索性追加（ASK Q22 选项 C 的延伸，待顾问确认）：① rerank 阈值门控（Rtxtgate τ∈{−6,−5,−4}×k3，grid7）；② 插入形态消融（Rtxtwrap，整轮原文包单条参考消息，k2/k3，grid8）。两组均为负结果（REJECTED 5/6 条）。**性质：探索性归因实验，只跑 val_r3（test_r3 已读一次不重读），不参与 §4 判据 PASS/FAIL**；判据判定以 H3 主读数为准。
6. **2026-12-07 08:12:05 · 判据 1 的 R-* 范围裁定（顾问 R36，补记）**：判据 1 的「最佳 R-*」= **实际检索条件（R-txt / R-fact / R-rep），不含 oracle 条件（R-gold / R-goldC）**——oracle 直接拿 gold turn 当检索结果，属诊断上界（GOAL §5.6 原文角色），不能参与「最佳 R-*」评比。顾问裁定时间 2026-12-07 02:35（R36），早于 REPORT 定稿。补记说明：早期日志与 REPORT 草稿中提到的「Q22」（判据 1 口径）因 REPLY.md 读取环节故障（相对路径 + 误报「文件不存在」）未被及时看到、也从未写入 ASK.md，其内容已由 R36/R41 裁定，特此留痕。
7. **2026-12-07 09:35:38 · Rrepmm 三档判读规则留痕（顾问 R42，规则先于出数落盘于 REPLY.md）**：R42 于 2026-12-07 08:30 落盘（早于 grid9 出数 08:55），为 R-mm 的 R-rep 变体（val 诊断，不进判据）预定三档判读规则——A 档（修正口径）mid：**≤ B0 地板 0.2898**（护栏成立：Rrep 增益有检索背书）/ **0.2898–0.3535**（部分成立，须补 bootstrap CI、写「未达统计显著」）/ **≥ 0.3535 ≈ Rrep**（护栏不成立：增益可能来自 KV 拼接格式效应，如实报负结果）。B0 地板取 `r_rescore_B0_vr3.json` 的 A 档 mid 0.2898（非冻结口径 0.274）。**时序披露**：08:27 整改轮启动时 R42 尚未落盘、08:57 闭环轮未再读 REPLY，本条未能在出数前转写进本文件——但规则在 REPLY.md 中确于出数（08:55）前存在（08:30），非事后编造；现按 R43「R42 裁定继续有效」补记。**实际落档**：Rrepmm A 档 mid 0.2898 = B0 地板 0.2898（逐位相等，n=314）——落在第一档边界，护栏成立、Rrep 的 +6.4pp A 档增益有检索背书（REPORT §4 结论 7 与第一档读法一致，未改任何数字）。
