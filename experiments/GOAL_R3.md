# Samantha · Joi R3：给常数槽外挂检索，补上中途事实（交给 .037 自主 agent 执行）

> v1，2026-12-06。Henry 定方向：“增强事实部分挂一个增量 RAG（自带 embedding 和 reranker）”，并与管线复用（repRAG 思路）做对照。由 Mac 端 Claude（设计顾问）起草，.037 上的 Claude Code（GLM）执行，Henry 验收。
> R2（`GOAL_R2.md`）已经收敛并通过验收（`agent/r2/AUDIT_PASS`），结论见 `REPORT_R2.md`。R1 和 R2 的全部产物**只读**。
> 遇到不会或拿不准的，写进 `agent/ASK.md`（编号接 Q21），顾问在 `agent/REPLY.md` 回复（编号接 R31）。**提问不停工。**
> 时间盒：**2026-12-08 11:00** 前收档。

---

## 0. 一句话目标

**模型层保留 R2 已交付的 B0（冻结 profile 槽 + 短窗；TTFT 恒 46ms，profile 0.741），mid 和 update 两类事实交给外挂检索，“不卡”不能丢。**
R2 留下的缺口：test_v3 上 B0 的 mid 0.155、update 0.053，完整前缀 C0 也只有 mid 0.481、update 0.213。三种紧凑机制都卡在约 0.23，判断为机制性天花板（REPORT_R2 §1、§5）。

## 1. 为什么是检索，以及检索可能在哪里失败（R3 要回答的四件事）

1. **mid（中途只说过一次、要原样复述）是检索最擅长的事**。还可能**超过 C0**：C0 的 profile 随深度衰减（0.68 → 0.52），R2 归因为长前缀稀释了注意力；检索只把相关片段放到近处，与 B0 在 profile 上反超 C0 是同一个逻辑。
2. **update 用朴素检索可能更差**：新旧两个值都会被召回，旧值可能排在前面。需要靠写入侧覆盖（key → value）或时间加权来解决。
3. **隐式问句是 embedding 检索的弱项**：例如“推荐个晚饭”要命中“我海鲜过敏”。reranker 救不回召回阶段漏掉的条目。所以每个条件都**必须分直接问 / 隐式问报告**。
4. **检索文本要 prefill，会吃掉“不卡”**。可以利用“边说边想”的余量（每块 46ms，预算 200ms），在 partial ASR 上提前检索并预前向；也可以直接检索**已经算好的 KV**，完全不用 prefill。

## 2. 条件（全部在 B0 之上，B0 的 ckpt 用 `r2/runs/h0/ckpt.pt`，只读）

| 代号 | 定义 | 回答的问题 |
|---|---|---|
| B0 | R2 主条件：mem_0 + 短窗（复用 R2 代码） | 基线 |
| C0 | 完整前缀 | 质量参照 |
| **R-txt** | B0 + **文本增量 RAG**：每轮结束后把该轮（用户话 + 助手回复，或按句切）写进索引。生成前用 embedding 召回 top-K（短窗以外的历史），reranker 重排后取 top-k，检索文本插在 mem 槽之后、短窗之前 | Henry 的原方案：能不能补上 mid |
| **R-fact** | B0 + **结构化写入**：每轮结束后用本地 Instruct 抽取 (key, value, turn) 事实，同 key 新值覆盖旧值；检索链与 R-txt 相同，检索单位是事实条目 | update 能不能靠写入侧覆盖解决 |
| **R-rep** | B0 + **表征空间 KV 检索（复用 repRAG 思路）**：每轮的 KV 在生成或流式预前向时已经算好，直接留存；key 用中间层 hidden（repRAG 式的表征 key，层号在 val 上选），检索 top-k 轮次的 **KV 块**直接拼进 past，**不做 prefill**。必须处理 RoPE：要么重新旋转到新位置，要么存未旋转的 K | 能不能在不丢“不卡”的前提下拿到检索收益 |
| R-gold | B0 + 直接给出含答案的那一轮原文（oracle 检索） | 上界：区分是检索失败还是读出失败 |
| R-mm | R-txt 和 R-rep 各做一份，**换成别的对话的索引** | 错配护栏：mid 应该崩塌，否则说明答案来自短窗或问句本身 |

- repRAG 背景（不在 037 上，不要去找代码，按这段描述自己实现）：RepRAG 在冻结底座的中间层激活上做 kNN 检索，取回的是潜空间修正量 δ，加回残差。R1 已经证明**往残差里写会破坏生成**，所以 R3 只复用它的“表征 key 检索”这一半，取回的东西换成 KV 块。δ 残差注入版不做。
- embedding / reranker 用 `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`，从 ModelScope 下载（参照 `scripts/dl_ms.py`），放到 `/cache/zhangjing/models/`。超参（K、k、chunk 粒度、层号）**只在 val 上选**。
- 可选加分：C0 + R-txt（看完整前缀加检索能不能再往上拉）；R-txt 加写入侧的 doc2query（为每个事实生成假设问句一起索引），专门针对隐式问句。

## 3. 数据与切分（**test_v3 已被 R2 用掉，R3 不得再读**）

- 用 `r2/code/gen_dialogs_v3.py` 换 seed，新生成 **test_r3 ≥ 220 条对话**（长对话占比不低于 v3，其中 mid 和 update 探针占比更高；**隐式问占比 ≥ 25%**，并打上 direct/implicit 标签）。
- 这份数据先落盘、写进 PREREG_R3，再冻结；只在 H3 读一次。val 继续用 R2 的 `v3_val.jsonl`。
- 每个探针在生成时就记下“答案出自第几轮”（gold turn），供 R-gold 使用，也用来统计召回率。

## 4. 阶段与关口

- **S0（≤ 半天）**：读 REPORT_R2、REPRODUCE_R2 和本文件；写 `PREREG_R3.md`（判据、阈值、切分、条件，带 `date` 时间戳，先于结果）；生成 test_r3 并冻结；下载 embedding 和 reranker 模型。
- **V1 · val 冒烟**：在 val 上跑 B0 / R-gold / R-txt / R-fact / R-rep，选超参，同时报**检索召回率@k**（gold turn 是否进入 top-k）。如果 R-gold 的 mid < 0.6，说明问题在读出而不在检索，**先写 ASK**。
- **H3 · 主判据（test_r3，只读一次）**：全部条件同解码、同评分器，按 profile / mid / update × direct / implicit × 深度报告。
- **P3″ · 时延**：沿用 R2 的 `p3_stream.py` 口径，N=1→200。每个 R-* 条件报：检索放在关键路径上的 TTFT、放在 partial ASR 上提前检索后的说完首 token、embedding / rerank / 抽取各自的耗时、索引内存随轮数的变化。写入侧（抽取、建索引）必须能藏进 TTS 播放时间。

## 5. 判据（PREREG 里定死；下面是目标线，可以收紧，不能放松）

1. **mid**：最佳 R-* 条件的 mid ≥ C0 的 mid（同 test_r3），且错配护栏 R-mm 的 mid 跌到 ≤ B0 + 5pp。
2. **update**：R-fact 的 update ≥ C0 的 update；R-txt 的 update 如实报告（预期偏低，验证 §1.2）。
3. **profile 不倒退**：所有 R-* 条件的 profile ≥ B0 − 5pp。
4. **不卡**：主推条件在深度 200 时，说完后首 token ≤ C0-cache（R2 同卡实测 78ms），且显存不随轮数线性增长（索引放 CPU 不算显存，但要报大小）。
5. **不漂**：循环率 ≤ C0 + 2pp，think 泄漏为 0，长度同档（沿用 R2 修订 4 的规则化口径；judge 不作主判据）。
6. 隐式问、直接问分开报；R-gold 和召回率@k 用来把每个条件的差距拆成“检索 / 读出 / 覆盖”三项。

## 6. 收敛（写 `agent/DONE` 前，对照本节原文逐条自查）

1. PREREG_R3 早于所有对应结果；test_r3 只在 H3 读一次（用 `stat` 可核）。
2. §2 表里的条件全部有 test_r3 读数（可选项除外），护栏 R-mm 和上界 R-gold 必须有。
3. §5 的六条逐条给出判定：过 / FAIL / INCONCLUSIVE，数字来自 `r3/results/*.json`。
4. P3″ 有图有 json，包含检索在关键路径上和在 partial ASR 上两种口径。
5. `REPORT_R3.md`：摘要、与 R2 的对照、失败清单、**产品建议**（Samantha 链路上 Joi 的记忆最终用哪种组合，写入和检索各放在哪个时间片）；以及 `r3/docs/REPRODUCE_R3.md`。
6. 负结果如实写 REJECTED 并附归因（检索、读出、覆盖、时延各是哪一项）。

满足 1–6 后写 `agent/DONE`，触发独立验收。
