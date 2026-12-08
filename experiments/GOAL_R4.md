# Samantha · Joi R4：放宽 prefill 预算，把 mid 推过完整前缀（交给 .037 自主 agent 执行）

> v1，2026-12-07。Henry 定方向（讨论结论：R3 证明「读出不是瓶颈、检索是」，而插入文本的 prefill 成本本来就很低——那就别再省这个预算）。Mac 端 Claude（设计顾问）起草，.037 上的 Claude Code（GLM）执行，Henry 验收。
> R3（`GOAL_R3.md`）已收敛并通过验收（`agent/r3/AUDIT_PASS`），结论见 `REPORT_R3.md`。R1/R2/R3 的全部产物**只读**。
> 不会或拿不准：写 `agent/ASK.md`（编号接 Q22），顾问在 `agent/REPLY.md` 回复（编号接 R44）。**提问不停工。**
> 时间盒：**2026-12-09 12:00** 前收档。

---

## 0. 一句话目标

**R4 是工程决策，不是新机制。** R3 已经把缺口钉死在检索覆盖（recall@k 0.258，72% 的 mid 探针没拿到该拿的那一轮），同时证明读出不输完整前缀（oracle 紧前 mid 0.510 ≥ C0 0.492）、时延也不是瓶颈（partial 口径 60.8ms < 78ms）。R3 把 k 压在 2 的唯一原因是 profile 护栏以 **B0** 为基准（≥ B0−5pp）。

R4 只问一件事：**把 prefill 预算放宽（k 从 2 加大、召回链加强），mid 能不能越过 C0（0.492），同时「不卡」不破线？**

## 1. 为什么预算该放宽（R3 的三条读数）

1. **插入文本的 token 成本本来就小**：R-txt k=2 插入约几百 token，而 C0 在深度 200 时是约 10.8 万 token。真正吃时延的是 embedding + rerank 两次前向（partial 检索 156–369ms），已经藏进用户说话期；插入文本的 prefill 从来不是大头。
2. **profile 判据的基准选错了方向**：R3 判据 3 用 B0（0.783）当分母，R-txt k=2 的 0.722 破线 1.1pp 判 FAIL；但相对 **C0（0.698）** 它还高 2.4pp。产品上要对比的是「不用常数槽会怎样」，所以 R4 的 profile 护栏改以 C0 为基准（见 §4.3），把 k 的自由度放开。
3. **K 不是旋钮，rerank 截断才是**：K 从 10 加到 20，recall@k 四位小数不变。所以 R4 不扫 K，扫 **k** 和 **rerank 本身**。

## 2. 条件（全部 = B0 + 检索，插位固定为「当前问题紧前」，沿用 R3 定选）

| 代号 | 定义 | 作用 |
|---|---|---|
| B0 | R2 主条件：mem_0 + 短窗，无检索 | 基线（复用 `r2/runs/h0/ckpt.pt`，只读） |
| C0 | 完整前缀 | **主对比基准**（R4 的全部护栏与判据都以它为分母） |
| R-goldC | oracle 检索（gold 轮）+ 紧前插位 | 上界参照，监控读出是否仍无瓶颈 |
| **A1 · k 扫档** | R-txt，k ∈ {2, 5, 10}（k=2 为 R3 定选，复现用） | **主臂**：放宽预算的直接回答 |
| **A2 · 强 reranker** | A1 的最佳 k，reranker 换更强的（见 §3） | 攻 recall 截断 |
| **A3 · 查询改写** | A1 的最佳 k，检索前把当前问题改写/扩展（HyDE 式假设答案，或抽取式关键词扩展，二选一，val 上定） | 攻隐式问句召回 |
| A4 · 组合 | A2 + A3 同时开（若两者在 val 上各自有效） | 看是否叠加 |
| R-mm | 最佳条件的错配索引变体（id 移位 +1） | **护栏，必做**：mid 须塌回 ≤ B0+5pp |

- **不做**：R-rep（R3 已否：profile −30pp + 串号风险）、R-fact 主推（R3 已否：事实短文本排序硬瓶颈）、阈值门控、wrap 插入形态（R3 §8 第 5/6 条已否，不重复）。
- **update 这轮不作主攻**：R3 已把它归因到写入侧语义（需 key-value + 时间戳），不是 k 能解决的。R4 如实报告 update 随 k 的变化即可，不设过线判据。

## 3. 可用资源与超参

- 已有：`BAAI/bge-m3`（召回）+ `BAAI/bge-reranker-v2-m3`（重排），在 `/cache/zhangjing/models/`。
- A2 的更强 reranker：优先 `BAAI/bge-reranker-v2-gemma` 或 `BAAI/bge-reranker-v2-minicpm-layerwise`，从 ModelScope 下（参照 `scripts/dl_ms.py`）。显存不够就退 `v2-m3` 的 layerwise 变体。**下载前先 `df -h /cache`**（当前约 589G 剩余，Samantha 线 ≤ 450G，现约 317G）。
- A3 的查询改写用本地 Qwen3-8B Instruct（no-thinking），**必须计时**：它在关键路径上要花钱，partial 口径下能否藏进说话期是判据 §4.4 的一部分。
- 全部超参**只在 val 上选**（`r3/data/val_r3_all.jsonl` 548 探针，可读可重复读）。R3 的 test_r3 与 R2 的 test_v3 **一律禁止读取**。

## 4. 判据（PREREG_R4 里定死；可收紧不可放松）

1. **mid（主判据）**：最佳条件的 mid **≥ C0 的 mid**（同 test_r4），且配对差 95% CI（按对话重采样 1 万次）下界 > −2pp。
2. **recall@k**：最佳条件的 recall@k ≥ 0.45（R3 为 0.258）。这是 §1 归因的直接检验——mid 过线但 recall 没动，说明增益来路不明，要查。
3. **profile 护栏（基准改为 C0）**：所有上报条件的 profile **≥ C0 的 profile**（R3 口径下 B0 0.783 / C0 0.698 / R-txt k2 0.722）。**同时并排报以 B0 为基准的数**，供与 R3 直接对照——口径变更是本轮的明确设计决定，须在 REPORT 显著位置声明，不得事后调整。
4. **不卡**：主推条件在深度 200、**partial 口径**下的首 token ≤ 78ms（C0-cache，R2/R3 同卡实测），且不随深度增长、显存不随轮数线性增长。**critpath 口径同时报**（R3 为 187–279ms），并报检索各组件耗时（embed / rerank / 改写 / 拼装）与 TTS 15.75s 预算的关系。
5. **不漂**：循环率 ≤ C0+2pp、think 泄漏 0、长度同档（沿用 R3 的 `h3_drift.py` 规则化口径；judge 不作主判据）。
6. **拆解**：direct/implicit 分开报；R-goldC 与 recall@k 把每个条件的差距拆成「检索 / 读出」两项；R-mm 护栏成立。
7. **update**：如实报告随 k 的变化，不设过线。

## 5. 数据（test_r3 已用掉，R4 需新切 test_r4）

- 用 `r3/code/gen_dialogs_r3.py` 换 seed 生成 **test_r4**，规格对齐 test_r3：≥ 240 对话、≥ 1280 探针、隐式占比 ≥ 30%、mid+update 占比 ≥ 70%，带 gold turn 与 direct/implicit 标签。
- **R3 的一条教训必须吸收**：val_r3 上 R-txt k2 的 mid 比 C0 高 1.0pp，test_r3 上却低 5.4pp（选型集偏乐观 6.4pp），原因是 boost 集全 implicit、分布与 test 不一致。**R4 的选型集与 test_r4 必须同分布**：从新生成的池子里按同一分布切 val_r4 与 test_r4（val_r4 可以小，但不得只含 implicit）。若沿用 val_r3_all 做早期冒烟，须在 REPORT 注明其分布偏置。
- test_r4 先落盘 + 写进 PREREG_R4 + 记 md5 再冻结，**只在 H4 读一次**。

## 6. 阶段

- **S0（≤ 半天）**：读 REPORT_R3 与 `r3/docs/REPRODUCE_R3.md`；写 `PREREG_R4.md`（条件、判据、阈值、切分，带 `date` 时间戳，先于结果）；生成并切分 val_r4 / test_r4 并冻结；下载 A2 的 reranker。
- **V2（val_r4）**：A1 扫 k{2,5,10} → 定 k；A2、A3 各自消融 → 定是否进 A4。每档都报 recall@k 与 profile（双基准）。**若 k=10 的 recall 仍 < 0.4，先写 ASK**——说明召回链本身有结构问题，加预算无用。
- **H4（test_r4，只读一次）**：B0 / C0 / R-goldC / 最佳条件 / R-mm，同解码、同评分器，按 §4 全部判据出数。
- **P4（时延）**：沿用 `r3/code/p3_r3.py` 口径，N=1→200，partial 与 critpath 两口径，含 A3 改写的耗时。

## 7. 收敛（写 `agent/DONE` 前，对照本节原文逐条自查，不以自查转述为准）

1. PREREG_R4 早于所有对应结果；test_r4 只在 H4 读一次（`stat` + md5 可核）；test_r3 与 test_v3 零引用（可 grep 核）。
2. §2 表里 B0 / C0 / R-goldC / 最佳条件 / R-mm 全部有 test_r4 读数；A1–A4 的 val_r4 消融齐。
3. §4 七条逐条给出判定（过 / FAIL / INCONCLUSIVE），数字来自 `r4/results/*.json`，主判据与护栏附配对差 95% CI。
4. P4 有图有 json，partial 与 critpath 两口径齐，组件耗时分项齐。
5. `REPORT_R4.md`：摘要、**profile 判据基准由 B0 改为 C0 的显著声明**、与 R3 的对照表、失败清单、产品建议（最终 k、reranker、是否上查询改写、各自放在哪个时间片）；`r4/docs/REPRODUCE_R4.md`。
6. 负结果如实 REJECTED 并附归因（检索覆盖 / 读出 / 时延 / 分布偏置 各是哪一项）。
7. **选型集与 test_r4 同分布**这一条须在 REPORT 中给出证据（两集的 cls×style 占比表）。

满足 1–7 写 `agent/DONE`，触发独立验收。
