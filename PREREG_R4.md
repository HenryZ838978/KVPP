# PREREG_R4 — Samantha/Joi R4（放宽 prefill 预算）判据预注册

> 首版落盘：2026-12-07 12:31（date 实测）。本文件先于 R4 任何模型读数写入；数据 plan（`r4/data/split_r4.json`、`r4/data/probe_bank_r4.json`，md5 `1b87f1c37acdd67fa97c6a3a4e70ad55` / `69daf3205b76a2eeb2af3b8da26d0717`）已于 12:30:35 先行落盘，**对话文本生成尚未启动**（生成本身不构成读数，与 R2/R3 同口径）。
> 阶段开始后不得修改判据；确需修改必须追加修订记录，注明当时已看过哪些数字。
> 上游任务书：`../GOAL_R4.md`（Henry 2026-12-07 12:25:09 立项）；R1/R2/R3 产物只读，R3 报告见 `REPORT_R3.md`。
> 时间盒：2026-12-09 12:00。

## 0. 模型与解码固定（全部沿用 R3）

- 底座：**Qwen3-8B**（`/cache/zhangjing/models/Qwen3-8B`，Instruct 侧 `enable_thinking=False`——`r2/code/h1_train.py:81` render()，每次生成后检查输出无 `<think`）。
- B0 ckpt = `r2/runs/h0/ckpt.pt`（**只读**，冻结 profile 槽 M=64 + 短窗）。
- 生成解码：greedy，max_new=96，统一文本级停止（EOS / 双换行 / `\n` + 用户名，R3 口径）。
- 检索组件：`BAAI/bge-m3`（召回，dense 余弦）+ `bge-reranker-v2-m3`（重排）；A2 换 `BAAI/bge-reranker-v2-gemma`（ModelScope 下载，显存不够退 layerwise 变体）。transformers 原生加载。
- 检索插位固定为「当前问题紧前」（R3 R32 定选，R-goldC 插法）；超参**只在 val_r4 上选**。
- 所有配对比较：同一 test_r4 集、同解码、同评分器（score3 同款，`r4/data/probe_bank_r4.json`）。
- **test_r3（`r3/data/test_r3.jsonl`）与 test_v3（`r2/data/v3_test_v3.jsonl`）一律禁止读取**（grep 可核）。

## 1. 数据 test_r4 / val_r4 与冻结（先于任何模型读数落盘）

- 生成器：`r4/code/gen_dialogs_r4.py`（复制自 `r3/code/gen_dialogs_r3.py`，**生成逻辑与 R3 完全一致**，仅换 id/seed 段）。
- id/seed 空间（与 R2 300000+/400000+、R3 510000–533999/610000–633999 及其 rng 段 700000/800000/810000 全部无重叠）：
  - **test_r4**：短 560000+i（162 条）/ 长 660000+i（81 条）= **243 对话**，rng=Random(920000+id)；
  - **val_r4**：短 570000+i（64 条）/ 长 670000+i（32 条）= **96 对话**，rng=Random(930000+id)。
- 规格核对（plan_only 实测落盘 `split_r4.json`）：test_r4 **1290 探针 ≥ 1280** ✓；**隐式 416/1290 = 32.2% ≥ 30%** ✓；**mid+update 70.4% ≥ 70%** ✓；带 gold_turn / gold_fid 与 direct/implicit 标签 ✓。
- **同分布保证（GOAL_R4 §5 的 R3 教训）**：val_r4 与 test_r4 由**同一生成器、同一参数（P_IMPL=0.9、探针配额、NT 范围）独立生成**，是同一随机过程的独立样本；val 无 boost、不定向增生。两集 plan 分布（split_r4.json 的 dist_* 键）：隐式 32.2% vs 32.6%、mid+update 70.4% vs 69.7%、cls 占比同档。REPORT 将给出两集 cls×style 占比表作证据（GOAL_R4 §7.7）。
- 生成参数的两处偏离 R3 的说明（均先于数据落盘、无任何模型读数）：① P_IMPL 0.8→0.9 + rng base 重抽（920000/930000）：P_IMPL=0.8 时 6 个候选 seed 段的隐式均 26.1–29.4%，不达 GOAL §5 的 ≥30% 硬规格（R3 的 31.8% 属该 seed 段的抽样运气）；0.9 下重抽段 test/val 均 32%+。选段只看分布规格指标、先于一切模型读数，非挑结果。② 规模 162+81（R3 为 160+80）：160+80 时 plan 实测 1274 探针差 6 个不到 1280，微调至 243 对话 = 1290 探针。
- **test_r4 生成 + QC + 合并 + 记 md5 后永久冻结，只在 H4 读一次**（stat + md5 可核）；QC 唯一允许剔除（轮空/截断/<2 字/含 `<think`），逐条记 `r4/data/qc_log_r4.json`，不补生成。val_r4 可重复读。
- 评分题库 `r4/data/probe_bank_r4.json` 随 plan 落盘，之后不改。

## 2. 条件（GOAL_R4 §2 全表；插位固定紧前）

| 代号 | 定义 | 作用 |
|---|---|---|
| B0 | R2 主条件：mem_0 槽 + 短窗，无检索 | 基线（ckpt 只读） |
| C0 | Instruct 完整前缀 | **主对比基准**（R4 全部护栏与判据以它为分母） |
| R-goldC | oracle 检索（gold 轮）+ 紧前插位 | 上界参照，监控读出 |
| **A1 · k 扫档** | R-txt，k ∈ {2, 5, 10}（k=2 复现 R3 定选） | 主臂：放宽预算 |
| **A2 · 强 reranker** | A1 最佳 k + bge-reranker-v2-gemma | 攻 rerank 截断 |
| **A3 · 查询改写** | A1 最佳 k + 检索前改写（HyDE 假设答案 / 抽取式关键词扩展，val 定二选一） | 攻隐式问召回 |
| A4 · 组合 | A2 + A3（若各自在 val 有效） | 看叠加 |
| R-mm | 最佳条件的错配索引变体（id 移位 +1） | 护栏，必做：mid 须 ≤ B0+5pp |

- 不做（R3 已否）：R-rep、R-fact 主推、阈值门控、wrap 插入形态。
- update 不作主攻：如实报告随 k 变化，不设过线判据。

## 3. 阶段与判据（GOAL_R4 §4 原文转写，定死）

- **V2（val_r4，选型）**：A1 扫 k{2,5,10} → 定 k；A2/A3 消融 → 是否进 A4。每档报 recall@k 与 profile（**双基准：C0 与 B0 并排**）。**关口：若 k=10 的 recall@k 仍 < 0.4，先写 ASK**（召回链结构问题，加预算无用）。
- **H4（test_r4，只读一次）**：B0 / C0 / R-goldC / 最佳条件 / R-mm，同解码同评分器，按 §4 全部判据出数；A1–A4 的 val 消融齐（GOAL §7.2）。
- **P4（时延）**：沿用 `r3/code/p3_r3.py` 口径，N=1→200，partial 与 critpath 两口径，含 A3 改写耗时；有图有 json（`r4/figures/` + `r4/results/`）。

**判据七条（数字来自 `r4/results/*.json`，主判据与护栏附配对差 95% CI，按对话重采样 1 万次 seed 0——R3 同法）**：

1. **mid（主判据）**：最佳条件 mid ≥ C0 的 mid（同 test_r4），且配对差 95% CI 下界 > −2pp。
2. **recall@k**：最佳条件 recall@k ≥ 0.45（R3 为 0.258）。
3. **profile 护栏（基准改为 C0，本轮设计决定）**：所有上报条件 profile ≥ C0 的 profile；**同时并排报以 B0 为基准的数**（与 R3 直接对照）。口径变更在 REPORT 显著位置声明，不得事后调整。
4. **不卡**：主推条件深度 200、partial 口径首 token ≤ 78ms（C0-cache 同卡实测），不随深度增长、显存不随轮数线性增长；critpath 口径同时报；检索组件耗时（embed/rerank/改写/拼装）与 TTS 15.75s 预算关系必报。
5. **不漂**：循环率 ≤ C0+2pp、think 泄漏 0、长度同档（`h3_drift.py` 规则化口径；judge 不作主判据）。
6. **拆解**：direct/implicit 分开报；R-goldC 与 recall@k 把差距拆「检索 / 读出」；R-mm 护栏成立（mid ≤ B0+5pp）。
7. **update**：如实报告随 k 变化，不设过线。

## 4. 纪律

- 每个 REPORT_R4 数字可追 `r4/results/*.json`；负结果 REJECTED 附四归因（检索覆盖 / 读出 / 时延 / 分布偏置）。
- 选型集与 test_r4 同分布证据（cls×style 占比表）进 REPORT（GOAL §7.7）。
- GPU 只用 .037 的 0–5；Samantha ≤ 450 GB（现 317 GB）；/cache 剩余 < 200 GB 停写；R4 新增模型仅限一个更强 reranker。
- 时间盒 2026-12-09 12:00。LLM judge 不作主判据（如用到，走网关 ≤40 RPM，key 不落盘）。

---

## 修订 1 · 2026-12-07 14:29 · test_r4 冻结（S0 收尾）

- 生成 12:33–14:21（gen_r4.sh 六分片；13:06 曾因 val 漏 `--val` 止血，见 PROGRESS，不影响 test 分片）。
- QC（`r4/data/qc_log_r4.json`，14:21:02）：**243/243 全保留、零剔除**；规格复核：探针 **1290**（profile 382 / mid 736 / update 172），隐式 **416/1290 = 32.25% ≥ 30%** ✓，mid+update **908/1290 = 70.4% ≥ 70%** ✓，与 §1 plan 一致。
- **md5：`eec4c1c31cea57d505525828938fbd59`**（14:29 独立复算一致）。自此冻结：只在 H4 读一次，此前零模型读数（A1 五臂仅用 `val_r4_all.jsonl`，grep `--data` 可核）。
- val_r4 同批生成并合并 `val_r4_all.jsonl`（96 对话 / 512 探针，v1_eval 实测），可重复读。

## 修订 2 · 2026-12-07 14:29 · A1 臂表按顾问 R44 调整（判据不动）

- 落笔时已看过的数字（全部为冒烟/预研，非 A1 正式读数）：`r4/results/a2_rerank_smoke.json`（60 探针重排对比）、`r4/results/r_v1_Rtxt_smoke_ceil.json`（4 长对话，recall@50=1.0）。A1 五臂 val 读数落笔时不存在。
- 变更：k5/k10 臂的召回池 **K 10→50**（k=10 臂在 K=10 下 rerank 恒失效，recall 被 embedding@10 封顶，无法回答判据 2）；**新增 ceil 臂 K=50 k=50**（召回天花板先决读数）。k2 臂保持 K=10（R3 对照口径不动）。
- 判据七条零改动；recall 判定口径仍为「读进去的 k 条」，K 池口径仅并排报告（R44 §3）。REPORT 条件表将列 K 列。
