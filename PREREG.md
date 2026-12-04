# PREREG — Samantha/Joi 判据预注册

> 首版落盘：2026-12-03 23:47:01（stat 实测 mtime；初版头部误写 22:30，系估计值，见修订记录 R1）。
> 本文件先于 P1.5/P2/P3 的任何结果写入。
> 阶段开始后不得修改判据；确需修改必须追加「修订记录」，注明已看过哪些数字。
> 记号沿用 P1：IF/IS/BF/BS；KL 均为 teacher-forced KL(IF‖·)，test 集报告。

## 0. 模型与解码固定

- 四对：Qwen2.5-7B(±I)、Yi-1.5-6B(±I)、Llama-3.1-8B(±I)、Qwen3-8B-Base/Qwen3-8B。
- Qwen3 Instruct 侧一律 `enable_thinking=False`，并检查输出不含 `<think`。
- teacher 生成：greedy，max_new=96，同 P1（`p1_oracle.py`）。
- 所有配对比较：同一 test 集、同 seed、同解码；不同集合的数字不直接比。

## 1. P1（含 Qwen3 补跑）

- 复核已过（results/summary.txt 重生成，与 GOAL §1 一致）。
- Qwen3 补跑输出 `results/r_qwen3/`，跑 summarize 后并入四家汇总表。
- 判据（描述性，无阈值）：every4/256 恢复率、mean steering 无效、linpred R²，与三家趋势对照。

## 2. 数据 v2（P1.5 用）

- 规模：≥ 2000 条；其中 ≥ 300 条长对话（30–60 轮，均匀覆盖 30/40/50/60）。
- 探针：末句 30% 为 profile 记忆探针（短、长对话同比例）。
- id 规则：短对话 100000+i，长对话 200000+i，与 P1 数据（0–239）不重叠。
- 切分（按对话 id，固定不动）：`id % 10 == 0` → test；`id % 10 == 5` → val；其余 train。
  test ≈ 10%，val ≈ 10%。任何阶段不得用 test 调参。
- 用户侧与历史由 Qwen2.5-7B-Instruct 生成（沿用 P1 流程，池子扩充）；
  各家族 teacher 回复由各自 Instruct 生成（Llama/Yi/Qwen3 为 off-policy，结果注明）。
- 目标 token 量：test 集 ≥ 8k token/家族（P1 为 1.1–1.4k）。

## 3. 关口 G1（局部映射）

- 设置：Qwen2.5 上先做。逐 token 网络 f_l(h_BS) → 每 4 层、秩 256 校正，
  真实注入 base，loss = KL(IF‖student)，train/val 调参，test 报告。
- 主指标：test 恢复率 R = 1 − KL(student)/KL(none)，none = BS 无注入。
- 参照（R1 修订）：oracle 分母 = **在 v2 test 集上重新跑的 oracle every4/256**，
  不直接沿用 P1 的 +69%（P1 是另一批数据）；注入层 = range(1, L−2, 4)，
  **排除最后两层**（P1 结论 4）。
- **通过判据：R ≥ 0.5 × R_oracle（同一 v2 test 集）**，且 top1 一致率 > BS 基线。
- 未过 → 记 REJECTED + 原因；先在 ASK.md 商量再换路线，不直接跳 P2。

## 4. 关口 G2（状态增益）

- 设置：G1 之上加循环状态（先 GRU，后 Mamba2），base 流式读被截掉的
  profile+历史（只读一次），状态作为 f_l 条件输入。
- **错配历史对照（R1 修订新增）**：同一 router，状态改喂另一条对话的
  profile+历史（同长度分布、随机配对、固定 seed）。G2 的增益必须是
  *真历史* 相对 *错配历史* 的增益，不是相对 G1。
- 主指标（test 集）：
  a) probe KL(真历史) ≤ 0.9 × probe KL(错配历史)（相对改善 ≥ 10%）；
  b) 错配历史不比 G1 好超过 3%（否则增益是容量不是记忆）；
  c) 长对话第 40/60 轮的真−错配改善 ≥ 第 10 轮改善的一半（增益不随轮数归零）；
  d) nonprobe 不恶化：KL(G2, 真历史) ≤ KL(G1) × 1.05。
- **通过判据：a+b 同时成立**（c、d 为护栏）。负结果如实记，G2 无增益则 ASK.md 商量。

## 5. P2（端到端蒸馏 + 生成式评测）

- router 参数量 50–300M；读/写层、秩、状态维度小网格扫（网格先写进实验计划再跑）。
- 对照组：C0/C1/C2/C3/C4/C5/C6（定义同 GOAL §3 P2），四家齐全。
- 生成式评测：held-out 对话第 10/20/50 轮自由生成，greedy（与 teacher 一致）。
- judge：LLM 网关模型（非被测家族），rubric：自然度/连贯/profile 记忆/人设一致/适合语音；
  位置正反各一次，平局算半，按对话 bootstrap 报 95% CI。
- **通过判据（GOAL §4.3 原文）：C2 对 C0 胜率 ≥ 40%（Qwen2.5 与 Qwen3 报 CI）；
  profile 探针准确率 ≥ C0 − 10 个百分点；C1/C3/C5/C6 同表。**

## 6. P3（时延与边说边想）

- 同一张 4090：TTFT、显存随轮数 1→200；C0（HF prefix cache）vs C2。
- 边说边想：用户话 200ms/块流式进 router 状态，测用户说完后首 token 时延 vs C0。
- 判据（描述性）：曲线有图有 json；C2 的 TTFT 不随轮数显著上升（斜率 < C0 的 10%）。

## 7. 纪律

- 每个 REPORT 数字可追溯到 results/*.json。
- 负结果写 REJECTED；不挑 seed/对话/事后换指标。
- judge 限速 ≤ 40 RPM；key 不落盘。

## 修订记录

- **R1 · 2026-12-03 23:55:07**（顾问 REPLY R1；此时无任何 P1.5/P2/P3 结果）：
  1. 时间戳更正：首版头部误写 "22:30"，实测 stat mtime 为 23:47:01，已改。
    所有后续时间戳一律用 `date "+%F %T"` 实测，不用估计值。
  2. G1：oracle 分母改为在 v2 test 集上重跑（不用 P1 的 +69%）；注入层
    排除最后两层（range(1, L−2, 4)）。
  3. G2：新增「错配历史」对照（同长度分布、固定 seed 随机配对），主判据
    改为真历史 vs 错配历史；新增 b) 错配不比 G1 好 >3% 的容量护栏。

- **R2 · 2026-12-04 01:14:47**（数据补充；此时无任何 P1.5 模型结果，只看过数据分布统计）：
  长对话 320 条质检后轮数分布为 30–60 连续均匀，但恰好 60 轮仅 9 条、
  ≥55 轮约 59 条，G2 判据 c（第 60 轮真−错配改善）在 test 子集会偏薄。
  补充生成 120 条 50–60 轮长对话（id 200320+，同生成器、同池子、tmin=50），
  合计 440 条长对话。切分规则不变（id%10）；判据、阈值均不变。

- **R3 · 2026-12-04 01:21:02**（数据事故 + 短数据扩充；此时**无任何 router/student 结果**，
  只看过：v2 短集 QC 统计、oracle.json〔none KL 1.084 / oracle KL 0.330 /
  R_oracle 69.5%，已备份为 oracle_short1900.json〕、test token 量 5027）：
  1. 工程事故：补充生成脚本误用已存在的文件名 data/v2_short_s0.jsonl，
    原 634 条短对话被截断丢失；采样未固定种子，内容不可复原 → 同 id 槽位
    重新生成（rng 种子绑定 id，profile/探针/轮数不变，仅对话文本不同）。
    teacher.json/g1collect.pt 中这 634 条的旧行已作废重算。
  2. 扩充：test token 量 5027 < §2 目标 8k → 补 1100 条短对话
    （id 101900–102999）；连同 R2 的 120 条 50–60 轮长对话，最终
    v2 = 短 3000 + 长 440，切分规则不变，判据/阈值均不变。
  3. oracle 分母将在最终 test 集上重跑（旧值仅作参照留存）。

- **R4 · 2026-12-04 06:33:35**（G2 v2 结构变更，顾问 REPLY R2；此时 v2 的 router 尚未训练，
  已看过的数字仅：G2 v1 REJECTED 读数〔results/r_g2_qwen25.json〕、
  诊断 diag_state.py 的可解码性、四家族 oracle 分母〔r_*_v2/oracle.json〕）：
  1. G2 v1（GRU 向量状态 + 加性 g_l(s) 注入）判 REJECTED，保留为负结果；
    根因：读出与当前 token 无关，等价于条件化 steering 向量（P1 已证无效）。
  2. G2 v2 结构：矩阵状态 + 逐 token 查询读出——写入端逐 token（不池化），
    读 2–3 层（L/4、L/2、3L/4）；状态用 gated DeltaNet（或 Mamba2），
    多头矩阵（如 8×128×128）；读出端 q_t = W_q h_t，r_t = Sᵀq_t，
    delta_l = f_l(h_t) + W_{o,l} r_t（W_o 零初始化，起步等价 G1）；
    f_l 冻结热启动自 G1。
  3. 训练加权：w_t = 1 + α·KL_t(IF‖IS)（逐 token 历史依赖度，离线算），
    α 用 val 调；报告 α=0 与最优 α 两版。辅助事实头（可选、小权重）：
    报有/无两版，主结论不得依赖它。
  4. 判据 a/b/c/d 与 §4 完全相同，不变。G2 v2 先只做 Qwen2.5，
    通过后再推广三家族。

- **R5 · 2026-12-04 08:15:47**（G2 v2 结果改判实现缺陷 + v3 修复方案，顾问 REPLY R3；
  已看过的数字：G2 v2 α=0/α=1.0/fact_reg 三版读数〔results/r_g2v2_qwen25_a0.json、
  _a1.json、_freg01.json〕及 diag_state2 诊断、decay 初始化的独立验证
  —— v2 每 token 保留 exp(-0.05)，历史中位 730 token，整段累积保留 1.4e-16，
  状态物理上为空）：
  1. G2 v2 三版（α=0 / α=1.0 / fact_reg=0.1）的判据失败定性为**实现缺陷
    （decay 初始化 bug），不构成对路线的判定**，不作为负结果与 v1 并列；
    其 9.8% 真历史增益归因于 W_o/W_q 新参数容量（b 护栏正确报警）。
  2. G2 v3 修复（train_g2v2.py --decay）：none（g≡0 纯 delta rule，上界验证
    优先）/ norm（g 按序列长度 T 归一化，整段累积保留 ~0.6，长短一致）/
    std（每 token 5e-4）。每次训练前后打印健康检查（S.norm 中位数、
    exp(sum g) 中位数）。
  3. 判据 a/b/c/d 仍与 §4 完全相同，不变。G2 v1 的 REJECTED 维持不变。

- **R9 · 2026-12-04 13:34:23**（final_test 切分；切分前未看该集合任何读数；顾问 R6 11:26:55 / R7 12:27:00 指令）：
  1. 原 test 集（id%10==0，344 条）在 v3 选型过程中被读过 12 次（B5/B6/B7/β/B3/α 扫描等），
     **作废为选型集**，其全部读数保留并在 REPORT 标注「有择优偏差」。
  2. **final_test**：从 train（id%10 not in (0,5)，2752 条）中按 id 升序 +
     `torch.Generator().manual_seed(20261204)` 随机置换取 344 条（`code/cut_final_test.py`，
     id 列表 `results/r_qwen25_v2/final_test_ids.json`）。剩余 2408 条为新 train。
  3. 判定流程：**配方冻结为 α=0.25 版**（B6 fact_reg 0.1 + B7 read_reg 0.1/read_pos 3 +
     α=0.25，decay none、f_l 冻结），在 2408 条上重训一次，final_test 上评估一次，即为 G2 正式结论。
     **不再新增变体**；若 a 不过即 REJECTED，不回试。
  4. a 判据边界：final_test 结果必须**一并报 bootstrap 95% CI**（按对话重采样 ≥10000 次）；
     若 CI 下界跨过 10%，结论写「点估计通过，CI 包含阈值，证据不充分」。

## R10 · P2 执行计划（2026-12-04 15:40:07 实测；判据沿用 §5 不变，本节只补执行细节）

P2 尚未开跑任何读数。以下执行细节先于结果落盘：

1. **router 架构不另扫网格**：P2 的 router = G2 关口定稿的冻结架构（DeltaWrite 层 L/2+3L/4 逐 token 特征 + ReadProj H=8/dk=dv=128 + 7 注入层 Bottleneck，f_l 冻结）。理由：G2 关口验证的就是这套架构，P2 换架构会使 G1/G2 与 P2 结论脱钩；GOAL §3 P2 的「读层/写层/秩/状态维度小网格」视为已由 G2 诊断链（v1 REJECTED→v2→v3→B6/B7→α）完成的探索，不再重扫。如顾问不同意此解释，请在 REPLY 指出。
2. **模型/数据**：四家族，G2 权重 = 各家族全干净链 final 权重（`runs/g2v3_qwen25_ftest_clean/nets.pt`、`runs/ft_{llama31,yi15,q3}/nets.pt`）；生成集 = final_test（343/344 条，G1/G2 均未见过）。
3. **生成点**：每条对话在第 10/20/50 轮截断生成 assistant 回复（对话不足该轮数则跳过该点；预计第 10 轮 ~170 条、第 20 轮 ~45 条、第 50 轮 ~24 条，共 ~239 点/条件）。截断后该轮 user 已给定，生成 assistant 回复。
4. **解码**：greedy（与 teacher 一致），max_new_tokens 96，遇换行×2 或 EOS 停（口语短回复）。
5. **对照组实现**：C0=Instruct+完整前缀（=teacher 同款）；C1=Base+完整前缀+URIAL 式 5-shot（few-shot 从 train 池采样固定 seed）；C2=Base+router+短窗（主实验，短窗=最后 1 轮，与 G1/G2 训练口径一致）；C3=Instruct+短窗；C4=Instruct+router（同 C2 注入但 Instruct 底座）；C5=Base+静态 steering（P1 every4/256 秩 256，每轮同向量）；C6=Base+router 虚拟 KV 槽（把 ReadProj 输出改为写入 KV 残差的虚拟前缀 token，等参数量对照——实现细节：把 delta 作为 8 个虚拟 token 的 KV 注入）。
6. **judge**：llm-center 网关（非四家族模型），每对正反序各一次、平局算半；rubric=自然度/连贯/profile 记忆/人设一致/适合语音（总分判定 win/tie/loss）；按对话 bootstrap（对话内多轮点归同一对话）报 95% CI。调用量预算：主判据 C2 vs C0 全四家族 ~239 点 ×2 序 ×4 家族 ≈ 1.9k 次调用；C1/C3/C4/C5/C6 vs C0 同表（qwen25+qwen3 为主，llama/yi 酌减到第 10/50 轮）≈ +2.8k 次；≤40 RPM 下总时长 ~2 小时。
7. **profile 探针**：生成回复后接探针问题（final_user 为 probe 问题的对话），直接判 profile 事实准确率（规则匹配 city/pet 等实体，答案表在数据里），对 C0 报差值。
