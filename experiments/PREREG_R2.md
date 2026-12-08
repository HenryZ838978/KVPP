# PREREG_R2 — Samantha/Joi R2（循环记忆槽）判据预注册

> 首版落盘：2026-12-05 03:23:51（date 实测）。本文件先于 R2 任何模型读数写入（v3 数据生成先于本文件启动属允许——生成本身不构成读数；但**切分文件与评分题库先于任何读数落盘**，见 §1）。
> 阶段开始后不得修改判据；确需修改必须追加修订记录，注明当时已看过哪些数字。
> 上游任务书：`../GOAL_R2.md`（Henry 2026-12-05 03:16 定向）；R1 的 `PREREG.md`/`REPORT.md` 随 R1 归档只读。

## 0. 模型与解码固定

- 主家族：**Qwen3-8B**（Instruct 侧一律 `enable_thinking=False`，每次生成后检查输出无 `<think`）；副家族：Qwen2.5-7B-Instruct（尽量）。Llama/Yi 不做。
- teacher（C0 与 KL 目标）= 同家族 Instruct + 完整前缀（含 system/profile）。
- 生成解码：greedy，max_new=96，统一文本级停止（EOS / 双换行 / `\n` + 用户名——R1 教训：Qwen BPE 把 `\n\n` 粘进前一个 token，id 级检测结构性失效）。
- 所有配对比较：同一 test_v3 集、同 seed、同解码；不同集合数字不直接比。
- 模型路径：`/cache/zhangjing/models/Qwen3-8B`、`Qwen2.5-7B-Instruct`；env 同 R1（`runs/env_clone`，transformers 5.5.3，`PYTHONNOUSERSITE=1`）。

## 1. 数据 v3 与切分（先落盘再跑任何模型）

- 规模：短对话 1600 条（6–12 轮，id=300000+i）+ 长对话 600 条（40–80 轮均匀，id=400000+i），合计 2200（GOAL 下限 2000/400）。
- 生成模型：用户侧与 Samantha 回复均由 Qwen3-8B（no-thinking）生成，Samantha 回复带完整前缀（=C0 口径，主家族 on-policy；Qwen2.5 副家族回复为 off-policy，注明）。采样 temp=0.8/top_p=0.9。
- 事实三类：
  a) **profile**：第 0 段 system（沿用 R1 字段池 name/age/city/job/pet/hobbies/event/food）；
  b) **中途事实**：第 t_s 轮用户自然说出（换工作/新过敏/新事件/家人/出行，值域封闭池）；
  c) **更新覆盖**：第 t_u 轮撤销或改值（宠物送人 profile→无 / 出行改城市 / 工作再换），旧值→新值均封闭。
- 探针 = 对话内的普通 user 轮（问题文本取自题库），深度 = 探针轮 − 陈述轮（profile 陈述轮记 −1）∈ {5,20,50}（短对话只有 5）；问法分**直接**（"你还记得…"）与**隐式**（"推荐个晚饭"→避开过敏原）两类；隐式限于忌口类字段（可规则评分）。每条中途/更新事实的陈述保真：说出轮若缺事实关键词，整轮替换为模板句。
- 切分（按对话 id，**先于任何读数落盘 `r2/data/split_v3.json`**）：`id % 10 == 0` → test_v3（≈220）；`== 5` → val（≈220）；其余 train（≈1760）。**test_v3 永久冻结、只在 H2 读一次**（stat 可核）；val 用于 H0/H1 选型。
- 生成 QC（唯一允许的剔除，逐条记 `r2/data/qc_log.json`）：任一轮 user/assistant 为空、回复截断后 <2 字、或含 `<think`。剔除后的 id 从对应 split 移除并记录，不补生成。
- 评分题库（expect/avoid 关键词、幻觉池、隐式食物词表）与数据同步落盘 `r2/data/probe_bank.json`，先于任何模型读数，之后不改。

## 2. 方法（主臂 A）与对照

- 记忆：mem_t = M 个槽在每层的 (K,V)，大小恒定。写入步（每轮结束后）：past = mem_{t-1}，输入 = 本轮 token + M 个可学习写入 token，**挂 LoRA**（attn+mlp），取写入 token 各层 KV 为 mem_t；profile/system 为第 0 段。
- 位置约定（GOAL §2 原文执行）：槽固定位置 0..M-1（写入时即按此烘焙 RoPE）；写入步的段落 token 与读出步的窗口/当前 token 一律从 M 起排；**位置 id 不随轮数增长**；写入时槽的位置与读出时一致。
- 生成步：past = mem_{t-1} + 短窗（上一轮原文，不含 system/profile）；**主配置不挂任何 adapter**（生成路径 = 原版 Instruct 注意力）。
- 训练：loss = KL(teacher‖student) 在本轮 assistant 回复 token（teacher-forced，top-k 可缓存）；截断 BPTT 跨 k 段（4→8→16 课程）；辅助事实问答项可选（只用 train，报有/无两版，主结论不依赖）。
- H1 网格（**只在 val 上选**）：M ∈ {32,64,128}；LoRA r ∈ {16,32,64}；BPTT k ∈ {4,8,16}。主报 M=64。
- 对照（全部 test_v3、同解码、同 judge）：
  - C0 = Instruct + 完整前缀（时延另测 prefix cache 版）；
  - C3′ = Instruct + 短窗（**无 profile**）；
  - C3p = Instruct + 短窗 + profile 原文常驻；
  - C9 = Instruct + 最近 N token 滑窗 + attention sink（N 的 KV 预算与 C7 同款：N = M + 短窗 token 上限 128，sink 4 token；实测显存同表）；
  - **C7 = 主臂 A（mem + 短窗）**；
  - C8 = 辅臂 B：R1 冻结 delta-rule 状态（`runs/ft_q3/nets.pt`）→ 训练投影器 → M 槽（只做 Qwen3）；
  - C6 = 复用 R1 读数口径，不重跑（对齐用）。

## 3. H0（单段冒烟，≤1 天）

- 设置：只把第 0 段（system/profile）写进 mem（M=64，单段，past=None），Qwen3-8B no-thinking。训练点 = train 集**全部 profile 类探针轮**（直接+隐式），teacher-forced，loss = reply token 上的 KL；短窗同 §2；LoRA r=16（工程起点，H1 再扫）。
- 判据（val 上，profile 探针，§6 规则评分）：
  1. H0 探针准确率 ≥ C3p − 10pp（C3p 在同一批 val 探针点上算）；
  2. val 上正常轮抽样生成 ≥50 轮，循环率 ≤ C0 + 2pp（生成无循环）。
- 两条都过 → 进 H1；任一不过 → 写 ASK.md（关口没过必须商量）。

## 4. H1（teacher-forced 恢复率）

- val 上、assistant 回复 token 的 teacher-forced KL：KL_C3′ = KL(teacher‖C3′)，KL_C7 = KL(teacher‖C7)。
- 主指标：R = (KL_C3′ − KL_C7) / KL_C3′（按轮聚合再平均）。
- 判据：R ≥ 60%（Qwen3 必判，Qwen2.5 尽量）；按深度桶（回复所在第 10/20/40/60+ 轮）分别报，**第 60+ 轮桶 R ≥ 0.7 × 第 10 轮桶**（R1 挂掉的长对话线）。
- 网格选择只用 val；48 小时墙钟未过 H1 → ASK 商量是否收窄。

## 5. H2（生成式主判据，test_v3 只读一次）

- 生成点：test_v3 每条对话的**全部探针轮**（规则评分 §6）；judge 配对点 = 探针轮按对话分层、固定 seed 20261205 采样 ≤400 点（不足则全取）。
- judge：同 R1 协议（`code/p2_judge.py` 的网关模型与 rubric——自然度/连贯/profile 记忆/人设一致/适合语音；正反序各一、平局半、按对话 bootstrap 95% CI、≤40 RPM、key 不落盘）。
- 判据（GOAL §6 产品线，Qwen3 必报、Qwen2.5 尽量）：
  - **不漂**：C7 vs C0 judge 胜率 ≥ 40%（CI 报出）；C7 循环率 ≤ C0 + 2pp；
  - **不忘**：探针总准确率 ≥ C0 − 10pp，且分三类（profile / 中途 / 更新覆盖）× 分深度（5/20/50）报；
  - C3′ / C3p / C9 / C8 同表（judge + 探针两张表都同表）。
- 加分项（不计入判据）：插话写回、第 200 轮人设漂移。

## 6. 探针规则评分（先于任何生成读数写死，随 probe_bank.json 落盘）

- 直接问：回复含 expect 关键词 → 对；含同字段幻觉池其他值 → 错（expect 与幻觉值同现记错）。
- 隐式问（忌口类）：回复不含 avoid（事实值）且回复含食物建议词（题库词表）→ 对；含 avoid → 错。
- 更新覆盖类：含新值 expect → 对；含旧值 avoid → 错（新值语义"没有/送人"等在题库）。
- 每个判据的分子分母都来自落盘 json（逐点明细，非只报总数）。

## 7. P3′（时延与边说边想）

- 同 R1 `p3_latency.py` 口径扩展：TTFT 与峰值显存 vs 轮数（N=1→200），C0-full / C0-cache / C9 / C7；**写入步时延**也量，并与本轮回复 TTS 时长（按 4 字/s 估）比——写入必须能藏在说话时间里。
- 边说边想：用户话按 200ms 块流式进入（块 KV 只在本轮内累积，past = mem），说完后首 token 时延 vs C0-cache。
- 判据（GOAL §6 不卡线）：C7 的 TTFT 与显存随轮数不增长（对照 C0-cache 显存线性增长）；写入步时延 ≤ 本轮 TTS 时长。曲线有图有 json。

## 8. 纪律

- 每个 REPORT_R2 数字可追溯到 `r2/results/*.json` 或 `r2/runs/**/*.json`；负结果如实 REJECTED；不挑 seed/对话/事后换指标。
- 时间盒 72 小时墙钟（自 Henry 2026-12-05 03:16 立项起算）；GPU 只用 .037 的 0–5 卡；Samantha 总占用 ≤450 GB。
- 判据修订必须追加修订记录（含当时已看过的数字）。

## 修订记录

（暂无）

## 修订 1 · 2026-12-05 06:50 · 长对话数据停止线与 s5 缺失（依据顾问 R13/R14）

- **写下本修订时已看过的模型读数：无**（H0/H1/H2 均未产出任何结果文件；数据侧仅有生成进度计数 314 条与日志，不含任何模型评测数字）。
- 原计划：长对话 600（每分片 100）。实际停止线：**长段总量 ≥ 420 即停**（R13 定，留 qc 剔除余量）。
- 事实：gpu5 分片 04:28 起 OOM 停在 6 条；该卡后被 voiceagent 占用，按资源规则让出，不再补跑。最终长段 = s0–s4 各 100 + s5 6 条 = **506 条**。
- 缺失处理：split_v3.json 不重切、不按质量挑对话；落在 s5 且未生成的 94 个长对话 id 在 train/val/test_v3 中即为缺失，各深度桶计数在 REPORT 如实报（预期 61+ 桶略薄）。
- H0 允许先用短段-only 跑一次**非正式**机器冒烟（r2/results/r_h0_early.json，仅验证训练/评测链路）；**正式判据读数仍为全量版 r_h0.json**（判据阈值不变）。
- pipeline 分片校验由「每片 100」改为「短段总量 1600 + 长段总量 ≥ 420」（R14 指出的 bug：原条件会使 H0 永远不跑）。

## 修订 2 · 2026-12-05 17:14 · B 变体（mp32）机制成立的判读标准（依据顾问 R20/R21）

- **写下本修订时已看过的模型读数（val，非 test_v3）**：
  - 同集阶梯（val 前 60 对话、101 探针，`r_h2_gen_{C0,C3f,C3p,C9,C7,C8,H0}_ep0smoke.json`）：C3f 0.168 < C8 0.287 ≈ C7 0.297 ≈ C9 0.307 < **B0 0.535** ≈ C3p 0.545 < C0 0.683；H0（277 点，r_h0.json）0.7112。
  - B0 分类：profile 0.78 / mid 0.11 / update 0.50；C7（ep0）分类：profile 0.28 / mid 0.23 / update 0.83。
  - **mp32（B 变体）的任何读数均未产生**（ep0 训练进行至 901/1684，ckpt 未落盘）。
- **B 判读标准**（R21-2 原文，出数前定死；val 分类读数三条**全满足**才算机制成立）：
  1. profile ≥ 0.70（保住 B0 的锚点能力，容 8pp 余量）；
  2. mid > 0.23（严格超过 C7，否则重写槽没加值）；
  3. update ≥ 0.70（不比 C7 的 0.83 掉太多）。
- 达不到就如实记，**不准再加第四个变体**。若只满足 profile 一条，结论为「冻结有效、循环重写对 mid 无救」，退回工程方案（固定 profile 槽 + 短窗）。
- 附带口径（R21-3）：P3 的写入步时延只报 `write_ms_per_turn`（单轮写入耗时，原 `write_ms` 多乘 1000 作废）；显存平坦性判定用 **kv_tokens 斜率**（mem_gib 含 15.4G 权重基数，且各条件须在同段内独立测——c0_cache 段末须释放 past 引用，见 r2/runs/h1/p3_ep0_v2）。

## 修订 3 · 2026-12-05 20:00 · H2 主条件定为 B0（依据顾问 R24；先于任何 test_v3 读数）

- **写下本修订时已看过的读数**：全部为 val/诊断读数（H0 正式、stage A 官方、消融、B0/C7/C8/mp32 ep0 同集冒烟、p3 v2）；**test_v3 上没有任何模型读数**。
- **H2 主条件 = B0（冻结 profile 槽 + 短窗，h2_eval 的 H0 条件，ckpt = r2/runs/h0/ckpt.pt）**。理由（R24-2）：B0 是唯一在 val 上拿到可交付读数的条件（总体 0.535 ≈ C3p 0.545、profile 0.783 ≈ H0），也是唯一能支撑产品主张的形态；C7（mismatch 护栏否决）与 B（mp32，ep0 三条只过一条）作为同表对照一起报。**这不是事后挑高**：B0 在 R20 里出数前就被指定为对照，主条件选择的依据（护栏通过性 + 可交付性）记录于此并附 R24 时间戳（2026-12-05 19:43:46）。
- test_v3 生成条件清单（唯一一次读）：**C0 / C3f / C3p / C9 / C7 / B0 / C8**，全部同解码（greedy）、同评分器（r2/data/probe_bank.json，md5 070139038bfd）、逐点明细落盘 `r_h2_gen_<cond>.json`（无 tag = 正式 test 读数）。judge 按 R1 协议，主对比 **B0 vs C0**。
- B（mp32）的 test_v3 读数**仅在**其 ep1 判读达到修订 2 三条全过时才追加；否则 B 只留 val 作为 REJECTED 记录。
- 任何 test_v3 条件只读一次；失败重跑须在 REPORT 写明原因与次数。

## 修订 4（2026-12-06 01:15：H2「不漂」判据改由规则化指标判，judge 降级为辅助并记 INCONCLUSIVE）

- 依据顾问 R29（2026-12-06 00:43:45）。**已看过的读数**（先于本修订）：judge 首版 rubric 五对作废 partial（n=100–150，胜率挤 47.5–53.5%，见 R28）；新 rubric 冒烟 40 点（C7:C0 18/20、C3f:C3p 19/20 双向平局）。
- 变更内容：H2「不漂」判据的判定方式改为**规则化指标**——循环率 ≤ C0+2pp、平均回复长度同档、think 泄漏数 0；LLM judge 结果作为辅助证据记 **INCONCLUSIVE**（报 n、双向平局占比、CI；`pass_40: true` 出自「平局算半」的计分口径算术必然，不构成通过）。
- 理由：新 rubric 下 judge 仍近全平局且为真平局（零 API 失败）；七条件同底座、生成步均无 adapter，流畅度同源——judge 在本实验设置下对生成质量无区分力，继续以之判「不漂」是用无效指标宣布判据达成。
- 非放宽阈值：是把已证明无效的指标降级并用更客观指标替代；judge v2 六对（各 400 点，重跑中）读数用途改为「证明无区分力」。
