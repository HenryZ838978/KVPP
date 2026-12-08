# PROGRESS — R4

## 当前状态
- 阶段：**R4 收敛收尾完成。R47/R48 已读并执行；Q22 已答（R48，裁定 A：如实 FAIL 收尾）；REPORT_R4 按 R48 口径终稿；不写 DONE。**
- **最终判定（七判据六过一败）**：判据 1 mid +1.36pp **过（弱）**；判据 2 recall 0.599 过；判据 3 profile **FAIL**（C0 口径 −1.31pp；B0 口径 −5.24pp CI[−9.60,−1.08] 显著破线）；判据 4 75.6ms 过；判据 5 过；判据 6 过；判据 7 报告项。
- **不写 DONE**：判据 3 FAIL，R48 裁定不救护栏、不补跑新臂（test_r4 唯一读取已用）；R5 方向（读出/干扰鲁棒性：插入轮摘要压缩、插位后移、k 自适应、cls 路由验证）留 Henry 拍板。
- 下一步：无待办实验；等 Henry 巡检读 REPORT_R4 终稿。

## 缺口
- 无实验缺口。报告/复现手册/图/json 全部落盘，数字可回链 `r4/results/*.json`。
- 历史纪律注记保留：硬规则（新脚本先冒烟）全程执行；matplotlib 在 samantha env 内（勿用 `-S` 测）；CJK 字体复用 r3/figures（只读）。

## 待商量
- （无未答问题。）

## 日志

### 2026-12-07 19:52 · 巡检 5：执行 R47/R48 收尾裁定，REPORT_R4 终稿（R48 口径），Q22 标已答
- 读 REPLY.md：**R48（18:30，H4 收尾裁定）+ R47（17:35，归因纠偏）**，Q22 在 R48 之前已被实质回答（裁定 A）——ASK.md 已标「已答 → R48」。
- **REPORT_R4 按 R48 逐条改写**（本轮全部编辑，无新实验）：
  - §0 一句话结论改为 R48 定调：**不得写「R4 验证了放宽预算有效」**——覆盖提上去了（0.275→0.599）但 mid 只换回 +1.36pp 且全在 direct（implicit 31 正/31 负等量换手，净 0）；profile 护栏 FAIL；R3「缺口在检索覆盖」归因被证伪，剩余缺口在读出与干扰鲁棒性。
  - **新增 §6.5**（R48 裁定的本轮最有价值读数）：①（C0_sc, Rtxt_sc）**四格配对计数表**（mid/direct 净 +10、mid/implicit 31/31 净 0、update 净 −6；update/implicit C0 0.7692→Rtxt 0.5000，n=26）；②**mid 缺口三段归因**（覆盖段 +3.08pp CI 含 0 / 形式段 +3.08pp 含 0 / 残余段 49.3pp val、48.1pp test——结构性上限）；③**gold 在 k 内 × 答对四格表**（k2→ceil 在内答对率 0.510→0.462 单调降，「在内答错」48→192 单调升；test k5 294 在内答错）。
  - §7 判据 1 改「**过（弱）**」并注顾问独立复算 CI[−1.60,+4.24] 同判；判据 3 行与披露段按 R48 重写：**点估计 FAIL 不用 CI 含 0 改判**，B0 并排口径 −5.24pp CI 上界 −1.08 **显著破线**，基准切换声明明写「**口径从 B0 改成 C0 把一个显著的 profile 退化变成了不显著的退化**」（正文段落非脚注）。
  - §7.5 新增 **cls 级路由建议**（R48 §5.5）：profile→B0 纯常数槽（0.7749 全场最高、零时延）、mid/direct 与 update→Rtxt k5、mid/implicit→检索可关（净 0 且有 31 点破坏）；注明需独立集验证路由本身。
  - §8 新增两条负结果：判据 3 FAIL（四选一归因：读出/干扰鲁棒性）与 implicit 等量换手（四档 k 均无净增益，改进空间在读出侧）。
  - §2 新增 val→test 无偏移句：mid−C0 val +1.71pp → test +1.36pp（收窄 0.35pp），R3 的 6.4pp 偏差未再现，反证 val 切分修对（R48 §5.1 要求明写）。
  - 修复一处编辑事故：§6.5 曾误插进 §4，已移至 §6 之后正确位置。
- 纪律自查：本轮零新实验、零 test_r4 接触（纯报告编辑）；GPU0–5 全空、磁盘 /cache 剩 517G > 200G 线、Samantha 317G ≤ 450G；REPORT 无占位符（grep 核过）。
- R4 全链闭环：S0 冻结 → V2 选型（A1 过/A2/A3 REJECTED）→ P4 定 k=5 → R-mm 护栏 → H4 一次读取 → 七判据判定 → REPORT/REPRODUCE 终稿。

### 2026-12-07 19:17 · 巡检 4（续）：H4 全部落盘，七判据六过一败，REPORT_R4 成文，ASK Q22 等裁定
- **H4 全出**（五条件 + drift + verdict，`r_h4_verdict.json`）：

  | # | 判据 | 数字 | 判定 |
  |---|---|---|---|
  | 1 | mid ≥ C0，CI 下界 >−2pp | **+1.36pp CI[−1.48,+4.14]**（n=736） | 过 |
  | 2 | recall@k ≥ 0.45 | **0.599**（R3 0.258） | 过 |
  | 3 | profile ≥ C0 | **−1.31pp** CI[−4.39,+1.78] | **FAIL** |
  | 4 | 不卡 | d200 partial 75.6ms ≤78 且 ≤参照 77.1；饱和段斜率 −0.011ms/轮 | 过 |
  | 5 | 不漂 | loop 0/0/0、think 0、长度比 1.06 | 过 |
  | 6 | 拆解+R-mm | Rmm−B0 −1.49pp CI[−4.39,+1.50] 界内 | 过 |
  | 7 | update | 0.302（vs C0 −3.5pp / vs B0 +22.1pp） | 报告项 |

- **判据 3 机制归因**（写入报告）：干扰 ∝ 插入量——RgoldC 插 1 条 gold 轮 profile 与 B0 完全持平（0.7749），k5 插 5 条 −1.31pp，Rmm 错配 −13.35pp；vs B0 口径 R4 −5.2pp 优于 R3 −6.1pp；统计上 CI 含 0（与 C0 打平）但预注册为点比较，不改判。
- **结构性发现**：R4 mid 增益全部来自 direct 侧（+2.2pp，implicit ±0.0pp——R3 时 implicit 落后 7.9pp 已补平）；读出余量（RgoldC−Rtxt）6.5pp——缺口从检索覆盖移到读出侧；RgoldC−C0 mid +7.88pp CI[+2.75,+12.88]（oracle 检索显著超 C0，R3 时这一条是负的）。
- **REPORT_R4.md 终稿**（无占位符）：§0 一句话结论（六过一败不写 DONE）、§2 §7.7 同分布表（最大占比差 1.36pp）、§6 五条件全表+配对 CI+拆解、§7 七判据表+判据 3 诚实披露与两处口径注记（R3 同法深度趋势；mem_gib 峰值 vs 持久态）、§8 负结果、REPRODUCE_R4.md 成文。
- **ASK Q22**（19:15）：判据 3 差 1.31pp、test 已用完，选项 A 收尾（倾向）/ B 立项 R5；等待期间不启动任何 test 级实验。
- 修正 h4_verdict.py 两处判定口径后重跑：①判据 4 深度项改 R3 同法（饱和段 d30→d199；原五点斜率规则是我自创、非预注册口径，弃用）；②判据 3 补配对 CI（判定仍按点比较）。json 以最终版为准。
- 资源：六卡全空（全部评测完）、Samantha 317G ≤ 450G、/cache 剩 520G > 200G 线。

### 2026-12-07 18:00 · 巡检 4：H4 出数大半（best/mm/B0 落盘），drift 终评在收尾，REPORT 骨架成文
- 读 HENRY.md（无新指令）、REPLY.md（无新回复，最新仍是 R44 已执行）、ASK.md（无未答）。
- **已落盘 test 读数**（`r_v1_{B0,Rtxt_tr4_best,Rmm_tr4_mm}.json`，n 与预注册完全一致：mid 736 / profile 382 / update 172）：B0 mid 0.254 / profile 0.775 / update 0.081；**best（Rtxt k5）mid 0.454 / profile 0.723 / update 0.302 / recall@5 0.599（判据 2 过线）**；Rmm mid 0.239（−B0 1.5pp，护栏方向对）/ profile 0.602。判据 1/3 的 C0 分母还在跑（ref 臂 C0 段 600/1290 @21.2min，预计 ~18:50 全齐含 RgoldC）。
- **drift**：val 冒烟三条件全净（loop 全 0、think 全 0、长度 83.8/81.2/86.5 同档）→ test 终评已发（17:14:22，GPU4，378 正常轮，Rtxt 段 300/378 @13.4min，~18:05 完）。
- **REPORT_R4.md 骨架落盘**：§1–§5、§7.5、§8 全部成文（设计、数据冻结、V2 读数、P4 时延全表与 no_grad 口径声明、产品建议、A2/A3 负结果带四选一归因与 caveat），§6/§7/§9 留待 H4 判据。§7.7 的 cls×style 同分布表将从 *_tr4.json 的 per_point 算（不再触碰 test_r4.jsonl）。
- 监听：bd9k4osrh（drift 结束 + RgoldC 落盘 → 自动唤醒跑 `h4_verdict.py`）。
- 资源：GPU1（ref）/GPU4（drift）本任务占用，其余空；磁盘 580G 剩余；无越界。

### 2026-12-07 17:00 · 巡检 3（续五）：R-mm 护栏 val 过关，H4 发车（test_r4 唯一读取），drift/判定脚本/图就绪
- **R-mm 护栏 val 过关**（`r_v1_Rmm_vr4_k5K50mm.json`，512 探针配对 bootstrap）：Rmm−B0 mid **−0.68pp CI[−5.42,+4.58]**，远在 B0+5pp 界内；附带读数：profile 被错配检索明显压低（0.587 vs B0 0.813，−22.6pp，常数槽对污染敏感——如实报，不影响 mid 护栏）；update +3.1pp 无碍。
- **H4 发车（16:51:56）**：test_r4 冻结 md5 独立复算一致（`eec4c1c3…`）后启动 `r4/runs/h4.sh`：GPU1 ref（B0,C0,RgoldC `_tr4`）/ GPU2 best（Rtxt K50 k5 `_tr4_best`）/ GPU3 mm（`_tr4_mm`），1290 探针/臂，预计 ~18:00 前后齐；监听 bkn5ni6h2。三臂配置均为已在 val 全量跑过的原样命令（硬规则的 val 全量即冒烟），未新造未验证配置。
- **判据 5 的 drift 跑法**：R3 h3_drift 移植为 `r4/code/h4_drift.py`（口径零改动，K/k 默认改 50/5），先 val 冒烟（GPU4，153 正常轮 × B0/C0/Rtxt，顺带得 val「不漂」读数），过则上 test_r4（属 H4 判据全表的一部分，选型已在 val 冻结，无窥探）。
- **`h4_verdict.py` 就绪**：七判据 + R-mm 护栏 + direct/implicit 拆解 + R-goldC 读出天花板，逐条输出过/FAIL/INCONCLUSIVE，数字全部回链 `r4/results/*.json`。cls×style 分布表（§7.7）将从 *_tr4.json 的 per_point 字段算，不再触碰 test_r4.jsonl。
- **`r4/figures/p4_latency.png`**：k5/k10 × partial/critpath × 深度 5/30/80/130/199 + C0-cache 参照 + 78ms 判据线（Okabe-Ito CVD 安全色，marker+直接标注双编码），渲染后目检数据一致无遮挡。
- 纪律自查：本轮 test_r4 仅 H4 三臂 + （待发）drift 一次读取，无其他接触；GPU1-4 为本任务占用，GPU0/5 空闲，磁盘 580G 剩余合规。

### 2026-12-07 16:31 · 巡检 3（续四）：A3-PRF 负结果收官 V2；P4 OOM 根因定位修复并出数，k 定 5；R-mm 护栏起跑
- **A3 REJECTED**（`r4/results/r_v1_Rtxt_vr4_k10K50prf.json`）：PRF mid −C0 仅 +0.34pp CI[+0.00,+1.14]、recall 与基线完全相同（0.810）、profile/update 零变化——可忽略。A2/A3 双负 → A4 不再做，最佳条件从 A1 的 k5/k10 二选一交给 P4 时延。
- **P4 OOM 根因（两次冒烟插桩定位）**：c0_cache 的 prefill 在无 `no_grad` 下跑，autograd 计算图随 `past` 的 cat 结果跨调用累积——539 token 的 prefill 实测多占 **+3.91 GiB**，后续 fq 继续在图上叠加直至爆卡（两臂同点同额 22.73 GiB）。full_row「看似干净」只是其中间对象按调用即焚、图随引用计数回收，属假象。修复：深度扫档整段 `with torch.no_grad()`（对齐 R2 p3_latency 的 78ms 参照口径——78ms 出处核实：R2 c0_cache N=200 实测 61–72ms）+ 分块 prefill（4096/块）+ 单档 OOM 防护（R2 同款 `oom=True` 记录后继续）+ past 置 None（R21-3 教训）+ 逐行内存打印。修复后账目对上：prefill 17.46→17.54 GiB（539 tok ≈ +0.08 GiB 理论值一致），每行回落基线。
- **P4 读数**（`r4/results/r_p4_r4_{k5,k10}.json`，val_r4_long 拼接 220 轮对话，深度 5/30/80/130/199）：

  | 深度 | k10 critpath | k10 partial | k5 critpath | k5 partial | C0-cache 参照 |
  |---|---|---|---|---|---|
  | d5 | 107.7 | 62.0 | 111.6 | 63.2 | 45–48 |
  | d30 | 183.9 | 112.6 | 150.0 | 77.4 | 47–51 |
  | d80 | 225.8 | 100.5 | 182.6 | 62.2 | 46–49 |
  | d130 | 257.6 | 106.9 | 261.8 | 62.4 | 57 |
  | d199 | 311.1 | **115.8 ✗** | 269.1 | **75.6 ✓** | 75.6 / 77.1 |

  **判据 4 裁定 k=5**：k5 深度 200 partial 75.6ms ≤ 78ms 线且 ≤ 实测参照 77.1ms；k10 超线（插入 token 翻倍拖累尾部前向）。partial 随深度不增（k5：63→62，检索在说话期间完成、尾部前向大小由 k 决定与深度无关）；critpath 随深度线性涨（embed 池随轮数增长，d199 达 269–311ms）——正是 partial 协议要消的部分。
- **最佳条件冻结：Rtxt K=50 k=5 v2-m3**。val 读数：mid 0.476（−C0 +1.71pp CI[−2.93,+6.56]）、recall@5 0.625（判据 2 ✓）、profile 0.703（−0.65pp）、update 0.400（+1.5pp，四臂最优）。
- **R-mm 护栏**（判据 6）：先冒烟（`r_v1_Rmm_smoke_mm.json`，4 探针链路通，acc 如期跌至 0.5）后放全量 val 臂：GPU1 `Rmm K50 k5 _vr4_k5K50mm`（16:31 起，监听 bgb8zlctp）。
- 纪律自查：本轮全部读数仅 val_r4；P4 两次冒烟（`--depths 5,30` 覆盖原崩溃点）先行，硬规则执行无违反；GPU1/2 为 P4 双臂、后 GPU1 转 R-mm，GPU0/3-5 空闲未占，磁盘合规。

### 2026-12-07 15:53 · 巡检 3（续三）：A2 负结果（gemma 全面劣于 v2-m3），A3-PRF 起跑
- **A2 REJECTED**（`r4/results/r_v1_Rtxt_vr4_k{5,10}K50gemma.json`，val 512 探针配对）：

  | 臂 | recall@k | mid | profile | update |
  |---|---|---|---|---|
  | k10 v2-m3 | 0.810 | 0.479 | 0.703 | 0.369 |
  | k10 gemma | 0.770 | 0.435 | 0.697 | 0.292 |
  | k5 v2-m3 | 0.625 | 0.476 | 0.703 | 0.400 |
  | k5 gemma | 0.580 | 0.459 | 0.735 | 0.385 |

  唯一亮点 k5+gemma profile 0.735（+3.2pp），但 mid/update 全面更差。归因（四选一框架）：**检索覆盖——rerank 质量不足**，且冒烟的实证 prompt 口径可能非官方最优；附时延劣势（34 vs 16ms/query）。两次冒烟（短对话 +3.3pp、4 长对话 0.675 vs gemma）误导性均强——短对话候选池≈全库、4 对话 n 太小，全量长对话才是真考题。
- **A3 起跑**：GOAL 的 HyDE 因每 query 1–2s LLM 生成（时延不可行）弃用；「关键词扩展」实现为 **PRF**（`retrieve_prf`：首轮 top-1 轮文本拼入 query 重召回、rerank 仍用原 query，确定性零 LLM）。冒烟通过（`r_v1_Rtxt_smoke_prf.json`，52 探针 recall 0.725）后放全量：GPU1 `K50 k10 +PRF _vr4_k10K50prf`（15:52 起，监听 b3diy1cbj）。
- A2 负结果的路线图影响：A4（A2+A3 组合）仅剩 A3 一半，若 A3 也负则最佳条件 = **A1 k10（v2-m3）**，直接进 P4 时延实测（k5 vs k10）定 k → R-mm → H4。

### 2026-12-07 15:26 · 巡检 3（续二）：A1 全套读数 + 配对 CI，A2 双臂起跑
- **ref 臂出齐**（B0/C0/RgoldC，`r4/results/r_v1_{B0,C0,RgoldC}_vr4.json`）：mid **B0 0.267 / C0 0.459 / RgoldC 0.507**；profile B0 0.813 / C0 0.710 / RgoldC 0.813；update B0 0.046 / C0 0.385 / RgoldC 0.354。
- **配对 bootstrap CI**（`r4/code/paired_ci.py` → `r4/results/paired_ci_v2.txt`，按对话重采样 1 万次 seed 0）：
  - mid−C0：k2 −1.37pp CI[−6.5,+4.3]；**k5 +1.71pp CI[−2.93,+6.56]；k10 +2.05pp CI[−2.40,+6.58]**——点估计过 C0，CI 下界距 >−2pp 差 0.4–0.9pp（val n_mid=292）；
  - profile−C0：k5/k10 −0.65pp CI[−6.3,+4.7]（判据 3 边缘）；vs B0 −11pp（双基准）；
  - mid−B0：+21pp 量级 CI 全正；update−C0：k5 +1.5pp / k10 −1.5pp（无判据）。
- **recall 拆解（指导后续）**：k10 下 mid/implicit 0.789 ≈ mid/direct 0.792——**A3 的前提（隐式问召回差）已被 k10 消解**；丢分集中在深度：d20 1.000 / d50 0.762 / d50+ 0.483，且 recall@50=1.0 → **丢分全是 rerank 截断**。A2 是主杠杆。
- **A2 起跑**：v1_eval.py 加 `--rrk/--rrk_type gemma`（gemma 口径：单串 Query/Document + 末位 yes−no，`logits_to_keep=1` 修同卡 OOM——CausalLM 全序列 logits [B,L,256k] 爆显存；bs 压 16；rrk 路径入 json 可追溯）。冒烟通过（`r_v1_Rtxt_smoke_gemma2.json`，4 长对话 52 探针 recall@10 0.675 无 OOM）后放全量：GPU1 k10+gemma、GPU2 k5+gemma（k5 臂首次因我 `&` 串联 cwd 陷阱未起，15:26 补挂——同 cwd 错误第二次，已记）。
- 纪律自查：gemma 冒烟数字 0.675 仅 4 对话非读数；A1/A2 全部只用 val_r4；test_r4 零读数。

### 2026-12-07 14:45 · 巡检 3（续）：A1 四臂出数，ceil 先决读数过关
- **R44 先决读数：ceil 臂 recall@50 = 1.000 ≥ 0.45**——gold 全部在 top-50 embedding 召回池内，**召回链无结构问题，缺口在 rerank 截断/读出**。按 R44 规则继续 A1→A2→A3 原路，不写 ASK。
- A1 四臂读数（val_r4 512 探针，`r4/results/r_v1_Rtxt_vr4_*.json`）：

  | 臂 | K/k | recall@k | mid | profile | update | mid/direct | mid/implicit |
  |---|---|---|---|---|---|---|---|
  | k2 | 10/2 | 0.275 | 0.445 | 0.710 | 0.369 | 0.355 | 0.596 |
  | k5K50 | 50/5 | 0.625 | 0.476 | 0.703 | 0.400 | 0.372 | 0.651 |
  | k10K50 | 50/10 | 0.810 | 0.479 | 0.703 | 0.369 | 0.372 | 0.661 |
  | ceilK50 | 50/50 | **1.000** | 0.476 | 0.690 | 0.400 | 0.366 | 0.661 |

- **解读（推测，待 ref 臂配对验证）**：① k2 的 0.275 与 R3 test 的 0.258 一致（复现成立）；② 判据 2（recall@k ≥ 0.45）k5 即过（0.625），k10 达 0.810；③ mid 增益 k2→k5 +3.1pp 后**饱和**（k5→k10 +0.3pp）——瓶颈移到读出侧，k 定 5 还是 10 待 C0 配对差与 P4 时延（k=10 插入 token 翻倍）定；④ profile 随 k 微降（0.710→0.690），检索插入对常数槽的干扰仍温和；⑤ mid/implicit 增益大于 mid/direct（0.596→0.661 vs 0.355→0.372）。
- ref 臂（B0/C0/RgoldC）B0 已出、C0 在跑，监听挂后台（bscmieefp）。

### 2026-12-07 14:30 · 巡检 3：S0 闭环（test_r4 冻结），A1 五臂在跑
- 读 HENRY.md（无新指令）、REPLY.md（R44，上轮已执行完毕，无新增）、ASK.md（无未答）。
- **chain_v2_1 全链触发（14:21:02）**：生成全部完成（test 243 + val 96）→ QC **零剔除**（243/243 保留；探针 1290 = profile 382/mid 736/update 172；隐式 32.25% ✓；mid+update 70.4% ✓）→ test_r4.jsonl 合并 → **val_r4_all.jsonl 合并（96 对话，v1_eval 实测 512 探针，与 plan 一致）** → A1 五臂起跑。
- **test_r4 正式冻结**：md5 `eec4c1c31cea57d505525828938fbd59`（14:29 独立复算一致），PREREG 修订 1 落盘（含规格复核与「此前零模型读数」声明）；R44 臂表变更落 PREREG 修订 2（记录了落笔时已看过的全部数字——均为冒烟/预研，非 A1 正式读数）。
- A1 进度（14:28 实测）：ref 臂 B0 200/512（7.1min）；k2/k5/k10/ceil 各 100/512（约 4min/百），无异常。GPU0 空闲（voiceagent 已走）、GPU1-5 五臂、磁盘 580G 剩，合规。
- 后台监听挂上（五臂齐或崩溃即唤醒，任务 bcwh2dnwx）。

### 2026-12-07 13:58 · 巡检 2：执行 R44（K/k 解耦 + ceil 先决臂），A1 重排队
- 读 REPLY.md 得 **R44 主动纠偏**（无未答 Q，无需在 ASK 标记）：
  - **问题**：chain_v2.sh 三臂写死 `--K 10`，k=10 臂的 recall@k 恒等于 embedding recall@10（排 10 取 10，rerank 失效），判据 §4.2 的 0.45 被 K=10 封顶；R3 的「K 不是旋钮」结论是 k=2 下取的，不能外推到 k=10。
  - **裁定执行**：① 杀原 chain（3478329，A1 未触发零浪费）；② k2 臂保持 K=10（R3 复现口径不动）；③ k5/k10 臂改 **K=50**；④ 新增 **ceil 臂 K=50 k=50**（召回天花板先决读数，`_vr4_ceilK50`）；⑤ 判定口径仍用「读进去的 k 条」，K 口径仅并排报告，判据 0.45 不动。
  - **冒烟（硬规则第一次执行）**：新臂配置先在 val_r4_long 已生成的 4 条长对话上冒烟（GPU4，`r_v1_Rtxt_smoke_ceil.json` 13:53）：52 探针、**recall@50 = 1.0**（初步信号：长对话的 embedding 召回上界不是 0，至少这 4 条 gold 全在 top-50 池内）、无上下文长度崩溃（50 轮插入 ~最长 prompt 正常出数）。注意仅 4 条对话，非正式读数。
  - GPU0 被 voiceagent（3792812）占用，按规则让出，A1 五臂改排 GPU1-5。
  - R44 确认事项照办：13:08 数据事故处理被顾问复核认可（id 段已核，零污染成立）；「新脚本先冒烟」已升级为硬规则写入上方缺口段。
- 生成进度：test_r4 **243/243 全部完成**（12 段分片落盘）；val long 21/32。
- A2 预研结论补充视角（R44 一致）：若 ceil 显示池子够，gemma 才有用武之地（50 条里把 gold 顶上来）；若池子不够，reranker 全部无效，只能走 A3。

### 2026-12-07 13:19 · 巡检 1（续）：A2 gemma reranker 预研（冒烟，不进判据）
- **打分口径实测**（`r4/runs/a2_smoke/smoke_gemma.py`，GPU0）：bge-reranker-v2-gemma 是 Gemma-2b **CausalLM**（config 已核），不能照搬 v2-m3 的 SequenceClassification 取分。三种候选口径中，**单串 `Query: {q} Document: {d} Relevant:` + 末位 yes−no logit（左 padding 批处理）** 区分度 AUC 1.0（3 组相关/无关对）；pair 编码 + 末位 yes−no 仅 0.667；`logits[:,0]` 原始分布无意义。
- **真实场景重排对比**（`r4/runs/a2_smoke/rerank_cmp.py`，val_r4_short 64 对话中 gold≥0 的 60 探针，同一 bge-m3 top-10 候选池，配对；两次运行读数一致）：

  | 重排器 | recall@2 | recall@5 | gold 平均秩 | 重排耗时/query |
  |---|---|---|---|---|
  | 纯 embedding 序 | 0.483 | 0.967 | 2.77 | 0ms |
  | v2-m3（现行） | 0.600 | **0.983** | 2.48 | 16ms |
  | gemma（m3 口径） | **0.633** | 0.950 | **2.38** | 34ms |

- **初步解读（推测，待 A1 全量 val 验证）**：gemma 在 k=2 档略优（+3.3pp）、k=5 档略差，时延 ×2（2.6B CausalLM vs 568M 交叉编码器）。**局限**：仅短对话（≤11 个候选轮，top-10≈全库）、n=60、prompt 为实证自选非官方格式。A1 全量（含长对话、候选池大）后才能定 A2 取舍；若瓶颈是 gold 不进 top-10 召回池，换重排器无用，届时优先考虑扩 K。
- 生成进度（13:19）：test 长 60/81，val 长 3/32（约 14:30 前后齐），chain_v2 待命，A1 预计 ~16:00 出读数。

### 2026-12-07 13:08 · 巡检 1：抓到 val 生成漏 --val 的数据事故，已止血重跑
- 读 HENRY.md（无新指令）、REPLY.md（无回复）、ASK.md（无未答）。
- **事故**：13:05 巡检发现 `r4/runs/gen_r4.sh` 12:33 版的两个 val 调用**漏传 `--val`**——val_r4_short 162 条（应为 64）、val_r4_long 落的全是 **test 的 id 段**（560000+/660000+，head 已核）。若不处理，chain_v2 会在生成结束后用这份「test 复刻」当 val 启动 A1（选型泄漏 + 白烧 4 卡约 1.5h）。
- **止血（13:06，全部按 pid）**：杀 chain_v2（3305538，log 为空未执行任何步骤）+ 错误 val-long（3293466）；删两份错误 val 文件——未进任何模型读数、未合并、未冻结，**零污染**。3 个 test-long 分片（3293462/63/65）不受影响继续跑。
- **修复重跑（13:07）**：gen_r4.sh val 两行改为显式带 `--val`；val 短/长重跑（pid 3466983/3466984，GPU4/5），**首条 id 570000 已核**（正确 id 段 570000+/670000+，与 split_r4.json plan 一致）。chain_v2 13:08:20 重挂（pid 3478326）。
- gemma reranker 下载完成（9.4G，文件齐全）；GPU/磁盘合规（584G 剩）。
- 自省：gen_r4.sh 是我 12:33 手写的新脚本、未冒烟就全量放行，且 chain 会放大错误——教训记入本轮日志：**新 shell 脚本先 --limit 2 冒烟再放全量**。

### 2026-12-07 12:35 · R4 立项轮（S0）
- 读 HENRY.md（12:25:09 R4 立项）、GOAL_R4.md；资源核查：GPU0-5 空、/cache 剩 584G、Samantha 占 317G（≤450G ✓）。
- **PREREG_R4.md 落盘（12:31）**：条件表（B0/C0/RgoldC/A1 k 扫/A2 gemma/A3 改写/A4/R-mm）、判据七条（mid 主判据配对差 95% CI 下界 > −2pp；recall@k ≥ 0.45；profile 双基准 C0/B0；不卡 ≤78ms；不漂；拆解；update 如实报）、id/seed 空间、纪律。plan md5 已记（split 1b87f1c3… / bank 69daf320…）。
- **数据规格两处偏离 R3（均先于任何模型读数，已写进 PREREG §1）**：① P_IMPL 0.8→0.9 + rng base 重抽（920000/930000）：0.8 时 6 个候选 seed 段隐式 26.1–29.4% 均不达 GOAL §5 的 ≥30% 硬规格，重抽后 test 32.2% / val 32.6%；② 162+81 对话（R3 为 160+80）：160+80 探针 1274 < 1280，微调后 1290。最终 plan：test_r4 243 对话 / 1290 探针 / 隐式 32.2% / mid+update 70.4%；val_r4 96 / 512 / 32.6% / 69.7%（同分布独立样本，无 boost）。
- **代码就绪（`r4/code/`，compile OK）**：gen_dialogs_r4.py（换 id/seed 段；修了 N_SHORT 局部化的 UnboundLocalError——原 r3 文件潜在同 bug，test 先跑才未暴露）、qc_r4.py、v1_eval.py（bank/输出路径改 r4，import 仍共享只读 r2/code）、rescore.py（路径改 r4）。
- **启动**：6 卡生成（12:33）+ gemma reranker 下载 + chain_v2.sh（12:34:45，生成后自动 QC→合并→md5→A1 扫档 4 卡）。
- 注意：chain 的 pgrep 模式 `gen_dialogs_r4.py` 会被我自己的巡检 grep 瞬时匹配，最多多等 60s，无正确性影响。
