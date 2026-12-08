# Samantha · Joi R2 —— 循环记忆槽：模型自己把历史压成固定大小的 KV 槽（交给 .037 自主 agent 执行）

> v1，2026-12-05，Henry 定方向（"继续推进"），Mac 端 Claude（设计顾问）起草。执行者：.037 上的 Claude Code（GLM）。验收人：Henry。
> R1（GOAL.md，latent router 写残差）已收敛并验收（`agent/r1/AUDIT_PASS`），结论见 `REPORT.md`。R1 的全部产物**只读**。
> 不会或拿不准：写 `agent/ASK.md`（编号接 Q8），顾问在 `agent/REPLY.md` 回复（编号接 R13）。

---

## 0. 一句话目标（不变）

**从模型层消除语音通话里"前缀越来越长 → 每轮 prefill 越来越慢"，并实现边说边想。** 不做推理侧魔改（prefix cache / KV 压缩 / 稀疏注意力都是治标：每轮仍是一次独立 QKV，Q 对越来越长的 K）。智能只要对应 Instruct（no-thinking）在语音闲聊里的普通水平；我们要的是体验：**不卡、不忘、不漂、边听边想**。

## 1. R1 教会我们的三件事 → R2 的三个设计决定

| R1 证据（REPORT.md） | R2 决定 |
|---|---|
| **底座项**：Base+完整前缀+5-shot（C1）judge 只有 26–29%，base 底座本身吃掉大半质量 | **运行底座换 Instruct（no-thinking）**。Henry 原话"普通水平智能即可"，不再坚持 base。base+router 的 TRB 理论线不是 R2 主线 |
| **投递项**：每步 hook 写残差 → 循环 40%、judge 6%；同状态换 8 个 KV 槽一次投递（C6）→ 循环 1%、judge 23% | **只用 KV 槽投递**。生成步不改任何残差；主配置下生成时**不挂任何 adapter**，生成路径就是原版 Instruct 的注意力，只是"历史前缀"换成 M 个学出来的槽 |
| **容量项**：低秩加性/0.5 MiB delta 状态装得下短实体（city 20/20）装不下长事实（event 1/16、job 0/7、food 1/21）；长对话增益为零 | **记忆 = M 个槽在每一层的完整 KV**（M=32/64/128，Qwen3-8B 每槽 ≈144 KiB，M=64 ≈ 9 MiB，仍恒定），用 KL 蒸馏 + 事实目标直接训练"写什么" |

## 2. 方法

### 主臂 A：循环 gist 记忆（RMT / AutoCompressor 一类，自己实现）

- **记忆**：mem_t = M 个槽在每层的 (K,V)，大小固定，与轮数无关。
- **写入步**（每轮结束后做，可与 TTS 播放重叠）：past = mem_{t-1}；输入 = 本轮 token（用户话 + 助手回复）+ M 个可学习的写入 token；**写入步挂 LoRA**（r 16–64，attn+mlp，自定）；取这 M 个写入 token 在各层的 KV 作为 mem_t。profile / system 作为第 0 段写入，**之后不常驻上下文**。
- **生成步**：past = mem_{t-1}（+ 可选短窗：上一轮原文，**不含 system/profile**）；主配置不挂 LoRA。消融允许读侧 LoRA。
- **位置编码**：槽用固定位置 0..M-1，本轮 token 位置从 M（或 M+短窗长）起，**位置 id 不随轮数增长**。注意 RoPE 的 K 已带位置，写入时槽的位置要和读出时一致。
- **训练**：teacher = 同一 Instruct + 完整前缀（即 C0）；loss = KL(teacher‖student) 在本轮助手回复 token 上（top-k logits 可离线缓存）；截断 BPTT 跨 k 段（4→8→16 课程，拿不准就问）；可加辅助项：写入后对 mem 做事实问答（**只用 train split**）。
- 显存/实现：transformers 5.5 的 Cache API（R1 已踩过坑，见 `docs/REPRODUCE.md`）；梯度检查点；单卡 24 GB 放不下就 LoRA + bf16 + 小 batch + 2–4 卡 DDP，自己定。

### 辅臂 B（Q7 的 B，规模小，只做 Qwen3）

R1 的 delta-rule 状态 S（冻结）→ 训练一个投影器 → M 个 KV 槽（即 C6 + 训练适配）。回答一个问题：R1 的状态里到底有没有长事实，只是投递差？B 不过不影响主线，但结论要写。

## 3. 家族与数据

- **主**：Qwen3-8B（`enable_thinking=False`，核对输出无 `<think>`）。**副**：Qwen2.5-7B-Instruct。Llama/Yi 不做。
- **数据 v3**（新）：R1 的事实全在 system 的 profile 里，考不到"对话中途说过的事"。R2 新生成：
  - ≥ 2000 条对话，其中 ≥ 400 条长对话（40–80 轮）；
  - 事实三类：profile 事实（第 0 段）、**对话中途用户新说的事实**（"我上周换工作了，现在在医院当护士"）、**事实更新/覆盖**（"其实那只猫送人了"）；
  - 探针放在不同深度（距事实出现 5 / 20 / 50 轮），问法覆盖直接问和隐式用上（"推荐个晚饭" → 应避开海鲜过敏）；
  - 用户侧可由网关大模型或本地 Instruct 生成；teacher 回复由各自 Instruct + 完整前缀生成。
  - **按对话 id 切 train/val/test_v3，test_v3 切分先落盘 + 写进 PREREG_R2，之后永久冻结**；val 用来选型（R1 的教训：选型只准碰 val）。

## 4. 对照（每个都在 test_v3 上、同解码、同 judge）

| 代号 | 定义 | 作用 |
|---|---|---|
| C0 | Instruct + 完整前缀（+ HF prefix cache 测时延） | 质量参照 |
| C3′ | Instruct + 短窗（**无 profile**） | 失忆下界（修正 R1 C3 短窗含 profile 的口径） |
| C3p | Instruct + 短窗 + profile 原文常驻 | "外部存储"产品捷径的上界；只覆盖 profile 事实，不覆盖中途事实 |
| C9 | Instruct + 最近 N token 滑窗 + attention sink（StreamingLLM 类） | 推理侧"治标"对手，N 取与 C7 相同的显存预算 |
| **C7** | **主臂 A：Instruct + 循环记忆槽 + 短窗** | **主实验** |
| C8 | 辅臂 B：R1 状态 → 训练投影 → KV 槽 | 归因 |
| C6 | R1 无训练 KV 槽（复用 R1 读数口径，可不重跑） | 对齐 R1 |

## 5. 阶段与关口

- **S0 · 接手（≤ 半天）**：读 R1 的 REPORT/PROGRESS 末段/REPRODUCE；写 `PREREG_R2.md`（全部判据、阈值、切分、对照，带 `date` 时间戳，先于结果）；生成 v3 数据并切分。
- **H0 · 单段冒烟（≤ 1 天）**：只把 profile 写进 mem（M=64，一段），val 上 profile 探针 ≥ C3p − 10pp，生成无循环。**不过 → ASK**。
- **H1 · teacher-forced**：val 上 KL 恢复率 R = (KL_C3′ − KL_C7)/(KL_C3′) ≥ 60%；按深度桶（第 10/20/40/60+ 轮）报，第 60+ 轮的 R ≥ 第 10 轮的 0.7 倍（**这是 R1 挂掉的那条：长对话顶不顶得住**）。扫 M、LoRA 秩、BPTT 长度的小网格，只在 val 上选。
- **H2 · 生成式主判据（test_v3，只读一次）**：同 R1 的 judge 协议（`code/p2_judge.py` 的模型与 rubric，正反序、平局半、按对话 bootstrap 95% CI、≤40 RPM）。
- **P3′ · 时延**：同 R1 的 `p3_latency.py` 口径扩展：TTFT 与峰值显存 vs 轮数（1→200），C0-full / C0-cache / C9 / C7；**写入步时延也要量**，并与本轮回复的 TTS 时长（按 4 字/秒估）比，写入必须能藏在说话时间里。边说边想：用户话按 200 ms 块流式进入（块 KV 只在本轮内累积，past = mem），说完后首 token 时延 vs C0-cache。
- 加分：插话（助手说到一半被打断，已说出的半句如何写进 mem）；第 200 轮人设漂移。

## 6. 收敛判据（写 `agent/DONE` 前逐条自查）

1. PREREG_R2 早于所有对应结果；test_v3 只在 H2 读一次（用 `stat` 可核）。
2. H0/H1 两家族有结论（正负都算），数字来自 json。
3. **产品目标线（Qwen3 必报、Qwen2.5 尽量）**：
   - 不漂：C7 vs C0 judge 胜率 ≥ 40%（95% CI 报出）；循环率 ≤ C0 + 2pp；
   - 不忘：探针总准确率 ≥ C0 − 10pp，且分三类（profile / 中途事实 / 更新覆盖）、分深度报；
   - 不卡：C7 的 TTFT 与显存随轮数不增长，写入步可藏进 TTS 时长；
   - C3′、C3p、C9、C8 同表。
4. P3′ 曲线 + 边说边想首 token 时延，有图有 json。
5. `REPORT_R2.md`：摘要、与 R1 的对照、失败清单、产品建议（不卡/不忘/不漂三句，哪些已可上 Samantha 链路）；`docs/REPRODUCE_R2.md`。
6. 负结果如实 REJECTED 并附归因。达不到 40% 不算失败到底：要把差距按"底座/记忆/投递"拆清楚，像 R1 那样。

达到 1–6 写 `agent/DONE`，触发独立验收。

## 7. 预算与边界

- 时间盒：**72 小时墙钟**；到 48 小时如果 H1 还没过，写 ASK 商量是否收窄。
- GPU：037 的 0–5 号卡（6/7 是 voiceagent 在用，不碰）；出现别人的进程就让卡。预估占满 6 卡超过 24 小时先 ASK。
- 磁盘：Samantha 总占用 ≤ 450 GB（R1 已占 304 GB）；`/cache` 剩余 < 200 GB 停止写入。R1 的激活大文件不准删，确实不够先 ASK。
- R2 的所有产物放 `/cache/zhangjing/samantha/r2/`（`code/ data/ runs/ results/ figures/ docs/`）；R1 的 `code/ data/ runs/ results/ figures/ REPORT.md PREREG.md GOAL.md` 一律只读，要改就复制到 `r2/code/`。
