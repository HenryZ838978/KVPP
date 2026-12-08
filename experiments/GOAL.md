# Samantha · Joi latent router —— GOAL（交给 .037 自主 agent 执行）

> v1，2026-12-03，Henry 定方向，Mac 端 Claude（设计顾问）起草。执行者：.037 上的 Claude Code（GLM）。验收人：Henry。
> 遇到不会或拿不准的事：写进 `agent/ASK.md` 找顾问商量（规则见 `agent/CLAUDE.md`）。

---

## 0. 一句话目标

**从模型层（而不是从推理框架或注意力魔改）消除语音通话里"前缀越来越长 → 每轮 prefill 越来越慢"的问题，并实现"边说边想"。**

做法：base 模型冻结，外挂一个 latent router（Mamba 类固定状态控制器）。router 读 base 的残差流，在固定大小的状态里携带人设 profile 和对话历史，并逐 token 闭环写回 base 的中间层残差。每轮只处理当前这一轮的 token，**每轮计算量 O(本轮)，不是 O(累计历史)**。

智能水平只需达到对应 SFT/RL 模型（**no-thinking 模式**）在语音闲聊里的普通水平。我们要的是体验——Samantha 式交互的圣杯：不卡、不忘、不漂、能插话、边听边想。

### 为什么不是推理侧方案

Prefix cache、KV 压缩、稀疏或线性注意力魔改，都是治标：每轮仍是独立的一次 QKV，Q 要对越来越长的 K 做注意力，cache hit 也只是省掉重算，注意力本身的代价和显存仍随历史增长。另外，"想"只能在用户说完之后才开始。

本路线的立场：对齐（SFT/RL）在权重上近似一次等体积旋转（TRB v2：奇异谱不变、只有方向变），所以可以从权重搬到推理时，由一个带状态的小控制器来施加；历史则以 latent 状态的形式常驻，而不是以 token 的形式反复重读。

---

## 1. 已有结果（P1，Mac 端 Claude 已完成；只读，可复跑核对）

代码：`/cache/zhangjing/samantha/scripts/`（`gen_dialogs.py`、`p1_oracle.py`、`summarize.py`）；
数据：`data/dialogs_*.jsonl`（240 条合成中文语音通话，有 profile，30% 末句是考 profile 记忆的探针）；
结果：`results/{qwen,llama,yi}/`，汇总 `results/summary.txt`。

记号：
- IF = Instruct + 完整前缀，目标 C0
- IS = Instruct + 短窗口
- BF = Base + 完整前缀
- BS = Base + 短窗口（只留上一轮、无 profile）
- Δ = h_IF − h_BS，取每层 decoder 输出、回复 token 的对齐位置

结论（teacher-forced KL，测试集每家约 1.1–1.4k token）：
1. 闭环 oracle 校正 h ← h + U_r U_rᵀ(h_IF − h)，在每 4 层、秩 256 下，能恢复 BS→IF 的 KL 65–76%；全秩 87–92%。秩 ≤16 无效或更差。
2. **静态均值 steering 全部无效甚至变差**：必须逐 token 闭环。
3. Δ 沿 token 几乎不自相关（innovation≈1），但从**当前 token 的 base 残差**线性预测 Δ 的 top-64 系数，R² ≈ 0.75–0.9。所以主体是逐 token 的局部映射（≈推理时 LoRA），状态只需承载剩余的 10–25%（profile 和历史）。**这剩下的部分正是本项目的新东西，必须单独量出来。**
4. 不要注入最后 1–2 层：base 的 lm_head 不匹配，all/full 反而比 every4/full 差。
5. Yi 最难（中层 PR 13–34）。
6. 已知局限：只有 teacher-forced 指标、样本小、对话由 Qwen 生成（对 Llama/Yi 是 off-policy）、还没做生成式评测。

---

## 2. 模型（已在 `/cache/zhangjing/models/`）

| 家族 | base | 对照（SFT/RL） | 备注 |
|---|---|---|---|
| Qwen2.5 | Qwen2.5-7B | Qwen2.5-7B-Instruct | 主力 |
| Yi-1.5 | Yi-1.5-6B | Yi-1.5-6B-Chat | 最难 |
| Llama-3.1 | Llama-3.1-8B | Llama-3.1-8B-Instruct | 中文弱，只作跨家族泛化验证 |
| **Qwen3** | Qwen3-8B-Base | Qwen3-8B，**enable_thinking=False** | Henry 要求加入的"SFT/RL 后的 no-thinking 版本"对照；下载中，日志在 `logs/dl_q3*.log` |

no-thinking 这组同时回答：带 thinking 训练的模型，在关掉 thinking 后，它的对齐差是否同样可以外挂？Qwen3 的 chat template 一律传 `enable_thinking=False`，并核对输出里没有 `<think>` 内容。

---

## 3. 阶段

### R0 · 接手（半天）
- 复跑 `summarize.py`，核对 P1 数字；在 Qwen3 这对上补跑 P1（`p1_oracle.py`，复制成 `code/` 下的新文件再改，以支持 enable_thinking=False）。
- 搭环境：见 `agent/CLAUDE.md`「环境」。确定 Mamba2 的实现方式：优先 mamba_ssm 的 CUDA kernel；装不上就用纯 PyTorch 的 Mamba2/SSD 参考实现，或 transformers 自带的 Mamba2 torch 路径。**不要因为装不上 kernel 卡住**。
- 写 `PREREG.md`：P1.5–P3 的判据、阈值、对照、数据切分，带时间戳，先于结果落盘。

### P1.5 · 可学习 router 的两个关口（先做 Qwen2.5，再推广）
- **数据扩容**：≥ 2000 条对话；其中 ≥ 300 条长对话（30–60 轮），用于测状态。按对话 id 切分 train/val/test，test 固定不动。对 Llama/Yi/Qwen3，teacher 回复由各自的 Instruct 生成；用户侧与历史可以共用（注明 off-policy）。
- **关口 G1 · 局部映射**：逐 token 网络 f_l(h_BS) → 每 4 层、秩 256 的校正（不用 oracle 目标，真实注入），按 KL(IF‖·) 训练。看它能拿到 oracle 恢复率的几成。
- **关口 G2 · 状态增益**：在 G1 上加一个循环状态（先 GRU，再 Mamba2），读入被截掉的 profile + 历史的 base 残差流（**base 读历史，只读一次、流式**），状态作为 f_l 的条件输入。**主看 probe token 上的增益**，以及长对话第 20/40/60 轮的增益是否衰减。
- G2 无增益 → 不准跳到 P2；先在 ASK.md 里和顾问商量。

### P2 · 端到端 router 蒸馏 + 生成式评测
- 冻结 base，训练 router（读层 / 写层 / 秩 / 状态维度扫小网格，参数量 50–300M）。loss = KL(teacher‖student)，teacher = 对应 Instruct（no-thinking）+ 完整前缀；可加中间层 hidden 匹配作辅助项。teacher logits 可以离线存 top-k。
- 对照组（每家族都要齐全）：
  - C0 = Instruct + 完整前缀
  - C1 = Base + 完整前缀 + URIAL 式 few-shot（最强免训练对手）
  - **C2 = Base + router + 短窗口（主实验）**
  - C3 = Instruct + 同样的短窗口
  - C4 = Instruct + router（只测"状态替代历史"）
  - C5 = Base + 静态 steering
  - 加一个强对手 C6 = router 输出若干虚拟 KV 槽（latent prefix / gist 类），对比"写残差"
- 生成式评测：held-out 对话的第 10/20/50 轮自由生成，口语短回复。用 LLM judge 和 C0 做两两比较，有 rubric：自然度、连贯、记得 profile、人设一致、长度适合语音。正反顺序各评一次去位置偏差，平局算半。另设 profile 事实探针的准确率。judge 不能是被测模型本身。

### P3 · 时延与"边说边想"
- **prefill 曲线**：在同一张 4090 上测每轮首 token 时延（TTFT）、显存随轮数（1→200 轮）的变化。比较 C0（HF + prefix cache；条件允许再加 vLLM 的 prefix caching 作 infra 天花板）与 C2。C2 的历史不进 KV。
- **边说边想**：用户的话按 ASR 流式逐块（模拟 200 ms 一块）送进 router 状态（base 只对当前块做前向，不累积 KV）；用户说完的那一刻，测到第一个回复 token 的时延。对照：C0 在用户说完后才 prefill。
- 加分项：插话（用户中途打断）时状态如何续上；第 200 轮的人设漂移，用 SDE 包线衡量（工具在 07 的 `~/Joi/`，需要时 rsync 过来）。

---

## 4. 收敛判据（DONE 的条件；写 DONE 之前逐条自查）

1. P1 补齐 Qwen3 no-thinking 这对；四家 P1 汇总表齐全。
2. G1、G2 在至少 2 个家族上有结论（正负都算），数字来自 json。
3. P2：C2 对 C0 的 judge 胜率（平局算半），至少在 Qwen2.5 和 Qwen3 上报出 95% CI；**产品目标线 ≥ 40%**。profile 探针准确率 ≥ C0 − 10 个百分点。C1、C3、C5、C6 同表。
4. P3：TTFT 和显存随轮数的曲线（C0 vs C2）；"边说边想"在用户说完后的首 token 时延；全部有图有 json。
5. `REPORT.md`：摘要、各阶段结果、失败清单、对 Samantha 产品的建议（哪部分已可用、哪部分还要再研究），以及 `docs/REPRODUCE.md`。
6. 负结果如实写 REJECTED，并附原因分析。

达到 1–6 后写 `agent/DONE`，触发独立验收。
