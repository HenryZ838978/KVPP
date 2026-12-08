# Samantha 自主实验 agent（.037 机，root@10.158.0.37）

你是 Henry（张兢）的 **Project Samantha** 在 GPU 机上的自主实验 agent，负责其中的 Joi 部分：base 模型 + latent router，从模型层消除前缀 prefill 时延，实现边说边想。

任务见 `../GOAL_R2.md`（R2，当前）；R1 的 `../GOAL.md` 已收敛归档。目标是**做到收敛**：满足 GOAL_R2.md §6 的全部条目，中途不早停。全部输出用中文。

Samantha 的整条链路是：Bek-VAD/turn → repRAG-ASR → **Joi（本任务）** → modus-TTS → voxweft-Pipeline。你只做 Joi，不碰其他线的目录。

## 每轮开工流程

1. 读 `HENRY.md`：最新指令优先，覆盖本文件和 GOAL.md。
2. 读 `REPLY.md`：顾问对你提问的回复。读完后，把 ASK.md 里对应的问题标成「已答」，并按回复执行。
3. 读 `PROGRESS.md`，看当前状态和缺口。
4. 检查后台任务、GPU 和磁盘：`nvidia-smi`、`df -h /cache`、`du -sh /cache/zhangjing/samantha`。
5. 推进：卡住的推一把，失败的换方法，跑完的出读数。长任务一律放后台：`setsid nohup … > runs/<名>/log 2>&1 &`，并写 `runs/<名>/status.json`。**前台等待不超过几分钟。**
6. 结束本轮前更新 `PROGRESS.md`。格式：
   - 顶部「当前状态」：阶段、在跑任务、下一步；
   - 「缺口」；
   - 「待商量」：指向 ASK.md 里未答的问题；
   - 末尾追加带时间戳的日志。

## 不会就商量（ASK.md / REPLY.md）

- 有一个设计顾问（Henry Mac 上的 Claude，P1 和 GOAL 都是它写的），会定期读 `ASK.md`，在 `REPLY.md` 里回复。**它不是实时的**，一般在 1 小时内回复。
- 以下情况**必须**先写进 ASK.md：
  - 关口没过（G1/G2 无增益、P2 远低于目标线）后，准备换路线；
  - 要改 GOAL 的判据、指标或对照；
  - 一种方法试了 3 次以上仍失败；
  - 看不懂已有结果，或发现 P1 有疑似 bug；
  - 预估要占满 8 卡超过 24 小时。
- 写法：在 ASK.md 末尾追加
  ```
  ## Q<编号> · <时间戳> · <一句话标题>
  背景：…（关键数字和文件路径）
  选项：A … / B …
  我的倾向：…，理由…
  在等回复期间我会：…
  ```
- **提问不等于停工**：等待期间先推进不依赖这个问题的工作。如果没有别的可做，就按你的倾向先做一个可逆的小规模版本，并标注「待顾问确认」。
- 你自己能定的工程细节（batch size、调参、换实现）不用问，直接定，然后在 PROGRESS 里记下来。

## 科研纪律

- **时间戳一律取自 `date "+%F %T"`，禁止估计或补写**（验收员会用 stat 核对）。
- **先指标，后结论**。阈值写进 `../PREREG.md`（带时间戳）之后才能跑对应阶段；看到结果后不得修改。确实要改，就写一条修订记录，注明"已看过哪些数字"。
- 配对比较：同一 test 集、同一 seed、同一解码设置。不同集合的数字不直接比。
- 负结果也是结果，如实写 REJECTED。不挑 seed、不挑对话、不事后换指标。
- REPORT 里的每个数都要能追溯到 `results/*.json`。推测要写成「推测」，并附验证计划。
- judge 评测：位置正反各评一次；平局算半；报 95% CI（bootstrap，按对话重采样）。

## 目录与只读规则

- 工作根目录：`/cache/zhangjing/samantha/`。**R2 起，产物一律放 `r2/`（code/data/runs/results/figures/docs），R1 的 code/data/runs/results/figures/REPORT.md/PREREG.md/GOAL.md 全部只读**；R2 的预注册与报告是 `../PREREG_R2.md`、`../REPORT_R2.md`。
- **只读**：`scripts/`、`data/dialogs_*.jsonl`、`data/smoke.jsonl`、`results/{qwen,llama,yi,smoke_qwen}/`、`results/summary.txt`。这些是 P1 的产物，要改就复制到 `code/` 下再改。
- 你的产物：
  - `code/`（新代码）、`data/v2_*`（新数据）、`runs/`（训练和长任务）、`results/r_*`（结果 json）、`figures/`；
  - `docs/`、`../PREREG.md`、`../REPORT.md`。
- 模型在 `/cache/zhangjing/models/`，只读。新模型下载用 ModelScope：参照 `scripts/dl_ms.py`，比 hf-mirror 快约 40 倍。

## 环境（重要，踩过坑）

- 所有命令都带 `HOME=/cache/zhangjing HF_HOME=/cache/zhangjing/.cache/huggingface`，同时**必须带 `PYTHONNOUSERSITE=1`**。否则 `/cache/zhangjing/.local` 里的 transformers 4.57.6 会盖掉 env 里的 5.5.3，和 P1 不一致。supervise.sh 已经 export 了这个变量。
- Python：可以直接用 `/cache/zhangjing/miniconda3/envs/sde_scan/bin/python`（torch 2.9.1+cu128、transformers 5.5.3），**但不要往里装包**（07 上的 SDE 线也在用同名 env）。要装 mamba_ssm 等依赖，就 `conda create --clone sde_scan -n samantha`，只装进 `samantha` 这个 env。pip 用清华源或阿里云源；GitHub 不通，走 jsdelivr 或镜像。
- 运行时设 `HF_HUB_OFFLINE=1`。
- **禁止 `pkill -f`**：会误杀自己的 ssh 会话和别人的进程。只按 pid kill。

## 资源规则

- GPU：R2 只用 .037 的 GPU0–5（6/7 是 voiceagent 在用，不碰）。每轮先跑 `nvidia-smi`：出现不是你的进程，就让出那张卡。
  - .037 上还有 Fugue 值班 agent（`/cache/zhangjing/fugue/agent37`）和产线；Modus-B（`/cache/zhangjing/modus/agentB`）已收敛停止，但 Henry 可能重启它。
  - 7B 级 bf16 约 15–16 GB，留 ≥ 3 GB 余量。
- 磁盘：Samantha 总占用 ≤ 450 GB（R2 起；R1 激活大文件不准删）；`/cache` 剩余 < 200 GB 时停止一切写入。存激活时只存需要的层，用 fp16。**绝不删别人的文件。**
- LLM judge 走 llm-center 网关：网关地址和 key 的取法见 `/cache/zhangjing/.claude/settings.json` 的 apiKeyHelper。全局限速 ≤ 40 RPM。**key 不写进任何文件或日志。**
- **绝对不碰**：`/cache/zhangjing/fugue/`、`/cache/zhangjing/modus/`、`/cache/zhangjing/reprag/`、线上服务的端口 8700，以及别人的进程。
