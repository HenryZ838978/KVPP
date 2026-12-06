# REPRODUCE_R2 — 循环记忆槽复现手册（骨架稿，2026-12-05 13:22 起草）

> 目标：从零复现 R2 全部数字。环境与命令为骨架，随各阶段完成回填；「已知坑」部分已可用的先写死。

## 0. 环境

- 机器 root@10.158.0.37（GPU0–5），`/cache/zhangjing/samantha/` 为根。
- Python：`/cache/zhangjing/miniconda3/envs/samantha/bin/python`（torch 2.9.1+cu128、transformers 5.5.3；由 sde_scan clone，R2 专用可装包）。**所有命令必须带**：
  ```
  HOME=/cache/zhangjing HF_HOME=/cache/zhangjing/.cache/huggingface \
  PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
  ```
  （PYTHONNOUSERSITE=1 防止 ~/.local 的 transformers 4.57.6 覆盖 env 的 5.5.3。）
- 模型：`/cache/zhangjing/models/Qwen3-8B`（主，只读）；R1 冻结件 `r1/runs/ft_q3/nets.pt`（DeltaWrite 16.9M，只读）。
- 运行脚本一律用 `$PY` 绝对路径——**机器上没有裸 `python`（只有 /usr/bin/python3），任何脚本里写 `python` 都会在无人值守阶段静默挂掉**。

## 1. 数据（v3）

```
# 短段（1600 条，六分片；样例见 runs/gen_v3/gpu*.sh）
$PY r2/code/gen_dialogs_v3.py --kind short --shard <s> --nshard 6 --gpu <g> --bs 3 --out r2/data/v3_short_s<s>.jsonl
# 长段（自愈 wrapper：OOM/崩溃自动重来，满 100 行停，resume 按 id 跳过——见 runs/gen_v3/relaunch_long_<s>.sh）
$PY r2/code/gen_dialogs_v3.py --kind long --shard <s> --nshard 6 --gpu <g> --bs 3 --out r2/data/v3_long_s<s>.jsonl
# qc + 切分校验（pipeline.sh 内）：短段严格 1600、长段 ≥420（s5 让卡停在 6 条，PREREG 修订 1 记录，不重切）
$PY -I r2/code/qc_v3.py        # → train 1684 / val 202（split 220，18 条被剔）/ test_v3 220
```
- test_v3 冻结纪律：只在 H2 生成时读一次（`r_h2_gen_*.json`），此前任何脚本不得指向该文件。

## 2. H0（单段写入）

```
# 全量管线（runs/h0/pipeline.sh：等数据 → qc → train → eval）
$PY -I r2/code/h0_write.py --mode train --data r2/data/v3_train.jsonl --gpu 0 --bs 2 --epochs 2 --ckpt r2/runs/h0/ckpt.pt
$PY -I r2/code/h0_write.py --mode eval  --data r2/data/v3_val.jsonl --ckpt r2/runs/h0/ckpt.pt --gpu 0 --out r2/results/r_h0.json
# 生成链路验证（R18-2：真 ckpt，teacher-forced vs 自由生成）
$PY -I r2/code/h2_eval.py --mode gen ... → r2/results/r_h0_gen_vs_tf.json
```

## 3. H1（循环记忆槽训练）

```
# teacher 预计算（4 卡分片后合并为 teacher_train.pt，见 runs/h1/teacher4.sh）
$PY -I r2/code/h1_train.py --mode teacher --data r2/data/v3_train.jsonl --gpu <g> --shard <s>
# A 波网格（runs/h1/grid2.sh run_cfg：train 2ep → eval val R）
$PY -I r2/code/h1_train.py --mode train --data r2/data/v3_train.jsonl --teacher r2/runs/h1/teacher_train.pt \
    --M <M> --lora_r 16 --k 8 --epochs 2 --ckpt r2/runs/h1/ckpt_M<M>_r16_k8.pt --gpu <g>
$PY -I r2/code/h1_train.py --mode eval  --data r2/data/v3_val.jsonl --ckpt r2/runs/h1/ckpt_M<M>_r16_k8.pt \
    --gpu <g> --M <M> --out r2/results/r_h1_M<M>_r16_k8.json
# B 波 = 消融（R19-2，替代 r32；k4 波按 R23-5 砍）
$PY -I r2/code/h1_ablate.py --ckpt r2/runs/h1/ckpt_M64_r16_k8.pt --gpu 4 --out r2/results/r_h1_ablate.json
# B 变体（mp32，R20 批准）与 B0 R 侧护栏（R24-2）
$PY -I r2/code/h1_train.py  --mode train --mp 32 --ckpt r2/runs/h1/ckpt_M64_r16_k8_mp32.pt ...
$PY -I r2/code/h1_ablate.py --frozen --ckpt r2/runs/h0/ckpt.pt --out r2/results/r_h1_ablate_b0.json
```

## 4. H2 / judge / C8 / P3′

```
# H2 test_v3 生成（每条件只读一次；计划先落盘 r2/runs/h2/h2_plan.json，20:01）
$PY -I r2/code/h2_eval.py --mode gen --gpu <g> --data r2/data/v3_test_v3.jsonl --conds C0,C3f,C3p
$PY -I r2/code/h2_eval.py --mode gen --gpu <g> --data r2/data/v3_test_v3.jsonl --conds C9,C7 --ckpt r2/runs/h1/ckpt_M64_r16_k8.pt
$PY -I r2/code/h2_eval.py --mode gen --gpu <g> --data r2/data/v3_test_v3.jsonl --conds H0 --ckpt r2/runs/h0/ckpt.pt
$PY -I r2/code/h2_eval.py --mode gen --gpu <g> --data r2/data/v3_test_v3.jsonl --conds H0mm --ckpt r2/runs/h0/ckpt.pt --limit 60 --tag _b0mm   # B0 生成侧护栏（val）
# C8：states 预计算（test 用 state_S_test.pt）→ 生成
$PY -I r2/code/c8_precompute.py --gpu <g> --data r2/data/v3_test_v3.jsonl --out r2/runs/c8/state_S_test.pt
$PY -I r2/code/h2_eval.py --mode gen --gpu <g> --data r2/data/v3_test_v3.jsonl --conds C8 --c8_states r2/runs/c8/state_S_test.pt
# C8 辅臂训练/评测（runs/c8/run.sh：precompute → train 2ep → eval → r_c8_val.json）
$PY -I r2/code/c8_train.py --mode train --gpu 3 --epochs 2 ; $PY -I r2/code/c8_train.py --mode eval --gpu 3
# judge v2（R29 口径：读数用途=证明无区分力，判据记 INCONCLUSIVE）
# 首版 prompt 把 profile 原文喂给评委 → rubric 失效（五对 partial 全挤 47.5–53.5% 平局带，作废留档
# r_h2_judge_{C7,C3p,C9,C8,C3f}.json，void 标记）；v2 删评审参考、只见最近 2–3 轮 + 当前消息 + 两候选，
# rubric 只评生成质量。冒烟 20 点×2 对验证后六对并行（runs/h2/judge_v2_all.sh，JUDGE_SLEEP=9 → 最坏全局恰 40 RPM）：
$PY -I r2/code/h2_eval.py --mode judge --gpu 0 --data r2/data/v3_test_v3.jsonl --pairs <COND>:C0 --out r2/results/r_h2_judge_v2_<COND>.json   # <COND> ∈ {H0,C7,C3p,C9,C8,C3f}
$PY -I r2/code/judge_v2_collect.py   # 六对收数：n/win_rate/CI/双向平局占比/正反翻转（读最终版 detail.raw）
# P3′（C7 结构与 B0 主条件各一版；--b0 = 零逐轮写入）
$PY -I r2/code/p3_latency.py --ckpt r2/runs/h1/ckpt_M64_r16_k8.pt --gpu <g> --out r2/results/r_p3_ep0_v2.json
$PY -I r2/code/p3_latency.py --ckpt r2/runs/h0/ckpt.pt --gpu <g> --b0 --out r2/results/r_p3_b0.json
# P3′ 曲线图（§6.4：有图有 json）
$PY -I r2/code/p3_fig.py        # → r2/figures/p3_r2.png/.pdf（数据 r_p3_ep0_v2.json）
# 边说边想（§6.4 后半：流式块 KV，验收退回后补做；train/val 长对话、test_v3 id 排除）
$PY -I r2/code/p3_stream.py --ckpt r2/runs/h0/ckpt.pt --gpu <g> --out r2/results/r_p3_stream_b0.json
$PY -I r2/code/p3_stream_fig.py # → r2/figures/p3_stream_r2.png/.pdf
```

- **B 变体（profile 槽保护，R20 批准）**：`h1_train.py --mp 32`（前 32 槽第 0 段写入后冻结，循环写 token 位置 id 32..63 与旧循环槽同位；mp=0 与原 H1 逐位等价）。ckpt 存 `mp`，eval/generation 自动读。验证点：`write_seg` 冻结槽逐位 identical、循环槽更新、梯度经 cat。
- **B0 对照（全槽冻结）**：`h2_eval.py --mode gen --conds H0 --ckpt r2/runs/h0/ckpt.pt`（= H0 条件多轮生成，mem≡mem_0）。
- **消融（R19-2，B 波替代 r32）**：`h1_ablate.py --ckpt <best>` → `r_h1_ablate.json`：nowin（读出去短窗只剩问句）/ mismatch（用上一条对话的 mem 最近轮快照）。

## 5. 已知坑（R2 踩过，复现前必读）

1. **DynamicCache 5.5.3 直接赋值**：`cache.layers[l].keys/values` 赋值后必须手动置 `is_initialized=True`，否则下一次 `update()` 的 lazy initialization 会把赋好的 KV **静默清空**（见 `h1_train.make_cache`）。
2. **截断 BPTT 段边界**：backward+step 边界必须放「本轮读之后、本轮写之前」。放错到「本轮写之后」会让下一 chunk 首个读出挂在刚 detach 的 mem 上 → `element 0 does not require grad`（R16 复盘，`repro_h1_grad.py`）。
3. **打印缺失 ≠ 训练停滞**：c8_train.py 曾把 `step` 初始化成 `time.time()`（float），`step % 50 == 0` 永不触发 → 日志无 step 打印 → 误判卡死、**误杀健康进程**（实际 0.44s/pt 正常）。结论：先看 GPU 利用率 / 日志 mtime / 行数增量再下结论；计时打印的计数器要在打印处重置，否则打出的是累计均值不是瞬时速率（52s/pt 的假象实际是 0.44s/pt）。
4. **expandable_segments**：长前缀 bs>4 易 OOM 时有用，但与实际性能问题无因果关联（R1/R2 均无证据），不要当性能问题的第一嫌疑。
5. **读出步批量右 padding**：reply 会接在 PAD 之后（位置/logit 切片全错）→ 改逐条无 padding 编码前向（R2 sanity 抓到）。
6. **LoRA 开关与梯度检查点**：`torch.utils.checkpoint(use_reentrant=False)` 重算时全局开关已复位 → fn 入口自设 `LoRALinear.enabled`（write_seg/read_kl 均如此）。
7. **ckpt 里 wtok 形状约定是 [M, hidden]**（不是 [1,M,hidden]），加载时 unsqueeze(0)。
8. **教师 KL 与评测 KL 口径差**：训练用 top-64 重归一近似（省显存，PREREG 允许），评测 R 用全词表精确——REPORT 已注明，不要把两者直接比绝对值。
9. **judge 网关**：≤40 RPM（脚本内 sleep 1.7s），key 只从 `~/.config/fugue/claude_gw_key` 读进内存，不写进任何文件/日志。
10. **时延脚本的多条件顺序测量污染（R21-3）**：`max_memory_allocated` 会把**仍被 Python 变量引用的前一条件残留**算进去（p3_latency.py 的 c0_cache 段末 `past` 持有 N 轮 KV，O(N) 大小，污染后续 c9/c7 段的峰值读数，假象是「C7 显存线性涨」）。两个修法都已入代码：段末 `past = None`；判定用 **kv_tokens 斜率**（mem_gib 含 15.4G 权重基数，log-log 斜率对线性 KV 增长不敏感）。独立验证：`p3_mem_probe.py` 单独跑 C7 循环 200 轮，alloc/peak 恒 15.27/15.33G。另：计时单位 bug（`write_ms` 把已是 ms 的值又乘 1000）——累计值/均值写 json 前先核对量纲。
11. **在跑的 bash 脚本不能靠 sed -i 改逻辑（12-05 实际踩中）**：`sed -i`/重定向会替换 inode，运行中的 bash 仍持有旧 fd——grid2.sh 在 12:11 启动后，15:55 用 sed 改成「消融版」，但运行中的进程继续执行**旧逻辑**，17:56 起了已被 R19 取消的 r32 训练（白占 GPU0 24 分钟后被发现）。改在跑脚本的逻辑必须：kill 掉进程 → 改文件 → 重启，并核对日志里出现新逻辑的打印。另：后台启动命令里的相对路径分号/换行分隔的第二条 `setsid` 不继承前面的 `cd`（本轮 k4_run.sh 因此第一次没起来）——后台任务一律绝对路径。

## 6. 结果文件对照表

| 判据 / 读数 | 结果文件 | 判读 |
|---|---|---|
| 数据分布（探针分类×深度） | `r_stats_v3.json` | test 836 探针：profile 328/mid 414/update 94 |
| H0 两判据 | `r_h0.json` | H0 0.7112 ≥ C3p−10pp 过；循环 0 过 |
| H0 生成链路验证 | `r_h0_gen_vs_tf.json` | 60 点 0.7833 ≈ tf 0.7112（未复现 R1 崩塌） |
| H1 官方 R（A 波三 config） | `r_h1_M{32,64,128}_r16_k8.json` | M64 60.30% 数值过线，护栏否决 |
| H1 消融（nowin/mismatch） | `r_h1_ablate.json` | mismatch 比值 0.9886 > 0.97 → H1 NOT SUPPORTED |
| B（mp32）ep0 四读数 | `r_h2_gen_C7_mp32smoke.json` / `r_h1_M64_r16_k8_mp32_ep0.json` / `r_h1_ablate_mp32ep0.json` | 修订 2 三条过 1/3 |
| B0 生成侧护栏 | `r_h2_gen_H0mm_b0mm.json` | profile 0.783→0.067 崩塌 = 通过 |
| B0 R 侧护栏 | `r_h1_ablate_b0.json`（v2 补 normal） | 比值 0.808 ≤ 0.97 通过 |
| H2 test_v3 七条件生成 | `r_h2_gen_{C0,C3f,C3p,C9,C7,H0,C8}.json` | 主条件 B0：0.3732（profile 0.741 反超 C0） |
| judge v2 六对（主对比 H0:C0） | `r_h2_judge_v2_{H0,C7,C3p,C9,C8,C3f}.json` | INCONCLUSIVE（n + 双向平局占比 + CI；首版作废 json 带 void 标记留档） |
| C8 辅臂 val R8 | `r_c8_val.json` | R8 0.5483（归因：R1 状态装着大部分长事实） |
| P3′ 干净测量（C7 结构） | `r_p3_ep0_v2.json` | 三判据 True（TTFT 46ms/显存 15.42G 恒定） |
| P3′ B0 版 | `r_p3_b0.json` | 三判据 True、write_ms_per_turn=0 |
| 边说边想（流式块 KV） | `r_p3_stream_b0.json` | B0 每块 46ms ≤ 200ms 预算；说完后首 token 45–57ms 恒定（d200 47.6 vs C0c 78.1 / C0f 2511） |
| P3 显存独立探针 | `r2/runs/h1/p3_mem_probe/` | 200 轮 alloc/peak 恒 15.27/15.33G |
12. **kill 包装脚本 ≠ 停止工作进程（12-05 实际踩中）**：judge 主对比由 judge_watch.sh 包装启动，kill 掉 bash 包装后其 python 子进程成孤儿继续跑（这次无害——它写自己的 json；但若要真停任务必须按工作进程 pid kill，或先 kill 子进程）。与坑 11 同类教训：**对"在跑的东西"的操作要作用在真正在跑的那个对象上**（R27-3）。
