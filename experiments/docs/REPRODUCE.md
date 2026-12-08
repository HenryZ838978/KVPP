# REPRODUCE — Joi 线复现手册

环境：RTX 4090 ×8，`/cache/zhangjing/miniconda3/envs/samantha/bin/python`（torch 2.9.1+cu128、transformers 5.5.3、fla；由 sde_scan 克隆，见 `runs/env_clone`）。所有命令带
`HOME=/cache/zhangjing HF_HOME=/cache/zhangjing/.cache/huggingface PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
模型目录 `/cache/zhangjing/models/`（Qwen2.5-7B{,-Instruct}、Llama-3.1-8B{,-Instruct}、Yi-1.5-6B{-Chat}、Qwen3-8B{,-Base}）。
工作目录 `/cache/zhangjing/samantha/`（下文相对路径都以此为根）。

## 0. 时间线与预注册

判据、阈值、切分全部在 `../PREREG.md`（各修订带真实时间戳）。结果 → `results/r_*.json`。
时间线与事故记录见 `agent/PROGRESS.md`。

## 1. 数据

- P1 阶段：`data/dialogs_*.jsonl`（240 条，P1 产物，只读）。
- v2 扩容：`code/gen_dialogs_v2.py` → `data/v2_*.jsonl`（3440 条；短对话 id<200000，长对话 id≥200000）。
  schema：`{id, kind, profile, system, turns, final_user, probe}`；profile 含 name/age/city/job/pet[类型,名字]/hobbies/event/food；probe=true 表示 final_user 是考 profile 的探针问句。
- final_test 切分：`code/cut_final_test.py`（train 2752 条中取 344 条，seed 20261204，切分先落盘 PREREG R9 再看任何读数）→ `results/r_qwen25_v2/final_test_ids.json`。
- 切分口径：v2 全量中 id%10==0 → test、==5 → val（选型用）；final_test 是最终判定集（跑过正式判定后永久冻结，R10）。

## 2. P1（机制可行性，沿用）

`scripts/`（只读）：every4/256 oracle 恢复率 62–74%、mean steering 无效、低秩无效、linpred R² 0.78–0.95。
Qwen3 no-thinking 补齐：`code/p1_oracle_q3.py`（chat template `enable_thinking=False`，与 scripts/p1_oracle.py 其余逐字节一致）→ `results/r_p1_q3*.json`。

## 3. G1（干净链）

```
# 特征+训练（qwen25；三家族同名脚本 runs/{fam}_*）
$PY code/g1_data.py --fam qwen25 ...          # runs/g1_data/
$PY code/train_g1.py --data runs/g1_data ...   # runs/g1_train/
# G1 泄漏修复后的干净重训（final_test 剔除，R10）：runs/g1_train_ft、g1_train_{llama31,yi15,q3}_ft
```
产物：`results/r_g1_{fam}_ft_clean.json`。f_l = Bottleneck(dim, 256)，every4 注入层 `range(1, L-2, 4)`。

## 4. G2 v3（latent router，矩阵状态）

```
$PY code/g2_state2.py --fam qwen25 ...         # 截断历史特征（层 L//2、3L//4 拼接）
$PY code/train_g2v2.py --feat runs/g2_state2 --final_test ...   # 冻结配方：
#   B6+B7@0.1、read_pos 3、α=0.25（IS 加权）、decay none、epochs 2
#   final_test 剔除 + te 替换（train_g2v2.py line 234–239）
```
- 干净链权重：qwen25 `runs/g2v3_qwen25_ftest_clean`；三家族 `runs/ft_{llama31,yi15,q3}`。
- 判定：`code/bootstrap_gate.py`（按对话重采样 10000 次，seed 20261204）→ `results/r_g2v3_*_ft_clean{,_bootstrap}.json`。
- 结构：DeltaWrite（gated delta rule，8 头 × 128×128，fla chunk 内核）+ ReadProj（W_q 查询、W_o 零初始化）；训练目标 = reply 段逐 token top-64 KL 对齐 Instruct 全前缀 teacher。
- 历史事故（影响读数解释，见 REPORT §3.4）：选型集污染（原 test 被读 12 次）→ final_test；G1 基线泄漏（final_test 切自 G1 train 池）→ G1@2408 干净重训。

## 5. P2（端到端七对照）

```
# 生成（turns 模式：k∈{10,20,50}，196 点/条件；probe 模式：90 条 probe 对话）
$PY code/p2_gen.py --fam {qwen25,llama31,yi15,q3} --cond {C0..C6} [--mode probe] \
    --gpu N --gpu_i M --out runs/p2/{fam}_{cond}/gen.jsonl
# 七对照（PREREG R10 §5.5）：C0=inst 全前缀；C1=base 全前缀+URIAL 5-shot（train 池 seed 20261204）；
#   C2=base+router+短窗（主实验，S=完整历史特征→DeltaWrite，每步注入 f_l(h_t)+W_o·S^T W_q h_t）；
#   C3=inst+短窗；C4=inst+router（S 由 mi 对完整历史前向取特征）；C5=base+静态 steering
#   （P1 bases.pt 的 U U^T mu，每轮同向量）；C6=虚拟 KV 槽（8 个重复末 token 前向扩 KV，
#   p-1 的 delta 经 o_proj 聚合矩阵 lstsq 解成 V 覆写 value_cache，(p+8)/8 均匀注意力补偿，生成步零注入）
# 解码：greedy、max_new 96、统一文本级停止（EOS/双换行/「\n用户」——BPE 复合 token 使 id 级检测失效，见 REPORT §4.1）
# judge（llm-center 网关，正反序各一、平局半、按对话 bootstrap CI）：
$PY code/p2_judge.py --a <gen.jsonl> --b <gen.jsonl> --out <json>     # key 不落盘，守 40RPM
# profile 探针评分（问句分类 city/pet/event/job/food/hobby/gift，封闭值域关键词映射+幻觉检查）：
$PY code/p2_probe_score.py --gens fam:cond:path,... --out results/r_p2_probe.json
```
产物：`runs/p2/judge/*.json`、`results/r_p2_probe.json`。生成点脚本在 `runs/p2/*.sh`（gen46/gen_ly/gen_probe/probe_fix/judge3/judge4/judge5，全部 trap-EXIT status.json）。

## 6. P3（时延与边说边想）

```
$PY code/p3_latency.py --fam qwen25 --gpu N --gpu_i M --out results/r_p3_latency_qwen25.json
$PY code/p3_fig.py                              # figures/p3_latency_qwen25.png/.pdf
```
三条件（C0-full / C0-cache / C2）× N∈{1..200} 轮：TTFT、峰值显存；边说边想（用户话 5 token/块 ≈200ms）块均时延 + 说完后首 token。
注意：脚本原输出的 `pass_p3` 字段是负斜率比较方向 bug，已作废（归档 json 有 note）——判定以 REPORT §5 的两句事实陈述为准。

## 7. 已知坑（复现时必读）

- `PYTHONNOUSERSITE=1` 必带（否则 ~/.local 的 transformers 4.57.6 盖掉 5.5.3）。
- Qwen BPE 把 `\n\n` 粘进前一个 token（`！\n\n`=87256 单 token）——任何「双换行停止」必须文本级检测。
- transformers 5.5.3 的 KV cache 写法：`past_key_values.layers[l].values`（无 `value_cache` 属性）；覆写多槽需广播形状 `[nkv,1,hd]`。
- `cd A && setsid … & setsid …` 的 `&&` 只绑定第一个命令——后台命令一律绝对路径。
- 修 bug 后必须用输出 diff/md5 验证行为真的变了（P2 停止修复 v1/v2 单测全过但与旧代码输出逐字节一致的教训）。
- 批量脚本启动后 sleep ≥60 核对 status.json + GPU 占用 + 日志首行。
