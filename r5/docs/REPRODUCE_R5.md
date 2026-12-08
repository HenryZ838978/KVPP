# REPRODUCE_R5 — 复现手册

环境：`.037` 机；`PY=/cache/zhangjing/miniconda3/envs/samantha/bin/python`；所有命令带
`HOME=/cache/zhangjing HF_HOME=/cache/zhangjing/.cache/huggingface PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1`。
工作根目录 `/cache/zhangjing/samantha/`。模型：`/cache/zhangjing/models/Qwen3-8B`（底座+压缩器同一实例）、
`bge-m3`、`bge-reranker-v2-m3`；ckpt `r2/runs/h0/ckpt.pt`（M=64）。

## 1. 顺序总览

```
S0  PREREG_R5.md（先于一切结果）→ test_r5 生成/冻结 → 压缩器冒烟
V3  val_r4_all 六变体扫档（v1 lim{40,80,160} + v2 lim{40,80} + v2-lit lim80）→ 收尾判决（PREREG 修订 3）
H5  test_r5 一次读数：B0,C0 / Rtxt k5 / Rsum v2lim80 / Rsummm v2lim80 → h5_ci_r5.py
P5  p5_r5.py 五深档（Rtxt,Rsum critpath/partial + C0-cache）+ bench_comp.py 前向三拆
判据5  h5_drift.py 四条件 377 正常轮
```

## 2. test_r5 生成与冻结

```bash
$PY -I r5/code/gen_dialogs_r5.py --plan_only --out_dir r5/data   # plan: split_r5.json + probe_bank_r5.json
bash r5/runs/gen_r5.sh                                           # GPU0-3 四分片，chain 自动 QC→合并→md5
md5sum r5/data/test_r5.jsonl > r5/data/test_r5.md5               # 5020eadcc63bde837278bf3a6381648f
```
id/seed 段：短 580000+i / 长 680000+i，rng=Random(940000+id)，与 R1–R4 无重叠；QC 零剔除（qc_log_r5.json，243/243）。

## 3. V3 选型（val_r4_all，与 R4 参照同集配对）

```bash
$PY -I r5/code/v1_eval_r5.py --gpu 1 --data r4/data/val_r4_all.jsonl --conds Rsum \
    --K 50 --k 5 --lim 40 --sump v1 --tag _vr4_lim40     # 同法 lim80/160、--sump v2 lim40/80、--sump v2lit lim80
$PY -I r5/code/paired_ci_r5.py vr4_lim40 vr4_lim80 vr4_lim160      # v1 三档（vs r4 只读参照 C0/B0/Rtxt_k5）
$PY -I r5/code/paired_ci_r5.py vr4_v2lim40 vr4_v2lim80 vr4_v2lit80 # v2 族三档
```
冒烟（长对话大候选池，硬规则）：`--data r4/data/val_r4_long.jsonl --limit 4`；冒烟读数不进 REPORT。
参照读数（只读）：`r4/results/r_v1_{C0,B0}_vr4.json`、`r_v1_Rtxt_vr4_k5K50.json`。

## 4. H5 一次读数（test_r5，md5 校验后）

```bash
SUMP=v2 LIM=80 bash r5/runs/h5/run.sh    # 发车前 md5sum -c；GPU0=B0,C0 / 1=Rtxt k5 / 2=Rsum / 3=Rsummm，tag _tr5
bash r5/runs/h5/chain.sh                # 五 json 落盘后自动：
$PY -I r5/code/h5_ci_r5.py --tag _tr5 Rsum-C0 Rsum-B0 Rsum-Rtxt Rsummm-B0 Rsummm-Rsum Rtxt-C0 Rtxt-B0 B0-C0
```

## 5. P5 时延

```bash
$PY -I r5/code/bench_comp.py --gpu 0                          # C 档：前向三拆 → p5_comp_breakdown.json
$PY -I r5/code/p5_r5.py --gpu 4 --conds Rtxt,Rsum --depths 5,30,80,130,199 \
    --sump v2 --lim 80 --out r5/results/r_p5_r5.json           # A/B 档：critpath/partial + 说话期占用
# 冒烟：--depths 5 --out r5/results/r_p5_r5_smoke.json（读数不进 REPORT）
```

## 6. 判据 5 不漂

```bash
$PY -I r5/code/h5_drift.py --gpu 5 --data r5/data/test_r5.jsonl \
    --conds B0,C0,Rtxt,Rsum --lim 80 --sump v2 --out r5/results/r_h5_drift_tr5.json
```

## 7. 产物清单

- 数据：`r5/data/{split_r5,probe_bank_r5,qc_log_r5}.json`、`test_r5_{short,long_s0-2}.jsonl`、`test_r5.jsonl/.md5`
- 结果：`r5/results/r_v1_Rsum_*.json`（六变体 val）、`r_v1_{B0,C0,Rtxt,Rsum,Rsummm}_tr5.json`（H5）、
  `paired_ci_{v3,v3b,h5}_r5.txt`、`r_p5_r5.json`、`p5_comp_breakdown.json`、`r_h5_drift_tr5.json`
- 日志：`r5/runs/{gen_r5,v3,v3b,h5,p5}/`
- 判据 3 机制变量：逐点 `n_tok_raw/n_tok_sum/comp_ms` 在各 r_v1_Rsum_*.json 的 per_point 里
