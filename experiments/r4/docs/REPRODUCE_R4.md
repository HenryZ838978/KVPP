# REPRODUCE_R4 — 复现手册

环境：`PY=/cache/zhangjing/miniconda3/envs/samantha/bin/python`；所有命令带
`HOME=/cache/zhangjing HF_HOME=/cache/zhangjing/.cache/huggingface PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1`，
工作目录 `/cache/zhangjing/samantha`。共享只读代码在 `r2/code`（p3_latency/h1_train/h2_eval），R4 代码在 `r4/code`。

## 0. 模型与解码

Qwen3-8B（`/cache/zhangjing/models/Qwen3-8B`）no-thinking greedy max_new=96；h0 ckpt `r2/runs/h0/ckpt.pt`（B0 常数槽 M=64）；检索 bge-m3 + bge-reranker-v2-m3（`/cache/zhangjing/models/`）。

## 1. 数据（S0）

```bash
bash r4/runs/gen_r4.sh                  # test 243 + val 96 对话生成（val 必须带 --val，13:08 事故教训）
$PY -I r4/code/qc_r4.py                # QC：零剔除（qc_log_r4.json）
cat r4/data/test_r4_{short,long_s0,long_s1,long_s2}.jsonl > r4/data/test_r4.jsonl
md5sum r4/data/test_r4.jsonl           # eec4c1c31cea57d505525828938fbd59（冻结，PREREG 修订 1）
cat r4/data/val_r4_{short,long}.jsonl > r4/data/val_r4_all.jsonl
```

## 2. V2 选型（val_r4，R44 臂表）

```bash
bash r4/runs/chain_v2_1.sh   # GPU1-5 五臂：ref(B0,C0,RgoldC) / k2(K10) / k5K50 / k10K50 / ceilK50
# A2（已 REJECTED）：--conds Rtxt --K 50 --k {5,10} --rrk /cache/zhangjing/models/bge-reranker-v2-gemma --rrk_type gemma --tag _vr4_k{5,10}K50gemma
# A3（已 REJECTED）：--K 50 --k 10 --prf --tag _vr4_k10K50prf
$PY -S r4/code/paired_ci.py vr4_k2 vr4_k5K50 vr4_k10K50 vr4_ceilK50   # 配对 bootstrap CI
```

## 3. P4 时延（判据 4）

```bash
$PY -I r4/code/p4_r4.py --gpu 0 --conds Rtxt --K 50 --k {5,10} \
    --out r4/results/r_p4_r4_{k5,k10}.json     # 深度 5/30/80/130/199；--depths 可缩短（冒烟用）
$PY r4/code/fig_p4.py                          # → r4/figures/p4_latency.png
```

注意：深度扫档在 `torch.no_grad()` 下测（R2 p3_latency 同口径；R3 p3_r3 无 no_grad，其绝对值含 ~25% autograd 建图开销，不与 R4 直比）。c0_cache 行曾因无 no_grad 的 autograd 图累积 OOM（539tk prefill +3.91GiB），已修——改 p4 时保持 no_grad 别去掉。

## 4. R-mm 护栏（val 先行）

```bash
$PY -I r4/code/v1_eval.py --gpu 0 --data r4/data/val_r4_all.jsonl --conds Rmm \
    --K 50 --k 5 --tag _vr4_k5K50mm             # 冒烟：--limit 2 --tag _smoke_mm 先行
```

## 5. H4（test_r4 只读一次）

```bash
bash r4/runs/h4.sh    # 前置：R-mm val 护栏过关。GPU1 ref(B0,C0,RgoldC) / GPU2 best(Rtxt K50 k5) / GPU3 mm
$PY -I r4/code/h4_drift.py --gpu 0 --data r4/data/val_r4_all.jsonl --out r4/results/r_h4_drift_val.json   # 移植冒烟
$PY -I r4/code/h4_drift.py --gpu 0 --data r4/data/test_r4.jsonl  --out r4/results/r_h4_drift.json        # 判据 5 终评
$PY -S r4/code/h4_verdict.py                                                     # 七判据 → r_h4_verdict.json
```

## 6. 产物清单

- 选型：`r_v1_*_vr4*.json`（A1 五臂 / A2 gemma×2 / A3 prf / Rmm val）、`paired_ci_v2.txt`
- 时延：`r_p4_r4_{k5,k10}.json`、`r_p4_r4_smoke.json`、`r4/figures/p4_latency.png`
- H4：`r_v1_{B0,C0,RgoldC}_tr4.json`、`r_v1_Rtxt_tr4_best.json`、`r_v1_Rmm_tr4_mm.json`、`r_h4_drift{,_val}.json`、`r_h4_verdict.json`
- 过程：`r4/runs/{chain_v2,h4,p4,v2}/`（log + status.json）
