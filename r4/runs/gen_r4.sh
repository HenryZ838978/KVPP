#!/bin/bash
# R4 数据生成（gen_dialogs_r4）：6 卡分片并行；--shard/--nshard + resume 自愈（gen 内建按 out 已有 id 续跑）
# test_r4：短 162（GPU0）/ 长 81 × 3 分片（GPU1-3）；val_r4：短 64（GPU4）/ 长 32（GPU5）
set -e
ROOT=/cache/zhangjing/samantha
PY=/cache/zhangjing/miniconda3/envs/samantha/bin/python
EV="HOME=/cache/zhangjing HF_HOME=/cache/zhangjing/.cache/huggingface PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1"

gen () {  # kind gpu shard nshard out
  env $EV CUDA_VISIBLE_DEVICES=$2 $PY -I r4/code/gen_dialogs_r4.py --kind $1 --gpu 0 \
    --shard $3 --nshard $4 --out $5
}

cd $ROOT
gen short 0 0 1 r4/data/test_r4_short.jsonl      > r4/runs/gen_r4/log_ts0 2>&1 &
gen long  1 0 3 r4/data/test_r4_long_s0.jsonl   > r4/runs/gen_r4/log_tl0 2>&1 &
gen long  2 1 3 r4/data/test_r4_long_s1.jsonl   > r4/runs/gen_r4/log_tl1 2>&1 &
gen long  3 2 3 r4/data/test_r4_long_s2.jsonl   > r4/runs/gen_r4/log_tl2 2>&1 &
# val 调用必须带 --val（id 段 570000+/670000+，64/32 条）——12:33 版漏传，val 误用 test id 段，已废重跑
env $EV CUDA_VISIBLE_DEVICES=4 $PY -I r4/code/gen_dialogs_r4.py --kind short --gpu 0 \
  --val --out r4/data/val_r4_short.jsonl > r4/runs/gen_r4/log_vs4 2>&1 &
env $EV CUDA_VISIBLE_DEVICES=5 $PY -I r4/code/gen_dialogs_r4.py --kind long --gpu 0 \
  --val --out r4/data/val_r4_long.jsonl > r4/runs/gen_r4/log_vl5 2>&1 &
wait
echo "GEN R4 ALL DONE $(date '+%F %T')"
