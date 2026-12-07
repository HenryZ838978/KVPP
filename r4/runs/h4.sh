#!/bin/bash
# R4 H4：test_r4 只读一次（冻结 md5 eec4c1c31cea57d505525828938fbd59，PREREG_R4 §3）。
# 前置：R-mm val 护栏过关（R-mm mid ≤ B0+5pp）后才允许启动本脚本。
# 臂表（test_r4 243 对话 / 1290 探针）：
#   GPU1  B0,C0,RgoldC 参照        tag _tr4
#   GPU2  Rtxt K=50 k=5（最佳条件）  tag _tr4_best
#   GPU3  Rmm  K=50 k=5（护栏）     tag _tr4_mm
ROOT=/cache/zhangjing/samantha
PY=/cache/zhangjing/miniconda3/envs/samantha/bin/python
EV="HOME=/cache/zhangjing HF_HOME=/cache/zhangjing/.cache/huggingface PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1"
cd $ROOT

md5sum r4/data/test_r4.jsonl   # 启动时核对冻结 md5，不符即人工中止
echo "[h4] LAUNCH $(date '+%F %T')" >> r4/runs/h4/log

env $EV CUDA_VISIBLE_DEVICES=1 $PY -I r4/code/v1_eval.py --gpu 0 \
  --data r4/data/test_r4.jsonl --conds B0,C0,RgoldC --tag _tr4 \
  > r4/runs/h4/log_ref 2>&1 &
env $EV CUDA_VISIBLE_DEVICES=2 $PY -I r4/code/v1_eval.py --gpu 0 \
  --data r4/data/test_r4.jsonl --conds Rtxt --K 50 --k 5 --tag _tr4_best \
  > r4/runs/h4/log_best 2>&1 &
env $EV CUDA_VISIBLE_DEVICES=3 $PY -I r4/code/v1_eval.py --gpu 0 \
  --data r4/data/test_r4.jsonl --conds Rmm --K 50 --k 5 --tag _tr4_mm \
  > r4/runs/h4/log_mm 2>&1 &
wait
echo "[h4] ALL DONE $(date '+%F %T')" >> r4/runs/h4/log
