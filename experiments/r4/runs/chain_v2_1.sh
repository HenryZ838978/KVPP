#!/bin/bash
# R4 链式 v2.1（R44 裁定版）：等生成完 → QC → 合并冻结 → A1 扫档（K/k 解耦 + ceil 臂）
# 臂表（val_r4 96 对话 512 探针）：
#   GPU1  B0,C0,RgoldC 参照                  tag _vr4
#   GPU2  Rtxt K=10  k=2   （R3 复现，K 不动）  tag _vr4_k2
#   GPU3  Rtxt K=50  k=5                     tag _vr4_k5K50
#   GPU4  Rtxt K=50  k=10                    tag _vr4_k10K50
#   GPU5  Rtxt K=50  k=50  （召回天花板 ceil）  tag _vr4_ceilK50
# GPU0 已被 voiceagent 占用，让出。新臂配置已冒烟（r_v1_Rtxt_smoke_ceil.json，13:53）。
ROOT=/cache/zhangjing/samantha
PY=/cache/zhangjing/miniconda3/envs/samantha/bin/python
EV="HOME=/cache/zhangjing HF_HOME=/cache/zhangjing/.cache/huggingface PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1"
cd $ROOT

# 1. 等生成进程清零（剩 val long）
while pgrep -f gen_dialogs_r4.py > /dev/null; do sleep 60; done
echo "[chain] GEN DONE $(date '+%F %T')" >> r4/runs/chain_v2/log
wc -l r4/data/test_r4_short.jsonl r4/data/test_r4_long_s0.jsonl r4/data/test_r4_long_s1.jsonl \
      r4/data/test_r4_long_s2.jsonl r4/data/val_r4_short.jsonl r4/data/val_r4_long.jsonl \
      >> r4/runs/chain_v2/log 2>&1

# 2. QC test_r4（唯一允许剔除：轮空/截断/<2字/含<think；记录 qc_log_r4.json，不改数据）
env $EV $PY -I r4/code/qc_r4.py >> r4/runs/chain_v2/log 2>&1
echo "[chain] QC DONE $(date '+%F %T')" >> r4/runs/chain_v2/log

# 3. 合并 test_r4.jsonl + md5（候选冻结版；正式冻结待巡检核对 QC 后写 PREREG 修订记录）
cat r4/data/test_r4_short.jsonl r4/data/test_r4_long_s0.jsonl \
    r4/data/test_r4_long_s1.jsonl r4/data/test_r4_long_s2.jsonl > r4/data/test_r4.jsonl
md5sum r4/data/test_r4.jsonl | tee r4/data/test_r4.md5 >> r4/runs/chain_v2/log

# 4. 合并 val_r4_all.jsonl
cat r4/data/val_r4_short.jsonl r4/data/val_r4_long.jsonl > r4/data/val_r4_all.jsonl
echo "[chain] MERGE DONE $(date '+%F %T')" >> r4/runs/chain_v2/log

# 5. A1 扫档（R44：K/k 解耦 + ceil 先决读数）：GPU1-5 并行
env $EV CUDA_VISIBLE_DEVICES=1 $PY -I r4/code/v1_eval.py --gpu 0 \
  --data r4/data/val_r4_all.jsonl --conds B0,C0,RgoldC --tag _vr4 \
  > r4/runs/v2/log_ref 2>&1 &
env $EV CUDA_VISIBLE_DEVICES=2 $PY -I r4/code/v1_eval.py --gpu 0 \
  --data r4/data/val_r4_all.jsonl --conds Rtxt --K 10 --k 2 --tag _vr4_k2 \
  > r4/runs/v2/log_k2 2>&1 &
env $EV CUDA_VISIBLE_DEVICES=3 $PY -I r4/code/v1_eval.py --gpu 0 \
  --data r4/data/val_r4_all.jsonl --conds Rtxt --K 50 --k 5 --tag _vr4_k5K50 \
  > r4/runs/v2/log_k5 2>&1 &
env $EV CUDA_VISIBLE_DEVICES=4 $PY -I r4/code/v1_eval.py --gpu 0 \
  --data r4/data/val_r4_all.jsonl --conds Rtxt --K 50 --k 10 --tag _vr4_k10K50 \
  > r4/runs/v2/log_k10 2>&1 &
env $EV CUDA_VISIBLE_DEVICES=5 $PY -I r4/code/v1_eval.py --gpu 0 \
  --data r4/data/val_r4_all.jsonl --conds Rtxt --K 50 --k 50 --tag _vr4_ceilK50 \
  > r4/runs/v2/log_ceil 2>&1 &
wait
echo "[chain] V2 A1 ALL DONE $(date '+%F %T')" >> r4/runs/chain_v2/log
