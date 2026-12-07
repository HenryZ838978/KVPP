# REPRODUCE_R3 — 复现手册（随 H3 出数补全）

> 环境：`/cache/zhangjing/miniconda3/envs/samantha/bin/python`（torch 2.9.1+cu128、transformers 5.5.3），
> 所有命令带 `HOME=/cache/zhangjing HF_HOME=/cache/zhangjing/.cache/huggingface PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1`，
> GPU 双映射 `CUDA_VISIBLE_DEVICES=N … --gpu 0`。ckpt：`r2/runs/h0/ckpt.pt`（只读）。
> 下称 `$PY` = 上面的 python。

## 1. 数据（S0）

```bash
# test_r3：240 对话（短 510000+/长 610000+，rng=700000+id），冻结 md5
$PY -I r3/code/gen_dialogs_r3.py --gpu 0 --plan_only          # split_r3.json + probe_bank_r3.json
md5sum r3/data/test_r3.jsonl   # 405832554c883eb3d8e8572439868256（PREREG 修订 1）
$PY -I r3/code/qc_r3.py --data r3/data/test_r3.jsonl          # 0 剔除、gold_turn 对齐
# val_r3 选型集（含 boost）：104 对话 633 探针
$PY -I r3/code/gen_dialogs_r3.py --gpu 0 --val_r3 …           # 48 短 520000+ / 16 长 620000+
$PY -I r3/code/gen_dialogs_r3.py --gpu 0 --implicit_boost …   # 24 短 530000+ / 16 长 630000+
cat r3/data/val_r3*.jsonl > r3/data/val_r3_all.jsonl
```

## 2. 检索模型（S0）

bge-m3 / bge-reranker-v2-m3：ModelScope 下载到 `/cache/zhangjing/models/`（坑：ModelScope 上
bge-m3 权重是 pytorch_model.bin，dl_ms.py 的 allow_patterns 需补 `*.bin`）。

## 3. V1 选型（val 网格）

```bash
# 插位消融（oracle）：Rgold（mem 后）vs RgoldC（紧前，R32 定）
$PY -I r3/code/v1_eval.py --gpu 0 --data r2/data/v3_val.jsonl --conds RgoldC --tag _val
# K/k/chunk/rlayer 网格 + Rmm 护栏 + Rfact 消融（grid3/grid4/grid5，脚本在 r3/runs/v1/）
$PY -I r3/code/v1_eval.py --gpu 0 --data r3/data/val_r3_all.jsonl --conds Rtxt --K 10 --k {2,3,4} --tag _vr3_k{K}
$PY -I r3/code/v1_eval.py --gpu 0 --data r3/data/val_r3_all.jsonl --conds Rrep --k 3 --rlayer {8,16,24} --tag _vr3_rl{L}
# fact 抽取（Rfact 写入侧）→ Rfact 评测
$PY -I r3/code/fact_extract.py --gpu 0 --data r3/data/val_r3_all.jsonl --out r3/runs/v1/facts_vr3.json
$PY -I r3/code/v1_eval.py --gpu 0 --data r3/data/val_r3_all.jsonl --conds Rfact --K 10 --k 3 \
  --rfacts r3/runs/v1/facts_vr3.json --tag _vr3
# A/B 辅口径（判据只走主口径；rescore 的 --data 须显式指对应数据集）
$PY -I r3/code/rescore.py --tag _vr3_k2 --data r3/data/val_r3_all.jsonl
$PY -I r3/code/rescore.py --tag _vr3_rl16 --data r3/data/val_r3_all.jsonl   # R-rep A/B 档（验收 P1 补落盘）
```

定选结论：R-txt，K=10，k=2，chunk=turn，插位=紧前（规则：Δprofile ≥ −5pp 约束下 mid 最高）；
R-rep rlayer=16；R-fact 对齐 k=3（消融）。

## 4. H3（test_r3 主读数，一次）

```bash
r3/runs/h3/run_h3.sh   # md5 校验 → fact_extract → GPU0 B0,C0,Rgold,RgoldC + h3_drift；
                       # GPU1 Rtxt k2 / Rfact k3 / Rrep rl16 / Rmm k3；输出 r3/results/r_v1_*_h3.json
$PY -I r3/code/rescore.py --tag _h3 --data r3/data/test_r3.jsonl     # A/B 档并排
```

不漂（判据 5，373 正常轮 × B0/C0/Rtxt；首跑 C0 OOM，修复版见 log_drift2）：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -I r3/code/h3_drift.py --gpu 0 \
  --data r3/data/test_r3.jsonl --conds B0,Rtxt,C0 --K 10 --k 2 --out r3/results/r_h3_drift.json
```

门控 / 插入形态两组探索性追加实验（val_r3 上，不进判据；test_r3 已读一次不重读）：

```bash
r3/runs/v1/grid7_gate.sh   # Rtxtgate τ{-6,-5,-4} × k3；gate 分数 bug 修复见 results/invalid/README_grid6.json
                            # （输出 tag _vr3g2_）
$PY -I r3/code/v1_eval.py --gpu 0 --data r3/data/val_r3_all.jsonl --conds Rtxtwrap \
  --K 10 --k {2,3} --tag _vr3w_k{2,3}    # R-txt-wrap 插入形态消融（grid8，负结果）
r3/runs/v1/grid9_rrepmm.sh            # Rrepmm：R-mm 的 R-rep 变体（验收 P2 补做，val_r3 诊断不进判据）
$PY -I r3/code/tau_dist.py            # 门控 τ 定档分数分布 · 全量确定性复算 → r3/results/r_tau_dist.json
```

## 5. P3″（时延）

```bash
$PY -I r3/code/p3_r3.py --gpu 0 --conds Rtxt,Rrep --K 10 --k 2 --rlayer 16 --out r3/results/r_p3_r3.json
$PY -I r3/code/fig_p3.py    # r3/figures/p3_latency.png（CJK 字体 NotoSansSC 由 woff2 经 fontTools 转 ttf）
```

注：P3″ 与 grid6/7/8 落盘时 `Retriever.rerank()` 含一处重复前向死代码（读数落盘后修复，
数值不受影响、rerank 分项耗时约为实测两倍，见 REPORT §6 说明）；复现命令在修复版代码上
跑出的 rerank 耗时会低于 REPORT 所报，属预期。

## 6. 回归断言（R-rep 实现正确性）

```bash
$PY -I r3/code/test_regress.py --gpu 0
# 断言 A：块拼回 vs 整段一次前向，first-token logits 差 < 1.0（实测 0.438，argmax 一致）
# 断言 B：B0 答错（幻觉出别的猫名）/ 事实轮文本紧前答对 / 同轮 KV 块紧前也答对
```
