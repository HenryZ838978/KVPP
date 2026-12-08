"""R6/R7：从 train 集切 final_test（344 条，按对话 id、固定 seed）。

背景：原 test（id%10==0）在 v3 选型过程中被读过 12 次，作废为选型集。
本脚本在切分前不看任何模型读数，只做确定性切分：
  - 候选 = train 集（id%10 not in (0,5)，共 2751 条）；
  - 按 id 升序排序，torch.Generator().manual_seed(20261204) 做随机置换，取前 344 条；
  - 输出 results/<data>/final_test_ids.json（id 列表 + seed + 时间戳）。
剩余 2407 条为新 train（train_g2v2.py --final_test 会把这些 id 从 train 剔除并作为 te 评估）。
"""
import glob, json, time
import torch

CAND = sorted(d["id"] for f in sorted(glob.glob("data/v2_*.jsonl"))
              for d in map(json.loads, open(f))
              if d["id"] % 10 not in (0, 5))
g = torch.Generator().manual_seed(20261204)
perm = torch.randperm(len(CAND), generator=g).tolist()
final_ids = sorted(CAND[i] for i in perm[:344])
assert len(final_ids) == 344 and not (set(final_ids) & {d for d in CAND if d not in final_ids})
assert all(i % 10 not in (0, 5) for i in final_ids)
out = "results/r_qwen25_v2/final_test_ids.json"
json.dump(dict(ids=final_ids, seed=20261204, n=len(final_ids), cut_at=time.strftime("%F %T")),
          open(out, "w"))
print(f"final_test {len(final_ids)} 条已写入 {out}（train 剩 {len(CAND)-344} 条）")
