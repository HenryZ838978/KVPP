"""τ 分数分布 · 全量确定性复算（验收次要观察补做）。

REPORT §4 / REJECTED 5 引用的门控 τ 定档依据（gold 命中 median −2.80 / 未命中 −6.32、
P10 −6.91 / P90 −0.64）原出自 120 探针抽样，无 json 落盘。本脚本在 val_r3_all 的全部
mid 探针（gold_turn ≥ 0）上重算：embedding 召回 top-K（K=10）→ rerank 原始分 →
top1 分数；按「gold turn 是否进入 top-K」（召回阶段命中）分组报分位数。确定性、无采样。

口径先行（不看结果）：分组 = gold_turn ∈ 召回 top-K；同时落盘「gold 是否为 rerank top1」
口径作参考。输出 r3/results/r_tau_dist.json。
"""
import json, sys
import torch

sys.path.insert(0, "/cache/zhangjing/samantha/r3/code")
sys.path.insert(0, "/cache/zhangjing/samantha/r2/code")
from v1_eval import Retriever, build_index, probe_points, gold_turn_of

ROOT = "/cache/zhangjing/samantha"
K = 10

ds = {}
for line in open(f"{ROOT}/r3/data/val_r3_all.jsonl"):
    d = json.loads(line)
    ds[d["id"]] = d

rt = Retriever(0)
tok = None  # build_index 的 tok 仅用于句级分句；整轮口径不需要
rows = []
for did in sorted(ds):
    d = ds[did]
    for p in probe_points(d):
        pr = p["probe"]
        if pr["cls"] != "mid":
            continue
        gt = gold_turn_of(d, pr)
        if gt < 0:
            continue
        t = p["turn"]
        texts, turns, embs = build_index(rt, tok, d, up_to=t - 1, chunk="turn")
        if not turns:
            continue
        sims = embs @ rt.embed([p["q"]])[0]
        topK = sorted(range(len(turns)), key=lambda j: -float(sims[j]))[:K]
        sc = rt.rerank_scores(p["q"], [texts[j] for j in topK])
        order = sorted(range(len(topK)), key=lambda j: -float(sc[j]))
        rows.append(dict(did=did, turn=t, gold_turn=gt,
                         hit_in_topK=int(gt in [turns[j] for j in topK]),
                         hit_is_top1=int(turns[topK[order[0]]] == gt),
                         top1_score=float(sc[order[0]])))


def stats(vals):
    if not vals:
        return None
    s = sorted(vals)

    def pct(q):
        i = q * (len(s) - 1)
        lo, hi = int(i), min(int(i) + 1, len(s) - 1)
        return round(s[lo] + (s[hi] - s[lo]) * (i - lo), 2)
    return dict(n=len(s), median=round(s[len(s) // 2], 2), p10=pct(0.10), p90=pct(0.90))


out = dict(created=__import__("time").strftime("%F %T"), K=K, chunk="turn",
           data="r3/data/val_r3_all.jsonl", n_probes=len(rows),
           by_hit_in_topK={}, by_hit_is_top1={})
for key, grp in (("by_hit_in_topK", "hit_in_topK"), ("by_hit_is_top1", "hit_is_top1")):
    for v in (0, 1):
        out[key]["hit" if v else "miss"] = stats([r["top1_score"] for r in rows if r[grp] == v])
json.dump(dict(out, per_probe=rows), open(f"{ROOT}/r3/results/r_tau_dist.json", "w"),
          ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k != "per_probe"}, ensure_ascii=False, indent=1))
