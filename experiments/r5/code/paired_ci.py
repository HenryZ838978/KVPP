"""R4 V2 配对 bootstrap CI（判据 1/3 口径：按对话重采样 1 万次，seed 0）。

对 (R条件 − C0) 与 (R条件 − B0) 的 per-point 配对差，按 cls 分层算均值与 95% CI。
用法: paired_ci.py <tagRtxt> ...（自动配 r_v1_{cond}_vr4.json）
"""
import json
import random
import sys

ROOT = "/cache/zhangjing/samantha"
REF = {"C0": json.load(open(f"{ROOT}/r4/results/r_v1_C0_vr4.json"))["per_point"],
       "B0": json.load(open(f"{ROOT}/r4/results/r_v1_B0_vr4.json"))["per_point"]}
N_BS = 10000


def by_key(rows):
    return {(r["did"], r["turn"], r["q"]): r["sc"] for r in rows}


def paired_diffs(rows_r, rows_b, cls):
    kb = by_key(rows_b)
    out = []
    for r in rows_r:
        if r["cls"] != cls:
            continue
        k = (r["did"], r["turn"], r["q"])
        if k in kb:
            out.append((r["did"], r["sc"] - kb[k]))
    return out


def boot_ci(diffs):
    """按对话重采样 1 万次（seed 0），返回均值与 95% CI。"""
    dids = sorted({d for d, _ in diffs})
    by_did = {d: [v for dd, v in diffs if dd == d] for d in dids}
    rng = random.Random(0)
    means = []
    for _ in range(N_BS):
        sel = [rng.choice(dids) for _ in dids]
        vals = [v for d in sel for v in by_did[d]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return (means[int(0.025 * N_BS)], means[int(0.975 * N_BS)])


for tag in sys.argv[1:]:
    d = json.load(open(f"{ROOT}/r4/results/r_v1_Rtxt_{tag}.json"))
    print(f"== Rtxt {tag} (K={d['K']} k={d['k']}) ==")
    for ref_name in ("C0", "B0"):
        for cls in ("mid", "profile", "update"):
            diffs = paired_diffs(d["per_point"], REF[ref_name], cls)
            if not diffs:
                continue
            m = sum(v for _, v in diffs) / len(diffs)
            lo, hi = boot_ci(diffs)
            print(f"  {cls:7s} − {ref_name}: {m:+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]  n={len(diffs)}",
                  flush=True)
