"""R5 V3 配对 bootstrap CI（PREREG_R5 §3 口径：按对话重采样 1 万次，seed 0）。

R-sum 臂 vs 三个参照（全部 val_r4_all、同集同解码可直接配对）：
  C0 / B0：r4/results/r_v1_{C0,B0}_vr4.json（R4 选型读数，只读引用）
  Rtxt k5：r4/results/r_v1_Rtxt_vr4_k5K50.json（被改进对象）
按 cls 分层（mid/profile/update）+ mid 的 direct/implicit 拆分（判据 7）。
用法: paired_ci_r5.py vr4_lim40 vr4_lim80 vr4_lim160   （自动配 r5/results/r_v1_Rsum_<tag>.json）
"""
import json
import random
import sys

ROOT = "/cache/zhangjing/samantha"
REFS = {
    "C0": json.load(open(f"{ROOT}/r4/results/r_v1_C0_vr4.json"))["per_point"],
    "B0": json.load(open(f"{ROOT}/r4/results/r_v1_B0_vr4.json"))["per_point"],
    "Rtxt_k5": json.load(open(f"{ROOT}/r4/results/r_v1_Rtxt_vr4_k5K50.json"))["per_point"],
}
N_BS = 10000


def by_key(rows):
    return {(r["did"], r["turn"], r["q"]): r["sc"] for r in rows}


def paired_diffs(rows_r, rows_b, cls, style=None):
    kb = by_key(rows_b)
    out = []
    for r in rows_r:
        if r["cls"] != cls or (style and r["style"] != style):
            continue
        k = (r["did"], r["turn"], r["q"])
        if k in kb:
            out.append((r["did"], r["sc"] - kb[k]))
    return out


def boot_ci(diffs):
    """按对话重采样 1 万次（seed 0），返回 95% CI。"""
    dids = sorted({d for d, _ in diffs})
    by_did = {d: [v for dd, v in diffs if dd == d] for d in dids}
    rng = random.Random(0)
    means = []
    for _ in range(N_BS):
        sel = [rng.choice(dids) for _ in dids]
        vals = [v for d in sel for v in by_did[d]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return means[int(0.025 * N_BS)], means[int(0.975 * N_BS)]


for tag in sys.argv[1:]:
    d = json.load(open(f"{ROOT}/r5/results/r_v1_Rsum_{tag}.json"))
    print(f"== Rsum {tag} (K={d['K']} k={d['k']} lim={d['lim']}) acc={d['acc']:.4f} "
          f"recall@k={d.get('recall_at_k', float('nan')):.3f} "
          f"tok {d.get('n_tok_raw_mean', 0):.0f}->{d.get('n_tok_sum_mean', 0):.0f} "
          f"ratio={d.get('compress_ratio', 0):.3f} comp_ms={d.get('comp_ms_mean', 0):.0f} ==", flush=True)
    for ref_name, rows_b in REFS.items():
        for cls in ("mid", "profile", "update"):
            diffs = paired_diffs(d["per_point"], rows_b, cls)
            if not diffs:
                continue
            m = sum(v for _, v in diffs) / len(diffs)
            lo, hi = boot_ci(diffs)
            print(f"  {cls:7s} − {ref_name:7s}: {m:+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]  n={len(diffs)}",
                  flush=True)
        for st in ("direct", "implicit"):
            diffs = paired_diffs(d["per_point"], rows_b, "mid", st)
            if diffs:
                m = sum(v for _, v in diffs) / len(diffs)
                lo, hi = boot_ci(diffs)
                print(f"  mid/{st:8s} − {ref_name:7s}: {m:+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]  n={len(diffs)}",
                      flush=True)
    print(flush=True)
