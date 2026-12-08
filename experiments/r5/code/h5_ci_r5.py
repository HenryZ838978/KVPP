"""R5 H5 配对 bootstrap CI（test_r5 一次读数后的判据 1/2/6/7 统计，PREREG_R5 §3 口径）。

与 paired_ci_r5.py（val 版，参照 r4 只读读数）不同：参照是 R5 自产的 test_r5 读数
（r5/results/r_v1_<Cond><tag>.json，五条件同集同 seed 同解码，可直接配对）。
按对话重采样 1 万次，seed 0；cls 分层 + mid direct/implicit 拆分。
用法: h5_ci_r5.py --tag _tr5 Rsum-C0 Rsum-B0 Rsum-Rtxt Rsummm-B0 Rsummm-Rsum Rtxt-C0 Rtxt-B0 B0-C0
"""
import argparse
import json
import random

ROOT = "/cache/zhangjing/samantha"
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_tr5")
    ap.add_argument("pairs", nargs="+", help="形如 Rsum-C0 的配对（前者 − 后者）")
    a = ap.parse_args()
    cache = {}

    def load(cond):
        if cond not in cache:
            cache[cond] = json.load(open(f"{ROOT}/r5/results/r_v1_{cond}{a.tag}.json"))
            d = cache[cond]
            print(f"[load] {cond}{a.tag} acc={d['acc']:.4f} n={len(d['per_point'])}", flush=True)
        return cache[cond]["per_point"]

    for pair in a.pairs:
        ca, cb = pair.split("-")
        da, db = load(ca), load(cb)
        print(f"== {ca} − {cb} (test_r5) ==", flush=True)
        for cls in ("mid", "profile", "update"):
            diffs = paired_diffs(da, db, cls)
            if not diffs:
                continue
            m = sum(v for _, v in diffs) / len(diffs)
            lo, hi = boot_ci(diffs)
            print(f"  {cls:7s}: {m:+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]  n={len(diffs)}", flush=True)
        for st in ("direct", "implicit"):
            diffs = paired_diffs(da, db, "mid", st)
            if diffs:
                m = sum(v for _, v in diffs) / len(diffs)
                lo, hi = boot_ci(diffs)
                print(f"  mid/{st:8s}: {m:+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]  n={len(diffs)}", flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()
