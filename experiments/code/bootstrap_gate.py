"""R7/R9：G2 判据的 bootstrap 95% CI（按对话重采样，10000 次）。

输入 eval_rows.json（train_g2v2.py 落盘的逐对话行：cond/probe/turns/kl/t1），
对每次重采样重算 a/b/c/d 四判据，输出各判据的点估计、CI、以及 a 的 CI 下界是否跨 10%。
用法: python bootstrap_gate.py --rows runs/g2v3_qwen25_ftest/eval_rows.json --n 10000
"""
import argparse, json, random
from collections import defaultdict

def stats(rows_t, rows_m, rows_g1):
    """rows_*: list of (kl, probe, turns)。返回四判据 + a 的相对差。"""
    pt = [r[0] for r in rows_t if r[1]]; pm = [r[0] for r in rows_m if r[1]]
    a = 1 - (sum(pt) / len(pt)) / (sum(pm) / len(pm)) if pt and pm else float("nan")
    kt = [r[0] for r in rows_t]; km = [r[0] for r in rows_m]; kg = [r[0] for r in rows_g1]
    b = (sum(km) / len(km)) / (sum(kg) / len(kg))          # 错配/G1（<1.03 即过）
    nt = [r[0] for r in rows_t if not r[1]]
    d = (sum(nt) / len(nt)) / (sum([r[0] for r in rows_g1]) / len(rows_g1)) if nt else float("nan")
    # d 的正确口径：nonprobe(true)/nonprobe(g1)
    ng1 = [r[0] for r in rows_g1 if not r[1]]
    d = (sum(nt) / len(nt)) / (sum(ng1) / len(ng1)) if nt and ng1 else d
    gl = [r[0] for r in rows_m if r[2] >= 40]; glt = [r[0] for r in rows_t if r[2] >= 40]
    gs = [r[0] for r in rows_m if 9 <= r[2] <= 12]; gst = [r[0] for r in rows_t if 9 <= r[2] <= 12]
    c = ((sum(gl) / len(gl) - sum(glt) / len(glt))) / max(1e-9, 0.5 * (sum(gs) / len(gs) - sum(gst) / len(gst))) \
        if gl and glt and gs and gst else float("nan")
    return a, b, c, d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True); ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261204)
    a = ap.parse_args()
    R = json.load(open(a.rows))
    by = defaultdict(list)                                # cond -> [(kl, probe, turns)]
    for x in R:
        by[x["cond"]].append((x["kl"], x["probe"], x["turns"]))
    for c in by: assert len(by[c]) == len(by["g2_true"]), f"{c} 行数不一致"
    n = len(by["g2_true"])
    a0, b0, c0, d0 = stats(by["g2_true"], by["g2_mismatch"], by["g1"])
    rng = random.Random(a.seed)
    A, B, C, D = [], [], [], []
    for _ in range(a.n):
        idx = [rng.randrange(n) for _ in range(n)]
        s = stats([by["g2_true"][i] for i in idx], [by["g2_mismatch"][i] for i in idx],
                  [by["g1"][i] for i in idx])
        A.append(s[0]); B.append(s[1]); C.append(s[2]); D.append(s[3])
    def ci(xs):
        xs = sorted(xs); return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs))]
    out = dict(n_dialogs=n, n_boot=a.n, seed=a.seed,
               a=dict(point=a0, lo=ci(A)[0], hi=ci(A)[1], pass_pt=a0 >= 0.10,
                      ci_lower_above_10=ci(A)[0] > 0.10),
               b=dict(point=b0, lo=ci(B)[0], hi=ci(B)[1], pass_pt=b0 >= 0.97),
               c=dict(point=c0, lo=ci(C)[0], hi=ci(C)[1], pass_pt=c0 >= 1.0),
               d=dict(point=d0, lo=ci(D)[0], hi=ci(D)[1], pass_pt=d0 <= 1.05),
               note="a=1-probe_true/probe_mismatch; b=mismatch/g1(≥0.97 过：错配不比 G1 好 3%); "
                    "c=长桶增益/(0.5*短桶增益)(≥1 过); d=nonprobe_true/nonprobe_g1(≤1.05 过)")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    outp = a.rows.replace("eval_rows.json", "bootstrap.json")     # 不匹配则退回 stem 命名，避免覆盖 rows
    if outp == a.rows:
        outp = a.rows.rsplit(".", 1)[0] + "_bootstrap.json"
    json.dump(out, open(outp, "w"), indent=1)

if __name__ == "__main__":
    main()
