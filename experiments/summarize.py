"""汇总 P1 三个家族的 analyze.json / inject.json 成紧凑表格。用法: python summarize.py results/qwen results/llama results/yi"""
import json, sys, os

for d in sys.argv[1:]:
    fam = os.path.basename(d.rstrip("/"))
    A = json.load(open(f"{d}/analyze.json")); I = json.load(open(f"{d}/inject.json")); L = A["L"]
    print(f"\n===== {fam}  L={L}  tok train/test={A['ntok_train']}/{A['ntok_test']}")
    print("基线 KL(IF||·)  [probe/nonprobe]  top1")
    for k, v in A["baseline_kl"].items():
        print(f"  {k}: {v['kl']:.3f} [{v['kl_probe']:.3f}/{v['kl_nonprobe']:.3f}] top1={v['top1']:.3f}")
    for name in ["dF", "dA"]:
        print(f"{name}: layer  rel|Δ|/|h|  PR   E@1  E@16  E@64  E@256  mean%  ac1   ac8   innov")
        for l in sorted({1, L // 4, L // 2, 3 * L // 4, L - 2, L - 1}):
            r = A[name][l]; e = r["energy_heldout"]; ac = r["autocorr_centered"]
            print(f"   L{l:<3} {r['rel_norm']:.3f}  {r['PR']:6.1f} {e['1']:.2f} {e['16']:.2f} {e['64']:.2f} {e['256']:.2f}"
                  f"  {r['mean_share']:.2f}  {ac.get('1', float('nan')):.2f}  {ac.get('8', float('nan')):.2f}  {r['innovation']:.2f}")
    print("linpred R²(top64 coef | 当前 token base 残差):", {k: round(v, 3) for k, v in A["linpred"].items()})
    for sc in ["short", "full"]:
        R = I[sc]; none = R["none"]["kl"]
        print(f"注入[{sc}] KL (恢复率 = 1-KL/KL_none)   none={none:.3f}")
        print("   set      " + "  ".join(f"{c:>12}" for c in ["mean", "4", "16", "64", "256", "full"]))
        for s in ["mid", "three", "every4", "all"]:
            row = []
            for c in ["mean", "4", "16", "64", "256", "full"]:
                v = R[f"{s}/{c}"]["kl"]; row.append(f"{v:6.3f}({1 - v / none:+.0%})")
            print(f"   {s:<8} " + "  ".join(f"{x:>12}" for x in row))
        pr = R["three/64"]
        print(f"   three/64 probe={pr['kl_probe']:.3f} nonprobe={pr['kl_nonprobe']:.3f} top1={pr['top1']:.3f}")
