"""judge v2 六对收数（R30-2 第 1 条）：每对报 n、win_rate、95% CI、双向平局占比、一致非平局率。
INCONCLUSIVE 的核心证据是双向平局占比（detail.raw == ['tie','tie']）。仅读最终版（partial=False），
若仍在跑（partial=True）则标注并按已落点计算（预览用，不作正式读数）。"""
import json, sys

R = "/cache/zhangjing/samantha"
PAIRS = ["H0", "C7", "C3p", "C9", "C8", "C3f"]

for p in PAIRS:
    path = f"{R}/r2/results/r_h2_judge_v2_{p}.json"
    try:
        d = json.load(open(path))["results"][f"{p}:C0"]
    except Exception as e:
        print(f"{p}:C0  读取失败 {e}")
        continue
    partial = d.get("partial", None)
    det = d.get("detail")
    line = (f"{p}:C0  n={d['n']}/{d.get('n_total', d['n'])}  wr={d['win_rate_a']:.4f}  "
            f"CI95=[{d['ci95'][0]:.3f},{d['ci95'][1]:.3f}]  partial={partial}")
    if det:
        n = len(det)
        both_tie = sum(1 for r in det if r["raw"] == ["tie", "tie"])
        mixed_tie = sum(1 for r in det if ("tie" in r["raw"]) and r["raw"] != ["tie", "tie"])
        any_tie = both_tie + mixed_tie
        agree = sum(1 for r in det if r["raw"][0] == r["raw"][1] and r["raw"][0] != "tie")
        flip = n - any_tie - agree  # 正反序判决互换（A→B）
        line += (f"  双向平局={both_tie}/{n} ({both_tie/n:.1%})  任一侧平局={any_tie/n:.1%}  "
                 f"一致判非平={agree/n:.1%}  正反翻转={flip/n:.1%}")
    else:
        line += "  (detail 未落盘——partial 段仅汇总，最终版含 detail)"
    print(line)
