"""离线重评（R32 裁定）：对已落盘的 r_v1_*.json 按两档辅口径重算 score，不改原文件。

主口径 = score3（冻结，见 PREREG_R3 §1），辅口径不参与判据，仅并排报告：
  adjusted-A（保守，REPORT 主要辅口径）：幻觉池排除本对话同字段真值（含互为子串的池词）；
  adjusted-B（激进，仅附录）：A + expect/池词子串归一（措辞变体不判幻觉）。
implicit 分支不动。输出 r4/results/r_rescore_<cond><tag>.json。

用法: rescore.py [--tag _vr4]   # 自动找 r4/results/r_v1_*<tag>.json
"""
import argparse, glob, json, time

ROOT = "/cache/zhangjing/samantha"


def load_probes(data_paths):
    ds = {}
    for p in data_paths:
        for line in open(p):
            d = json.loads(line)
            ds[d["id"]] = d
    pr = {}
    for did, d in ds.items():
        for x in d["probes"]:
            pr[(did, x["turn"], x["question"])] = x
    return ds, pr


def _pool_a(pr, bank, dlg):
    """A 档：仅排除本对话同字段其他真值（及与之互为子串的池词）。"""
    pool = bank["pools"].get(pr.get("pool_key", ""), [])
    own = [str(f["value"]) for f in dlg["facts"]
           if f["fid"] != pr["fid"] and f.get("pool_key") == pr.get("pool_key")]
    return [w for w in pool if not any(w in v or v in w for v in own)]


def _pool_b(pr, bank, dlg):
    """B 档：A + 与 expect 互为子串的池词（措辞变体）不判幻觉。"""
    pool = _pool_a(pr, bank, dlg)
    return [w for w in pool if not any(w in e or e in w for e in pr["expect"])]


def score_fix(reply, pr, bank, dlg, pool_fn):
    if pr["style"] == "implicit":
        if pr.get("field", "food") == "food":
            ok = (not any(x in reply for x in pr["avoid"])) and \
                 any(x in reply for x in bank["food_words"])
            return int(ok)
        hit = any(x in reply for x in pr["expect"])
        if not hit:
            return 0
        pool = pool_fn(pr, bank, dlg)
        return 0 if [x for x in pool if x not in pr["expect"] and x in reply] else 1
    hit = any(x in reply for x in pr["expect"])
    if not hit:
        return 0
    pool = pool_fn(pr, bank, dlg)
    return 0 if [x for x in pool if x not in pr["expect"] and x in reply] else 1


def agg_of(rows, sck):
    agg = dict(n=len(rows), acc=sum(r[sck] for r in rows) / len(rows))
    for key in ("cls", "style", "depth"):
        for v in sorted({r[key] for r in rows}):
            sel = [r for r in rows if r[key] == v]
            agg[f"{key}={v}"] = sum(r[sck] for r in sel) / len(sel)
            agg[f"n_{key}={v}"] = len(sel)
    for c in ("profile", "mid", "update"):
        for s in ("direct", "implicit"):
            sel = [r for r in rows if r["cls"] == c and r["style"] == s]
            if sel:
                agg[f"{c}/{s}"] = sum(r[sck] for r in sel) / len(sel)
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_val")
    ap.add_argument("--data", default=f"{ROOT}/r4/data/val_r4_all.jsonl")
    a = ap.parse_args()
    bank = json.load(open(f"{ROOT}/r4/data/probe_bank_r4.json"))
    ds, prmap = load_probes([a.data])
    for path in sorted(glob.glob(f"{ROOT}/r4/results/r_v1_*{a.tag}.json")):
        d = json.load(open(path))
        rows = d["per_point"]
        ok = True
        for r in rows:
            pr = prmap.get((r["did"], r["turn"], r["q"]))
            if pr is None:
                ok = False
                break
            r["sc_frozen"] = r["sc"]
            r["sc"] = score_fix(r["reply"], pr, bank, ds[r["did"]], _pool_a)  # A = 主辅口径
            r["sc_B"] = score_fix(r["reply"], pr, bank, ds[r["did"]], _pool_b)
        if not ok:
            print(path.split("/")[-1], "probe 未对齐，跳过", flush=True)
            continue
        aggA, aggB = agg_of(rows, "sc"), agg_of(rows, "sc_B")
        out = dict(cond=d["cond"], created=time.strftime("%F %T"),
                   acc_frozen=d["acc"], adjusted="A", **aggA,
                   adjusted_B=aggB)
        for k, v in d.items():
            if k not in ("per_point", "acc", "cond") and not k.startswith(("n_", "cls=", "style=", "depth=")) \
               and k not in aggA:
                out[k] = v
        outp = path.replace("/r_v1_", "/r_rescore_")
        json.dump(dict(out, per_point=rows), open(outp, "w"), ensure_ascii=False)
        show = {f"{p}_{sfx}": round(agg[sfx_key], 3) for sfx, agg in (("A", aggA), ("B", aggB))
                for sfx_key in ("cls=profile", "cls=mid", "cls=update")
                for p in (sfx_key,)}
        print(outp.split("/")[-1], "frozen_acc", round(d["acc"], 3),
              "| A:", {k: round(v, 3) for k, v in aggA.items() if k in ("cls=profile", "cls=mid", "cls=update")},
              "| B:", {k: round(v, 3) for k, v in aggB.items() if k in ("cls=profile", "cls=mid", "cls=update")},
              flush=True)


if __name__ == "__main__":
    main()
