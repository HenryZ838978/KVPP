"""H4 · 七判据汇总判定（GOAL_R4 §4 / PREREG_R4 §3，数字全部来自 r4/results/*.json）。

用法: $PY -S r4/code/h4_verdict.py            # 逐条输出判定（过 / FAIL / INCONCLUSIVE）
输入（test_r4 唯一一次读取的产物）:
  r_v1_{B0,C0,RgoldC}_tr4.json / r_v1_Rtxt_tr4_best.json / r_v1_Rmm_tr4_mm.json
  r_p4_r4_k5.json（判据 4） / r_h4_drift.json（判据 5）
配对 CI：按对话重采样 1 万次 seed 0（R3 同法）。
"""
import json
import random

ROOT = "/cache/zhangjing/samantha"
R = lambda p: json.load(open(f"{ROOT}/r4/results/{p}"))
N_BS = 10000


def by_key(rows):
    return {(r["did"], r["turn"], r["q"]): r for r in rows}


def paired(rows_r, rows_b, cls="mid"):
    kb = by_key(rows_b)
    out = []
    for r in rows_r:
        if r["cls"] != cls:
            continue
        b = kb.get((r["did"], r["turn"], r["q"]))
        if b is not None:
            out.append((r["did"], r["sc"] - b["sc"]))
    return out


def boot_ci(diffs):
    dids = sorted({d for d, _ in diffs})
    by = {d: [v for dd, v in diffs if dd == d] for d in dids}
    rng = random.Random(0)
    means = []
    for _ in range(N_BS):
        sel = [rng.choice(dids) for _ in dids]
        means.append(sum(v for d in sel for v in by[d]) / sum(len(by[d]) for d in sel))
    means.sort()
    return means[int(0.025 * N_BS)], means[int(0.975 * N_BS)]


def acc(rows, cls):
    v = [r["sc"] for r in rows if r["cls"] == cls]
    return sum(v) / len(v) if v else float("nan")


def crit1_mid(best, c0):
    """判据 1：best mid ≥ C0 mid，且配对差 95% CI 下界 > −2pp。"""
    d = paired(best["per_point"], c0["per_point"], "mid")
    m = sum(v for _, v in d) / len(d)
    lo, hi = boot_ci(d)
    ok = (m >= 0) and (lo > -0.02)
    return dict(point=m, ci=(lo, hi), n=len(d), verdict="PASS" if ok else "FAIL")


def crit3_profile(conds):
    """判据 3：上报条件的 profile ≥ C0（并排报 vs B0）。"""
    out = {}
    c0p = acc(conds["C0"]["per_point"], "profile")
    b0p = acc(conds["B0"]["per_point"], "profile")
    for name, d in conds.items():
        p = acc(d["per_point"], "profile")
        dd = paired(d["per_point"], conds["C0"]["per_point"], "profile")
        m = sum(v for _, v in dd) / len(dd)
        lo, hi = boot_ci(dd)
        out[name] = dict(profile=p, diff_vs_c0=p - c0p, diff_vs_b0=p - b0p,
                         ci_vs_c0=(lo, hi),
                         verdict=("PASS" if p - c0p >= 0 else "FAIL"))
    return out


def crit4_latency(p4):
    """判据 4：深度 200 partial 首 token ≤ 78ms；不随深度增长；显存常数。"""
    rows = {r["tag"]: r for r in p4["rows"]}
    d200 = rows["d199"]["conds"]["Rtxt"]["partial_ttft_ms"]
    parts = [rows[f"d{t}"]["conds"]["Rtxt"]["partial_ttft_ms"] for t in (5, 30, 80, 130, 199)]
    crits = [rows[f"d{t}"]["conds"]["Rtxt"]["critpath_ttft_ms"] for t in (5, 30, 80, 130, 199)]
    mems = [rows[f"d{t}"]["conds"]["Rtxt"]["mem_gib"] for t in (5, 30, 80, 130, 199)]
    # 深度不增长（R3 同法：饱和段 d30→d199 趋势；d5 检索池仅 4 轮未饱和不入趋势）
    slope = (parts[-1] - parts[1]) / (199 - 30)
    ok78 = d200 <= 78.0
    okdepth = (parts[-1] <= parts[1]) and max(parts) <= 78.0
    okmem = max(mems) - min(mems) < 0.5   # B0 形态峰值显存（行间回落基线 17.46 另核 log）
    ref = rows["c0cache_d199"]["ttft_mean_ms"]
    return dict(partial_d200=d200, ref_c0cache_d200=ref, critpath=crits, partial=parts,
                mem_gib=mems, slope_sat_ms_per_turn=slope,
                ok78=ok78, okdepth=okdepth, okmem=okmem, block_budget_ok=p4["block_budget_ok"],
                verdict="PASS" if (ok78 and okdepth and okmem and p4["block_budget_ok"]) else "FAIL")


def crit5_drift(dr):
    """判据 5：循环率 ≤ C0+2pp、think=0、长度同档。"""
    c = dr["conds"]
    loop_ok = c["Rtxt"]["loop_rate"] <= c["C0"]["loop_rate"] + 0.02
    think_ok = c["Rtxt"]["think_hits"] == 0
    ratio = c["Rtxt"]["mean_nchars"] / max(1e-9, c["C0"]["mean_nchars"])
    len_ok = 0.8 <= ratio <= 1.25
    return dict(loop=dict(B0=c["B0"]["loop_rate"], C0=c["C0"]["loop_rate"],
                          Rtxt=c["Rtxt"]["loop_rate"], ok=loop_ok),
                think_hits=dict(C0=c["C0"]["think_hits"], Rtxt=c["Rtxt"]["think_hits"], ok=think_ok),
                nchars=dict(C0=c["C0"]["mean_nchars"], Rtxt=c["Rtxt"]["mean_nchars"],
                            ratio=ratio, ok=len_ok),
                verdict="PASS" if (loop_ok and think_ok and len_ok) else "FAIL")


def crit6_decomp(conds, best):
    """判据 6：direct/implicit 分开；检索/读出拆解（R-goldC 天花板 + recall@k）；R-mm 护栏。"""
    out = {}
    for cls in ("mid", "profile", "update"):
        for n, d in conds.items():
            if "per_point" not in d:
                continue
            for st in ("direct", "implicit"):
                v = [r["sc"] for r in d["per_point"] if r["cls"] == cls and r["style"] == st]
                if v:
                    out.setdefault(f"{cls}/{st}", {})[n] = sum(v) / len(v)
    out["recall_at_k"] = best.get("recall_at_k")
    out["readout_headroom"] = dict(RgoldC_mid=acc(conds["RgoldC"]["per_point"], "mid"),
                                   best_mid=acc(best["per_point"], "mid"))
    return out


def rmm_guard(rmm, b0):
    """判据 6 的 R-mm 护栏：Rmm mid ≤ B0 + 5pp（配对点估计 + CI）。"""
    d = paired(rmm["per_point"], b0["per_point"], "mid")
    m = sum(v for _, v in d) / len(d)
    lo, hi = boot_ci(d)
    return dict(point=m, ci=(lo, hi), n=len(d), verdict="PASS" if m <= 0.05 else "FAIL")


def main():
    conds = {c: R(f"r_v1_{c}_tr4.json") for c in ("B0", "C0", "RgoldC")}
    best = R("r_v1_Rtxt_tr4_best.json")
    rmm = R("r_v1_Rmm_tr4_mm.json")
    conds["Rtxt"] = best
    res = {}
    # 各条件均值总览
    res["summary"] = {n: {c: acc(d["per_point"], c) for c in ("mid", "profile", "update")}
                      for n, d in conds.items()}
    res["summary"]["Rmm"] = {c: acc(rmm["per_point"], c) for c in ("mid", "profile", "update")}
    res["crit1_mid"] = crit1_mid(best, conds["C0"])
    res["crit2_recall"] = dict(recall_at_k=best.get("recall_at_k"),
                               verdict="PASS" if best.get("recall_at_k", 0) >= 0.45 else "FAIL")
    allc = dict(conds); allc["Rmm"] = rmm
    res["crit3_profile"] = crit3_profile(allc)
    p4 = R("r_p4_r4_k5.json")
    res["crit4_latency"] = crit4_latency(p4)
    try:
        res["crit5_drift"] = crit5_drift(R("r_h4_drift.json"))
    except FileNotFoundError:
        res["crit5_drift"] = dict(verdict="PENDING", note="r_h4_drift.json 未生成")
    res["crit6_decomp"] = crit6_decomp(conds, best)
    res["rmm_guard"] = rmm_guard(rmm, conds["B0"])
    res["crit7_update"] = {n: acc(d["per_point"], "update") for n, d in conds.items()}
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    json.dump(res, open(f"{ROOT}/r4/results/r_h4_verdict.json", "w"),
              indent=1, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
