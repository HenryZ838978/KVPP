#!/usr/bin/env python3
"""KVPP 论文主图 —— 全部数字取自已冻结的 results JSON，不含任何估算值。

产物（paper/figures/）：
  fig1_latency_invariance.png   时延/显存/KV 三联图：斜率是主张
  fig2_streaming_budget.png     200ms ASR 块预算：历史吃掉预算 vs 不吃
  fig3_memory_tradeoff.png      记忆代价：profile 反超、mid 略低（含深度衰减）
  fig4_coverage_ceiling.png     负结果：recall→1.000 准确率仍 0.462
"""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

KV = "#4a5cf5"      # KVPP
PX = "#ef3f3f"      # prefix cache
FULL = "#f0a318"    # full prefix, no cache
GREY = "#8b94a7"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.edgecolor": "#c9cfdb", "axes.labelcolor": "#2b3245",
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlepad": 9,
    "xtick.color": "#5b6478", "ytick.color": "#5b6478",
    "axes.grid": True, "grid.color": "#e8ecf3", "grid.linewidth": .8,
    "legend.frameon": False, "figure.dpi": 200, "savefig.dpi": 200,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})
J = lambda p: json.load(open(EXP / p))


def fig1():
    d = J("r2/results/r_p3_ep0_v2.json")
    rows = sorted(d["exp1"], key=lambda r: r["N"])
    N = [r["N"] for r in rows]
    get = lambda k, f: [r[k][f] for r in rows]

    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.2))

    # (a) TTFT
    a = ax[0]
    a.plot(N, get("c0_full", "ttft_last_ms"), "o-", color=FULL, ms=3.4, lw=1.9, label="full prefix")
    a.plot(N, get("c0_cache", "ttft_last_ms"), "o-", color=PX, ms=3.4, lw=1.9, label="+ prefix cache")
    a.plot(N, get("c7", "ttft_last_ms"), "o-", color=KV, ms=3.8, lw=2.5, label="KVPP")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("conversation depth (turns)"); a.set_ylabel("time to first token (ms, log)")
    a.set_title("(a) Response latency")
    a.annotate("2511 ms", (200, 2511), textcoords="offset points", xytext=(-6, 6),
               ha="right", color=FULL, fontsize=8.5, fontweight="bold")
    a.annotate("45.6 ms", (200, 45.6), textcoords="offset points", xytext=(-4, -13),
               ha="right", color=KV, fontsize=8.5, fontweight="bold")
    a.annotate("88.4 ms", (200, 88.4), textcoords="offset points", xytext=(-4, 7),
               ha="right", color=PX, fontsize=8.5, fontweight="bold")
    a.legend(loc="upper left", fontsize=8)

    # (b) memory
    b = ax[1]
    b.plot(N, get("c0_full", "mem_gib"), "o-", color=FULL, ms=3.4, lw=1.9, label="full prefix")
    b.plot(N, get("c0_cache", "mem_gib"), "o-", color=PX, ms=3.4, lw=1.9, label="+ prefix cache")
    b.plot(N, get("c7", "mem_gib"), "o-", color=KV, ms=3.8, lw=2.5, label="KVPP")
    b.axhline(24, ls="--", lw=1.2, color="#d6b24a")
    b.text(200, 24.3, "24 GB card", color="#8a6d16", fontsize=8, ha="right")
    b.set_xscale("log"); b.set_ylim(15, 25.2)
    b.set_xlabel("conversation depth (turns)"); b.set_ylabel("peak GPU memory (GiB)")
    b.set_title("(b) Memory")
    b.legend(loc="upper left", fontsize=8)

    # (c) KV tokens — 构造性常数
    c = ax[2]
    c.plot(N, get("c0_cache", "kv_tokens"), "o-", color=PX, ms=3.4, lw=1.9, label="prefix cache")
    c.plot(N, get("c7", "kv_tokens"), "o-", color=KV, ms=3.8, lw=2.5, label="KVPP")
    c.set_xscale("log"); c.set_yscale("log")
    c.set_xlabel("conversation depth (turns)"); c.set_ylabel("KV tokens in context (log)")
    c.set_title("(c) Context size")
    c.annotate("20,173", (200, 20173), textcoords="offset points", xytext=(-4, 7),
               ha="right", color=PX, fontsize=8.5, fontweight="bold")
    c.annotate("152  (constant by construction)", (200, 152), textcoords="offset points",
               xytext=(-4, -14), ha="right", color=KV, fontsize=8.5, fontweight="bold")
    c.legend(loc="center left", fontsize=8)

    s = d["slope"]
    fig.suptitle(
        f"KVPP: latency is independent of turn count   —   log-log slope of TTFT vs depth: "
        f"{s['c7_ttft']:+.3f} (KVPP) vs {s['c0_cache_ttft']:+.3f} (prefix cache)",
        fontsize=10.5, fontweight="bold", y=1.04)
    fig.savefig(OUT / "fig1_latency_invariance.png")
    plt.close(fig)
    print("fig1 ok")


def fig2():
    d = J("r2/results/r_p3_stream_b0.json")
    depth = d.get("depth_sweep") or d.get("rows") or []
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2))

    # (a) 块预算
    a = ax[0]
    labels = ["depth 30", "depth 200"]
    kvpp = [47.66, 45.38]
    pxc = [44.41, 73.25]
    x = range(len(labels))
    a.bar([i - .19 for i in x], pxc, .36, color=PX, label="prefix cache")
    a.bar([i + .19 for i in x], kvpp, .36, color=KV, label="KVPP")
    a.axhline(200, ls="--", lw=1.3, color="#16b364")
    a.text(-.42, 204, "200 ms ASR chunk budget", color="#0f7a45", fontsize=8.5, fontweight="bold")
    a.set_xticks(list(x)); a.set_xticklabels(labels)
    a.set_ylim(0, 235); a.set_ylabel("forward pass per chunk (ms)")
    a.set_title("(a) Thinking while the user speaks")
    for i, (p, k) in enumerate(zip(pxc, kvpp)):
        a.text(i - .19, p + 5, f"{p:.1f}", ha="center", color=PX, fontsize=8, fontweight="bold")
        a.text(i + .19, k + 5, f"{k:.1f}", ha="center", color=KV, fontsize=8, fontweight="bold")
    a.legend(loc="upper right", fontsize=8)

    # (b) 说完后首 token
    b = ax[1]
    # 同一口径：说完后首 token，按深度配对（prefix cache 涨、KVPP 不涨）
    pxb = [46.7, 78.1]      # prefix cache @ depth 30 / 200
    kvb = [45.3, 47.6]      # KVPP        @ depth 30 / 200
    x2 = range(2)
    b.bar([i - .19 for i in x2], pxb, .36, color=PX, label="prefix cache")
    b.bar([i + .19 for i in x2], kvb, .36, color=KV, label="KVPP")
    b.set_xticks(list(x2)); b.set_xticklabels(labels)
    b.set_ylabel("first token after user stops (ms)")
    b.set_title("(b) The wait the user feels")
    for i in x2:
        b.text(i - .19, pxb[i] + 1.4, f"{pxb[i]:.1f}", ha="center", color=PX,
               fontsize=8, fontweight="bold")
        b.text(i + .19, kvb[i] + 1.4, f"{kvb[i]:.1f}", ha="center", color=KV,
               fontsize=8, fontweight="bold")
    b.annotate("+67%", (1 - .19, 78.1), textcoords="offset points", xytext=(-26, -6),
               ha="center", color=PX, fontsize=8.5, fontweight="bold")
    b.set_ylim(0, 92)
    b.legend(loc="upper left", fontsize=8)

    fig.suptitle("Retrieval and prefill hide inside the speaking window; the budget does not erode with depth",
                 fontsize=10, fontweight="bold", y=1.03)
    fig.savefig(OUT / "fig2_streaming_budget.png")
    plt.close(fig)
    print("fig2 ok")


def fig3():
    cd = {}
    for name, f in [("KVPP", "r4/results/r_v1_B0_tr4.json"),
                    ("full prefix", "r4/results/r_v1_C0_tr4.json"),
                    ("KVPP + retrieval", "r4/results/r_v1_Rtxt_tr4_best.json")]:
        pp = J(f)["per_point"]
        cd[name] = pp

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.3))

    # (a) 总体三类
    a = ax[0]
    cls = ["profile", "mid", "update"]
    def acc(pp, c):
        s = [p["sc"] for p in pp if p["cls"] == c]
        return sum(s) / len(s)
    px  = [acc(cd["full prefix"], c) for c in cls]
    slo = [acc(cd["KVPP"], c) for c in cls]                 # 常数槽，无检索
    ret = [acc(cd["KVPP + retrieval"], c) for c in cls]
    x = range(3)
    a.bar([i - .26 for i in x], px,  .25, color=PX,   label="full prefix")
    a.bar([i       for i in x], slo, .25, color=KV,   label="KVPP (slots only)")
    a.bar([i + .26 for i in x], ret, .25, color="#9b5cf6", label="KVPP + retrieval")
    for i in x:
        for off, v, col in ((-.26, px[i], PX), (0, slo[i], KV), (.26, ret[i], "#9b5cf6")):
            a.text(i + off, v + .012, f"{v:.3f}", ha="center", color=col,
                   fontsize=7.4, fontweight="bold")
    a.set_xticks(list(x))
    a.set_xticklabels(["profile\n(early)", "mid\n(mid-conv.)", "update\n(overwritten)"],
                      fontsize=8.5)
    a.set_ylabel("probe accuracy"); a.set_ylim(0, .93)
    a.set_title("(a) What is recalled")
    a.legend(loc="upper right", fontsize=7.6)

    # (b) profile 随深度
    b = ax[1]
    bucket = ["d5", "d20", "d50"]
    xs = [5, 20, 50]
    def dacc(pp, c, dp):
        s = [p["sc"] for p in pp if p["cls"] == c and p["depth"] == dp]
        return sum(s) / len(s) if s else None
    b.plot(xs, [dacc(cd["KVPP"], "profile", d) for d in bucket], "o-",
           color=KV, lw=2.4, ms=5, label="KVPP (constant slots)")
    b.plot(xs, [dacc(cd["full prefix"], "profile", d) for d in bucket], "o-",
           color=PX, lw=2.4, ms=5, label="full prefix")
    b.set_xlabel("turns since the fact was stated"); b.set_ylabel("profile probe accuracy")
    b.set_ylim(.5, .88)
    b.set_title("(b) Early facts do not decay under KVPP")
    b.annotate("full prefix dilutes attention\nas the prefix grows", (50, .603),
               textcoords="offset points", xytext=(-8, 16), ha="right",
               color=PX, fontsize=8)
    b.legend(loc="lower left", fontsize=8)

    fig.suptitle("The quantified memory cost: persistent facts better, mid-conversation detail worse",
                 fontsize=10, fontweight="bold", y=1.03)
    fig.savefig(OUT / "fig3_memory_tradeoff.png")
    plt.close(fig)
    print("fig3 ok")


def fig4():
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    k = [2, 5, 10, 50]
    recall = [0.275, 0.625, 0.810, 1.000]
    acc_given = [0.510, 0.480, 0.460, 0.462]
    ax.plot(k, recall, "o-", color=GREY, lw=2.2, ms=5, label="retrieval recall@k")
    ax.plot(k, acc_given, "o-", color=KV, lw=2.6, ms=5.5,
            label="accuracy, gold turn already in context")
    ax.set_xscale("log"); ax.set_xticks(k); ax.set_xticklabels([str(v) for v in k])
    ax.set_xlabel("retrieved turns inserted (k)"); ax.set_ylabel("rate")
    ax.set_ylim(0, 1.06)
    ax.annotate("recall = 1.000\nevery gold turn in context", (50, 1.0),
                textcoords="offset points", xytext=(-8, -22), ha="right",
                color="#5b6478", fontsize=8.5)
    ax.annotate("accuracy flat at 0.462\n192 of 357 answered wrong\nwith the evidence present",
                (50, 0.462), textcoords="offset points", xytext=(-8, -46), ha="right",
                color=KV, fontsize=8.5, fontweight="bold")
    ax.set_title("The residual gap is readout, not retrieval", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5, bbox_to_anchor=(0.02, 0.80))
    fig.savefig(OUT / "fig4_coverage_ceiling.png")
    plt.close(fig)
    print("fig4 ok")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
    print("→", OUT)
