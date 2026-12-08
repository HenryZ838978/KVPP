"""R2 §6.4 补图：边说边想（数据 r2/results/r_p3_stream_b0.json）。
面板 1：说完后首 token 时延 vs 用户话长度（扫档 5 点 + 固定话语深度点）；
面板 2：每块（5 token ≈ 200ms ASR 块）前向时延 vs 上下文 KV 规模，200ms 预算线。
四条件分类色固定指派（已过 validate_palette：CVD ΔE 22.8+；amber 对白底对比 WARN →
线端直接标注 + 图例双救济，与 p3_fig 同款）；2px 线、8px 点、弱网格。"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/cache/zhangjing/samantha"
res = json.load(open(f"{R}/r2/results/r_p3_stream_b0.json"))
rows = res["rows"]
sweep = [r for r in rows if r["tag"].startswith("L")]
d30 = next(r for r in rows if r["tag"] == "r1_port_d30")
d200 = next(r for r in rows if r["tag"] == "depth200")

COL = {"b0": "#eda100", "c0_cache": "#eb6834", "c0_cache_stream": "#7a5fb5", "c0_full": "#2a78d6"}
NAME = {"b0": "B0 stream (ours)", "c0_cache": "C0-cache (prefill at done)",
        "c0_cache_stream": "C0-cache stream", "c0_full": "C0-full"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), dpi=150)
INK, MUT = "#1a1a19", "#6b6a63"
BUDGET = res["block_budget_ms"]

# ---- 面板 1：说完后首 token vs 用户话 token 数 ----
for key in ["c0_full", "c0_cache", "c0_cache_stream", "b0"]:
    rs = [r for r in sweep if "oom" not in r[key]]
    x = [r[key]["user_tokens"] for r in rs]
    y = [r[key]["ttft_after_done_ms"] for r in rs]
    ax1.plot(x, y, "-o", color=COL[key], lw=2, ms=5, label=NAME[key],
             zorder=3 if key == "b0" else 2)
    ax1.annotate(NAME[key], (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                 color=INK, fontsize=8.5, va="center")
# 固定话语深度点（同一用户话，深度 30 / 200 的拼接对话）——开口标记，不连线
for r, lab in ((d30, "depth 30"), (d200, "depth 200")):
    ax1.plot(r["b0"]["user_tokens"], r["c0_full"]["ttft_after_done_ms"], "o",
             mfc="none", mec=COL["c0_full"], ms=8, mew=1.6)
    ax1.plot(r["b0"]["user_tokens"], r["c0_cache"]["ttft_after_done_ms"], "s",
             mfc="none", mec=COL["c0_cache"], ms=7, mew=1.6)
    ax1.annotate(f"{lab}: C0-full {r['c0_full']['ttft_after_done_ms']:.0f}ms",
                 (r["b0"]["user_tokens"], r["c0_full"]["ttft_after_done_ms"]),
                 xytext=(6, 4), textcoords="offset points", color=COL["c0_full"], fontsize=8)
ax1.set_xscale("log"); ax1.set_yscale("log")
ax1.set_xlabel("user utterance length (tokens)")
ax1.set_ylabel("first token after speech end (ms)")

# ---- 面板 2：每块前向时延 vs 上下文 KV 规模（可流式的两条件）----
for key in ["c0_cache_stream", "b0"]:
    xs = [r[key]["kv_tokens"] for r in rows if "block_mean_ms" in r[key]]
    ys = [r[key]["block_mean_ms"] for r in rows if "block_mean_ms" in r[key]]
    ax2.plot(xs, ys, "o", color=COL[key], ms=6, label=NAME[key], zorder=3)
    for x, y in zip(xs, ys):
        ax2.annotate(f"{y:.0f}", (x, y), xytext=(0, 6), textcoords="offset points",
                     color=MUT, fontsize=7.5, ha="center")
ax2.axhline(BUDGET, ls="--", lw=1.2, color="#b3352c")
ax2.annotate(f"ASR block budget {BUDGET:.0f} ms", (0.03, 0.93), xycoords="axes fraction",
            color="#b3352c", fontsize=8.5)
ax2.set_xscale("log")
ax2.set_xlabel("context KV tokens (B0: M slots + window; C0-cache: full history)")
ax2.set_ylabel("per-block forward time (ms, mean)")
ax2.annotate("B0: ctx constant (M+window+blocks)\nC0-cache: ctx = full history, grows with N",
             (0.03, 0.72), xycoords="axes fraction", color=MUT, fontsize=8)

for ax, t in ((ax1, "TTFT after speech end vs utterance length (log-log)"),
              (ax2, "Streaming cost per 5-token block vs context size (log-x)")):
    ax.set_title(t, color=INK, fontsize=10.5)
    ax.grid(True, which="major", lw=0.4, color="#d9d8d0", zorder=0)
    ax.tick_params(colors=MUT, labelsize=8.5)
    for s in ax.spines.values():
        s.set_color("#d9d8d0")
ax1.legend(fontsize=8, frameon=False, loc="center left")
ax2.legend(fontsize=8, frameon=False, loc="lower right")
fig.suptitle("R2 P3' think-while-speaking: B0 streams user speech in 200ms blocks; "
             "first token after speech end", color=INK, fontsize=11, y=1.00)
fig.tight_layout(rect=(0, 0, 1, 0.96))
for ext in ("png", "pdf"):
    fig.savefig(f"{R}/r2/figures/p3_stream_r2.{ext}", bbox_inches="tight", facecolor="white")
print("written", f"{R}/r2/figures/p3_stream_r2.png/.pdf")
