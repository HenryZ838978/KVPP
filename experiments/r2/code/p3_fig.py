"""R2 §6.4 补图：P3′ TTFT / 显存 vs 轮数（数据 r2/results/r_p3_ep0_v2.json，C7 结构干净测量版）。
两测度拆两个面板（不共轴）；四条件分类色固定指派（slot1-4，已过 CVD 校验）；
线端直接标注 + 图例双救济（黄/水绿对白底对比 WARN）；2px 线、8px 点、弱网格。"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/cache/zhangjing/samantha"
rows = json.load(open(f"{R}/r2/results/r_p3_ep0_v2.json"))["exp1"]
rows.sort(key=lambda r: r["N"])

COL = {"c0_full": "#2a78d6", "c0_cache": "#eb6834", "c9": "#1baf7a", "c7": "#eda100"}
NAME = {"c0_full": "C0-full", "c0_cache": "C0-cache", "c9": "C9", "c7": "C7 (ours)"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)
INK, MUT = "#1a1a19", "#6b6a63"

for key in ["c0_full", "c0_cache", "c9", "c7"]:
    rs = [r for r in rows if "oom" not in r[key] and "ttft_last_ms" in r[key]]
    x = [r["N"] for r in rs]
    ax1.plot(x, [r[key]["ttft_last_ms"] for r in rs], "-o", color=COL[key],
             lw=2, ms=4.5, label=NAME[key], zorder=3 if key == "c7" else 2)
    rs2 = [r for r in rows if "oom" not in r[key] and "mem_gib" in r[key]]
    ax2.plot([r["N"] for r in rs2], [r[key]["mem_gib"] for r in rs2], "-o", color=COL[key],
             lw=2, ms=4.5, zorder=3 if key == "c7" else 2)
    # 线端直接标注（对比 WARN 的救济）；右面板 C9/C7 近重合 → 上下错开
    ax1.annotate(NAME[key], (x[-1], rs[-1][key]["ttft_last_ms"]), xytext=(4, 0),
                 textcoords="offset points", color=INK, fontsize=8.5, va="center")
    dy, va = ((5, "bottom") if key == "c9" else (-5, "top") if key == "c7" else (0, "center"))
    ax2.annotate(NAME[key], (rs2[-1]["N"], rs2[-1][key]["mem_gib"]), xytext=(4, dy),
                 textcoords="offset points", color=INK, fontsize=8.5, va=va)

# C0-full N=200 OOM 标注（它在 N=100 后断线）
ax1.annotate("OOM @N=200", (100, 1306), xytext=(-6, 10), textcoords="offset points",
             color="#2a78d6", fontsize=8, ha="right")
ax1.set_xscale("log"); ax1.set_yscale("log")
ax2.set_xscale("log")
ax1.set_xlabel("turns N"); ax1.set_ylabel("TTFT, last turn (ms, log)")
ax2.set_xlabel("turns N"); ax2.set_ylabel("peak GPU memory (GiB)")
ax1.set_title("TTFT vs turns (log-log)", color=INK, fontsize=10.5)
ax2.set_title("Memory vs turns (log-x)", color=INK, fontsize=10.5)
for ax in (ax1, ax2):
    ax.grid(True, which="major", lw=0.4, color="#d9d8d0", zorder=0)
    ax.tick_params(colors=MUT, labelsize=8.5)
    for s in ax.spines.values():
        s.set_color("#d9d8d0")
ax2.set_ylim(15.0, 20.5)
ax1.legend(fontsize=8, frameon=False, loc="upper left")
fig.suptitle("R2 P3': constant-KV slots (C7) vs full prefix / prefix-cache / sliding window",
             color=INK, fontsize=11, y=1.00)
fig.tight_layout(rect=(0, 0, 1, 0.96))
for ext in ("png", "pdf"):
    fig.savefig(f"{R}/r2/figures/p3_r2.{ext}", bbox_inches="tight", facecolor="white")
print("written", f"{R}/r2/figures/p3_r2.png/.pdf")
