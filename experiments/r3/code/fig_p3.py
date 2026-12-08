"""P3″ 图（GOAL §6.4：有图有 json）：critpath vs partial 首 token 时延，2 条件 × 2 深度 + 78ms 判据线。"""
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
font_manager.fontManager.addfont("/cache/zhangjing/samantha/r3/figures/NotoSansSC-Regular.ttf")
matplotlib.rcParams["font.family"] = "Noto Sans SC"
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

r = json.load(open("/cache/zhangjing/samantha/r3/results/r_p3_r3.json"))
C0_CACHE_MS = 78.0   # R2 同卡实测（GOAL_R3 §5.4 判据线）

conds = [("Rtxt", "R-txt（主推）"), ("Rrep", "R-rep（对照）")]
groups = []   # (label, crit, partial)
for c, cl in conds:
    for row in r["rows"]:
        rr = row["conds"].get(c)
        if rr is None:
            continue
        crit = rr.get("critpath_ttft_ms", rr.get("rrep_critpath_ms"))
        part = rr.get("partial_ttft_ms", rr.get("rrep_partial_ms"))
        groups.append((f"{cl}\n{row['tag'].replace('r1_port_d30', 'd30').replace('depth200', 'd200')}",
                       crit, part))

labels = [g[0] for g in groups]
crit = [g[1] for g in groups]
part = [g[2] for g in groups]

# 调色板（dataviz 校验通过：蓝/橙，CVD ΔE 24.7）
BLUE, ORANGE = "#2a78d6", "#eb6834"
TXT, SUB = "#0b0b0b", "#52514e"
SURF = "#fcfcfb"

fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
fig.patch.set_facecolor(SURF)
ax.set_facecolor(SURF)
x = range(len(groups))
w = 0.36
b1 = ax.bar([i - w / 2 for i in x], crit, w, color=BLUE, label="检索在关键路径",
            zorder=3, edgecolor=SURF, linewidth=1)
b2 = ax.bar([i + w / 2 for i in x], part, w, color=ORANGE, label="partial ASR 提前检索",
            zorder=3, edgecolor=SURF, linewidth=1)
ax.axhline(C0_CACHE_MS, color=SUB, lw=1.4, ls=(0, (5, 4)), zorder=2)
ax.text(len(groups) - 0.45, C0_CACHE_MS + 6, "C0-cache 78ms（判据线）",
        ha="right", fontsize=9, color=SUB)

for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 5,
                f"{b.get_height():.0f}", ha="center", fontsize=9, color=TXT)

ax.set_xticks(list(x))
ax.set_xticklabels(labels, fontsize=9.5, color=TXT)
ax.set_ylabel("说完后首 token 时延（ms）", fontsize=10, color=TXT)
ax.set_ylim(0, max(crit) * 1.16)
ax.tick_params(colors=SUB)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(SUB)
ax.grid(axis="y", color="#e7e6e2", lw=0.7, zorder=0)
ax.legend(frameon=False, fontsize=9.5, loc="upper left")
ax.set_title("P3″：检索放关键路径 vs 边说边检索（深度 200 也 < 78ms）",
             fontsize=11, color=TXT, pad=10)
fig.tight_layout()
fig.savefig("/cache/zhangjing/samantha/r3/figures/p3_latency.png", facecolor=SURF)
print("saved r3/figures/p3_latency.png")
