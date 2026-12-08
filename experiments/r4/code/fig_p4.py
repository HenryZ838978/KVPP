"""P4 图（GOAL_R4 §7.4）：partial/critpath 首 token 时延 vs 对话深度 + C0-cache 参照。
数据: r4/results/r_p4_r4_{k5,k10}.json  输出: r4/figures/p4_latency.png
"""
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
font_manager.fontManager.addfont("/cache/zhangjing/samantha/r3/figures/NotoSansSC-Regular.ttf")
matplotlib.rcParams["font.family"] = "Noto Sans SC"
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

ROOT = "/cache/zhangjing/samantha"
DEPS = [5, 30, 80, 130, 199]
TAGS = [f"d{t}" for t in DEPS]
# Okabe-Ito（CVD 安全科研标准色）；色随条件（k5/k10）固定，协议用分面区分
C_K5, C_K10, C_REF = "#0072B2", "#D55E00", "#555555"

d5 = json.load(open(f"{ROOT}/r4/results/r_p4_r4_k5.json"))
d10 = json.load(open(f"{ROOT}/r4/results/r_p4_r4_k10.json"))
rows = {id(j): {r["tag"]: r for r in j["rows"]} for j in (d5, d10)}
get = lambda j, f, tag: rows[id(j)][tag]["conds"]["Rtxt"][f]

fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)

for ax, f, title in ((axes[0], "partial_ttft_ms", "partial（说话期提前检索）"),
                     (axes[1], "critpath_ttft_ms", "critpath（检索在关键路径）")):
    for j, c, lab, mk in ((d5, C_K5, "R-txt k=5", "o"), (d10, C_K10, "R-txt k=10", "s")):
        ys = [get(j, f, t) for t in TAGS]
        ax.plot(DEPS, ys, color=c, lw=2, marker=mk, ms=5, label=lab)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("对话深度（轮）")
    ax.grid(True, lw=0.4, alpha=0.35)
    ax.set_xticks(DEPS)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

# 左图加参照：C0-cache（同次实测）与 78ms 固定线
ref = [next(r for r in d5["rows"] if r["tag"] == f"c0cache_{t}")["ttft_mean_ms"] for t in TAGS]
axes[0].plot(DEPS, ref, color=C_REF, lw=1.6, ls="--", marker="^", ms=4, label="C0-cache 参照")
axes[0].axhline(78, color="#999999", lw=1.2, ls=":")
axes[0].text(196, 84, "78ms 判据线", ha="right", fontsize=8, color="#777777")
axes[0].set_ylabel("首 token 时延（ms）")
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
# 直接标注末端值（k5/k10 的 d199）
for f, ax, c in (("partial_ttft_ms", axes[0], C_K5), ("partial_ttft_ms", axes[0], C_K10),
                 ("critpath_ttft_ms", axes[1], C_K5), ("critpath_ttft_ms", axes[1], C_K10)):
    j = d5 if c == C_K5 else d10
    ax.annotate(f"{get(j, f, 'd199'):.0f}", (199, get(j, f, "d199")),
                xytext=(4, -2), textcoords="offset points", fontsize=8, color=c)
axes[0].annotate(f"{ref[-1]:.0f}", (199, ref[-1]), xytext=(-14, -12),
                  textcoords="offset points", fontsize=8, color=C_REF)

fig.suptitle("P4 · 检索上关键路径后的首 token 时延（val_r4 220 轮拼接对话）", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.94))
out = f"{ROOT}/r4/figures/p4_latency.png"
fig.savefig(out, dpi=180)
print("saved", out)
