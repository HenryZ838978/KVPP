"""P5 图（GOAL_R5 §6.4）：partial / critpath 首 token 时延 + 说话期占用（B 档讨论）。
数据: r5/results/r_p5_r5.json（Rtxt/Rsum v2 lim80，五深档）  输出: r5/figures/p5_latency.png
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
# Okabe-Ito（CVD 安全科研标准色）；色随条件固定，协议用分面区分
C_RTXT, C_RSUM, C_REF = "#0072B2", "#D55E00", "#555555"

d = json.load(open(f"{ROOT}/r5/results/r_p5_r5.json"))
rows = {r["tag"]: r for r in d["rows"]}
get = lambda cond, f, tag: rows[tag]["conds"][cond][f]

fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8))

# 左：partial（A 档正式口径）+ C0-cache 参照 + 78ms 线
ax = axes[0]
for cond, c, lab, mk in (("Rtxt", C_RTXT, "R-txt k=5", "o"), ("Rsum", C_RSUM, "R-sum v2/lim80", "s")):
    ax.plot(DEPS, [get(cond, "partial_ttft_ms", t) for t in TAGS],
            color=c, lw=2, marker=mk, ms=5, label=lab)
ref = [rows[f"c0cache_{t}"]["ttft_mean_ms"] for t in TAGS]
ax.plot(DEPS, ref, color=C_REF, lw=1.6, ls="--", marker="^", ms=4, label="C0-cache 参照")
ax.axhline(78, color="#999999", lw=1.2, ls=":")
ax.text(196, 84, "78ms 判据线", ha="right", fontsize=8, color="#777777")
ax.set_title("A 档 · partial 尾窗（正式判分）", fontsize=10)
ax.set_ylabel("首 token 时延（ms）")
ax.legend(frameon=False, fontsize=8, loc="upper left")

# 中：critpath（对数轴——Rsum 的压缩前向比 Rtxt 检索高一个量级）
ax = axes[1]
for cond, c, lab, mk in (("Rtxt", C_RTXT, "R-txt k=5", "o"), ("Rsum", C_RSUM, "R-sum（含压缩）", "s")):
    ys = [get(cond, "critpath_ttft_ms", t) for t in TAGS]
    ax.plot(DEPS, ys, color=c, lw=2, marker=mk, ms=5, label=lab)
    ax.annotate(f"{ys[-1]:.0f}", (199, ys[-1]), xytext=(4, -2),
                textcoords="offset points", fontsize=8, color=c)
ax.set_yscale("log")
ax.set_title("B 档讨论前置 · critpath（压缩在关键路径）", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="center left")

# 右：说话期占用（B 档，仅讨论）：压缩耗时 vs 说话期预算
ax = axes[2]
comp = [get("Rsum", "comp_speech_ms", t) for t in TAGS]
bud = [get("Rsum", "speech_budget_ms", t) for t in TAGS]
x = range(len(DEPS))
ax.bar([i - 0.2 for i in x], comp, width=0.4, color=C_RSUM, label="压缩耗时（80 tok 解码）")
ax.bar([i + 0.2 for i in x], bud, width=0.4, color="#56B4E9", label="说话期预算")
for i, (cm, bm) in enumerate(zip(comp, bud)):
    ax.text(i, max(cm, bm) + 90, f"{cm / bm:.1f}×", ha="center", fontsize=8, color=C_RSUM)
ax.set_title("B 档 · 压缩 vs 说话期（仅讨论，不判分）", fontsize=10)
ax.set_ylabel("耗时（ms）")
ax.legend(frameon=False, fontsize=8)
ax.set_xticks(list(x))
ax.set_xticklabels([str(t) for t in DEPS])
ax.set_xlim(-0.7, len(DEPS) - 0.3)

for ax in axes[:2]:
    ax.set_xlabel("对话深度（轮）")
    ax.set_xticks(DEPS)
    ax.grid(True, lw=0.4, alpha=0.35)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[2].grid(True, lw=0.4, alpha=0.35)
for s in ("top", "right"):
    axes[2].spines[s].set_visible(False)
axes[2].set_xlabel("对话深度（轮）")

fig.suptitle("P5 · R-sum 上关键路径后的首 token 时延（val_r4 220 轮拼接对话，v2/lim80）", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.94))
out = f"{ROOT}/r5/figures/p5_latency.png"
fig.savefig(out, dpi=180)
print("saved", out)
