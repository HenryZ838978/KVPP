"""P3 读数图：TTFT / 显存 vs 轮数（两面板，共享 log-x）。数据：results/r_p3_latency_qwen25.json。
配色经 dataviz 校验（CVD ΔE 9.2 pass；aqua 对比度 WARN → 全系直接标注补救）。
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 中文字体（jsdelivr 下载的 Noto CJK，见 PROGRESS 17:20）
import os
_f = os.path.join(os.path.dirname(__file__), "..", "figures", "fonts", "NotoSansCJKsc-Regular.otf")
if os.path.exists(_f):
    font_manager.fontManager.addfont(_f)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=_f).get_name()
for f in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "AR PL UMing CN"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f; break
plt.rcParams["axes.unicode_minus"] = False

r = json.load(open("results/r_p3_latency_qwen25.json"))
Ns = [x["N"] for x in r["exp1"]]
series = [   # 名称, 键, 颜色（固定槽序，色随实体）
    ("C0-full（无 cache，全量 prefill）", "c0_full", "#2a78d6"),
    ("C0-cache（HF prefix cache）",     "c0_cache", "#eb6834"),
    ("C2（base+router+短窗）",          "c2",       "#1baf7a"),
]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
for ax, key, ylab, title in (
    (axes[0], "ttft_last_ms", "该轮 TTFT (ms)", "TTFT 随轮数"),
    (axes[1], "mem_gib",      "峰值显存 (GiB)", "显存随轮数"),
):
    for name, cond, col in series:
        y = [x[cond][key] for x in r["exp1"]]
        ax.plot(Ns, y, "-o", color=col, lw=2, ms=5, label=name)
        ax.annotate(f"{y[-1]:.1f}" if key == "mem_gib" else f"{y[-1]:.0f}",
                    (Ns[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    color=col, fontsize=10, va="center")
    ax.set_xscale("log"); ax.set_xticks(Ns); ax.set_xticklabels(Ns)
    ax.set_xlabel("轮数 N（log）"); ax.set_ylabel(ylab); ax.set_title(title, fontsize=12)
    ax.grid(True, alpha=.25, lw=.5); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[1].set_ylim(14.0, 17.2)
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
axes[1].legend(frameon=False, fontsize=9, loc="upper left")
fig.suptitle("Samantha P3 · Qwen2.5-7B（RTX 4090）：矩阵状态 vs 前缀 cache\n"
             f"实验 2 边说边想：块均 {r['exp2']['block_mean_ms']:.1f}ms（预算 200ms）；"
             f"说完后首 token C2 {r['exp2']['ttft_after_done_c2_ms']:.1f}ms "
             f"vs C0-full {r['exp2']['ttft_after_done_c0_full_ms']:.1f}ms",
             fontsize=11, y=1.06)
fig.tight_layout()
fig.savefig("figures/p3_latency_qwen25.png", dpi=180, bbox_inches="tight")
fig.savefig("figures/p3_latency_qwen25.pdf", bbox_inches="tight")
print("saved figures/p3_latency_qwen25.png/.pdf")
