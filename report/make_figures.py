"""
Figures of the report, from results/*.json (run from the repository root; needs matplotlib):
python report/make_figures.py
"""
import json

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

INK, MUTED, GRID, AXIS, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 7.5, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
                     "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42})


def summary(run):
    return json.load(open(f"results/{run}.json"))["summary"]


def score(run):
    return 100 * summary(run)["final_score"]


def clean(ax):
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)


def stages():
    """Accuracy per subset at four stages of the project."""
    runs = [("Web only", "abl_web"), ("+ math and code", "abl_raw"), ("+ new SFT data", "abl_raw_sft_tiny_meta_nochat"),
            ("Submitted", "final_sft_meta1")]
    subsets = [("arithmetic", "math/arithmetic"), ("gsm8k_easy", "math/gsm8k_easy"),
               ("python_math", "code/python_math"), ("mbpp_easy", "code/mbpp_easy")]
    fig, axes = plt.subplots(2, 2, figsize=(3.45, 2.35), sharex=True, sharey=True)
    for ax, (title, key) in zip(axes.flat, subsets):
        values = [100 * summary(r)["subsets"][key]["accuracy"] for _, r in runs]
        ax.barh(range(4), values, height=0.58, color=BLUE)
        for y, v in enumerate(values):
            ax.text(v + 1.5, y, f"{v:.1f}", va="center", fontsize=7)
        ax.set_title(title, fontsize=7.5, loc="left", pad=3)
        ax.set_yticks(range(4), [name for name, _ in runs])
        ax.set_xlim(0, 75)
        ax.set_xticks([0, 25, 50, 75])
        ax.xaxis.grid(True, color=GRID, linewidth=0.5)
        ax.set_ylim(3.6, -0.6)
        clean(ax)
    for ax in axes[1]:
        ax.set_xlabel("Accuracy (%)", labelpad=2)
    fig.tight_layout(pad=0.2, w_pad=0.9, h_pad=0.7)
    fig.savefig("report/fig_stages.pdf")


def recipes():
    """Every SFT and RL run on the final pretrained model."""
    # 20.77 and 24.61: runs of runs/experiment.sh whose result files were replaced by its later runs
    rows = [("TinyGSM + SmolTalk", [20.77]),
            ("TinyGSM", [score("final_sft_tiny_nochat")]),
            ("TinyGSM + half MetaMathQA", [score("final_sft_tiny_meta_nochat"), 24.61]),
            ("TinyGSM + MetaMathQA", [score("final_sft_meta1"), score("final_sft_meta1_r2"), score("final")]),
            ("Every source twice", [score("final_sft_x2"), score("final_sft_x2_r2")]),
            ("Third run + RL, 20M tokens", [score("final_rl_small")]),
            ("Third run + RL, 60M tokens", [score("final_rl_large")])]
    fig, ax = plt.subplots(figsize=(3.45, 1.95))
    for y, (_, values) in enumerate(rows):
        if len(values) > 1:
            mean = sum(values) / len(values)
            ax.plot([mean, mean], [y - 0.32, y + 0.32], color=MUTED, linewidth=1.2, zorder=2)
        ax.scatter(values, [y] * len(values), s=26, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
    ax.scatter([score("final_sft_meta1")], [3], s=30, color=ORANGE, marker="D", edgecolor="white", linewidth=0.8, zorder=4)
    ax.axhline(4.5, color=AXIS, linewidth=0.6)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=BLUE, markersize=4.5, label="one run"),
               plt.Line2D([], [], marker="|", linestyle="", color=MUTED, markersize=8, markeredgewidth=1.2, label="mean"),
               plt.Line2D([], [], marker="D", linestyle="", color=ORANGE, markersize=4.5, label="submitted")]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=7, handletextpad=0.1, columnspacing=0.9,
               borderpad=0, bbox_to_anchor=(0.995, 1.0))
    ax.set_yticks(range(len(rows)), [name for name, _ in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(19.5, 31.5)
    ax.set_xticks(range(20, 32, 2))
    ax.set_xlabel("Validation score", labelpad=2)
    ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    clean(ax)
    fig.tight_layout(pad=0.2, rect=(0, 0, 1, 0.93))
    fig.savefig("report/fig_recipes.pdf")


def trainable():
    """Share of each source's tokens that the dataloader can train on (measured on the data builds)."""
    rows = [("FineWeb, raw", 71), ("CodeParrot, filtered", 54), ("FineMath, filtered", 52), ("FineMath, raw", 51),
            ("CodeParrot, raw", 29)]
    fig, ax = plt.subplots(figsize=(3.45, 1.35))
    ax.barh(range(len(rows)), [v for _, v in rows], height=0.58, color=BLUE)
    for y, (_, v) in enumerate(rows):
        ax.text(v + 1.5, y, f"{v}", va="center", fontsize=7)
    ax.set_yticks(range(len(rows)), [name for name, _ in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of tokens that can be trained on (%)", labelpad=2)
    ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    clean(ax)
    fig.tight_layout(pad=0.2)
    fig.savefig("report/fig_trainable.pdf")


if __name__ == "__main__":
    stages()
    recipes()
    trainable()
