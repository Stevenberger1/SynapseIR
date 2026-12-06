"""Render measured Q4 exposure and cohort comparisons."""

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from src.pilot import ROOT, load
from src.qwen_dataset import PHASE


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    comparisons = [
        ([("repaired-84", 84), ("full-slots", 184)], "Pair exposures on 83 scenarios"),
        ([("original-budget", 83), ("expanded-budget", 122)], "Scenarios with 168 pair exposures"),
    ]
    for ax, (spec, title) in zip(axes, comparisons, strict=True):
        runs = [(load(PHASE / f"Q4-{tag}.json"), x) for tag, x in spec]
        ax.plot([x for _, x in runs], [r["summary"]["full_at_1"] for r, _ in runs],
                "o-", label="Original conversation", color="#245795")
        ax.plot([x for _, x in runs], [r["consolidated"]["summary"]["full_at_1"] for r, _ in runs],
                "s-", label="Consolidated conversation", color="#00766d")
        ax.axhline(.9, color="#525252", linestyle=":", label="Pretrained, consolidated")
        ax.set(ylim=(.72, .99), xticks=[x for _, x in runs], xlabel=title)
        ax.grid(axis="y", alpha=.2)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0].set_ylabel("Full satisfaction at rank 1")
    axes[1].legend(loc="lower center", frameon=False, fontsize=9)
    fig.suptitle("Model-mined Qwen adaptation on the same 50 provisional development cases")
    fig.savefig(ROOT / "reports/scaling_learning_curves.png", dpi=150)


if __name__ == "__main__":
    main()
