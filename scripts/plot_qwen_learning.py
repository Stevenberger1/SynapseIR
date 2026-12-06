"""Plot the two matched-budget training sizes for the conventional Qwen arm."""

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from src.pilot import ROOT, load
from src.qwen_dataset import PHASE


def main():
    runs = [load(PHASE / f"Q1-{tag}.json") for tag in ("nested-50", "first")]
    sizes = [len(run["train_cohort"]) for run in runs]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), layout="constrained")
    metrics = {"full_at_1": "Full satisfaction at rank 1", "partial_accuracy": "Partial-negative accuracy",
               "coverage_at_1": "Requirement coverage at rank 1", "ndcg_at_10": "nDCG@10"}
    for (key, label), color in zip(metrics.items(), ("#00766d", "#6d3380", "#245795", "#ab530f"), strict=True):
        axes[0].plot(sizes, [run["summary"][key] for run in runs], "o-", color=color, label=label)
    for key, label, color in (("unseen_kubernetes", "Unseen Kubernetes", "#245795"),
                              ("within_scikit_learn", "Held-out scikit-learn", "#00766d")):
        axes[1].plot(sizes, [run["groups"][key]["full_at_1"] for run in runs], "o-", color=color, label=label)
    for axis in axes:
        axis.set_xticks(sizes)
        axis.set_xlabel("Distinct provisional training scenarios")
        axis.set_ylim(.74, 1.035)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.grid(axis="y", alpha=.2)
        axis.legend(loc="lower center", frameon=False, fontsize=8)
    axes[0].set_title("50 fixed development cases")
    axes[1].set_title("Full satisfaction by development domain")
    fig.suptitle("Conventional Qwen adaptation · 84 pair exposures at each size")
    fig.savefig(ROOT / "reports/qwen_learning_curve.png", dpi=160)


if __name__ == "__main__":
    main()
