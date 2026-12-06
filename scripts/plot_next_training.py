"""Plot actual update losses from the completed controlled experiment."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.milestone import OUT
from src.pilot import ROOT, load


def main():
    result = load(OUT / "deberta.json")
    annotations = {"N1": "Conventional", "N2": "Coverage-aware", "N3": "Requirement-balanced"}
    fig, axes = plt.subplots(figsize=(8, 4.4), layout="constrained")
    for name, style in zip(annotations, ("-", "--", ":"), strict=True):
        loss = result["conditions"][name]["losses"]
        axes.plot(range(1, len(loss) + 1), loss, style, linewidth=1.7, label=annotations[name])
    axes.set(xlabel="Optimizer update", ylabel="Pairwise training loss",
             title="DeBERTa controlled run · 114 pairs per condition")
    axes.grid(axis="y", alpha=.22)
    axes.legend(frameon=False)
    fig.savefig(ROOT / "reports/next_milestone_training_curves.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
