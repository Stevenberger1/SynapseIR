"""Plot measured checkpoint accuracy and loss by candidate exposure."""

from pathlib import Path
from statistics import mean

from src.completion import OUT
from src.pilot import ROOT, load


def main():
    import matplotlib.pyplot as plt

    destination = ROOT / "reports/figures"
    destination.mkdir(exist_ok=True)
    summary = load(OUT / "summary.json")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    all_hits = []
    for tag, size, title, color in (
        ("scale-compact", "compact", "0.6B verified technical", "#21618c"),
        ("scale-4b", "4b", "4B verified technical", "#a74a20"),
        ("scale-partial-compact", "compact", "0.6B graded partial negatives", "#307e59"),
    ):
        path = ROOT / OUT / f"{tag}-train.json"
        if not path.exists():
            continue
        run = load(path)
        steps = run["steps"]
        parts = [steps[i:i+10] for i in range(0, len(steps), 10)]
        axes[0].plot([g[-1]["step"] for g in parts], [mean(i["loss"] for i in g) for g in parts],
                    ".-", label=title, color=color)
        points = []
        for checkpoint in run["checkpoints"]:
            result = summary["evaluation"].get(f"fixed-{tag}-{checkpoint['step']}")
            if not result:
                continue
            count = checkpoint["counts"]["distinct_scenarios"]
            hits = result["summary"]["expanded"]["known_full_at_1"]
            points.append((count, hits))
        baseline = summary["evaluation"].get(f"fixed-pretrained-{size}")
        if baseline:
            points.insert(0, (0, baseline["summary"]["expanded"]["known_full_at_1"]))
        if points:
            axes[1].plot(*zip(*points), ".-", label=title, color=color)
            all_hits.extend(hits for _, hits in points)
    axes[0].set(xlabel="Optimizer updates", ylabel="Mean training loss over 10 updates")
    axes[1].set(xlabel="Distinct verified scenarios consumed", ylabel="Known Full Satisfaction@1 (out of 71)",
                xticks=(0, 100, 200, 273))
    if all_hits:
        axes[1].set_ylim(max(0, min(all_hits) - 3), min(74, max(all_hits) + 3))
    for axis in axes:
        axis.grid(axis="y", alpha=.25)
        if axis.lines:
            axis.legend(frameon=False)
    figure.savefig(destination / "completion_learning.png", dpi=175)
    plt.close(figure)


if __name__ == "__main__":
    main()
