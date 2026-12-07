"""Plot the measured checkpoint and candidate-recall curves from saved runs."""

from pathlib import Path

from src.pilot import ROOT, load


def main():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    destination = ROOT / "reports/figures"
    destination.mkdir(exist_ok=True)
    depths = [10, 20, 50, 100]
    sources = [
        ("BM25", "optimization/lexical", "#616977", ":"),
        ("BGE parent", "optimization/bge", "#aa6235", "--"),
        ("BGE sections, top two", "accuracy/sections-bge-top-two", "#aa6235", "-"),
        ("Qwen parent hybrid", "optimization/qwen-embedding-hybrid", "#286a94", "--"),
        ("Qwen section hybrid, top two", "accuracy/sections-qwen-embedding-top-two-hybrid", "#286a94", "-"),
    ]
    figure, axis = plt.subplots(figsize=(8.7, 4.4), layout="constrained")
    for name, path, color, style in sources:
        values = load(Path("experiments") / f"{path}.json")["summary"]
        axis.plot(depths, [values[f"exact_hit_at_{depth}"]/values["cases"] for depth in depths],
                  marker="o", color=color, linestyle=style, label=name)
    axis.set(xlabel="Candidate depth", ylabel="Fraction with a known satisfying document",
             xticks=depths, ylim=(0, 1.06))
    axis.legend(loc="lower right", frameon=False)
    axis.grid(axis="y", color="#d6dce2")
    figure.savefig(destination / "accuracy_retrieval.png", dpi=170)
    plt.close(figure)

    checkpoints = load("experiments/accuracy/numerical-extended.json")["checkpoints"]
    base = load("experiments/accuracy/authored-compact.json")["summary"]
    updates = list(range(len(checkpoints) + 1))
    figure, (rank, loss) = plt.subplots(1, 2, figsize=(8.7, 3.8), layout="constrained")
    rank.plot(updates, [base["full_at_one"], *(row["summary"]["full_at_one"] for row in checkpoints)],
              marker="o", color="#286a94")
    rank.set(xlabel="Epoch", ylabel="Correct first recommendations",
             ylim=(0, base["answerable"] + .5), title="Held-out pandas challenge")
    loss.plot(updates[1:], [row["loss"] for row in checkpoints], marker="o", color="#aa6235")
    loss.set(xlabel="Epoch", ylabel="Mean training loss", title="Compact graded listwise")
    for axis in (rank, loss):
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(axis="y", color="#d6dce2")
    figure.savefig(destination / "accuracy_learning.png", dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    main()
