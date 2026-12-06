"""Render corpus audit figures from the saved results."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.pilot import ROOT, load


def main():
    fresh = load("experiments/audit/freshstack.json")["topics"]
    representations = load("experiments/audit/representations.json")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    topics = list(fresh)
    full = [fresh[t]["queries_with_single_complete_document"] / fresh[t]["queries"] for t in topics]
    axes[0].barh(topics, full, color="#176b75")
    axes[0].set_title("FreshStack single-document coverage")
    axes[0].set_xlabel("Share of queries with all nuggets in one chunk")
    labels = ["800-char chunk", "Full parent", "Single paragraph section", "Top two parent sections", "2,000-char prefix"]
    keys = ["single_800_char_chunk", "full_parent", "single_paragraph_section_1600_chars",
            "parent_with_top_two_1600_char_sections", "parent_prefix_2000_chars"]
    values = [representations["all_evidence_retained"][k] / representations["positive_pairs"] for k in keys]
    axes[1].barh(labels, values, color="#97603a")
    axes[1].set_title("CollectiveIR evidence retention")
    axes[1].set_xlabel("Share of positive pairs retaining all annotated spans")
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(ROOT / "reports/corpus_coverage.png", dpi=165)
    plt.close(figure)


if __name__ == "__main__":
    main()
