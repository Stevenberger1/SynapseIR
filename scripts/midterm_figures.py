"""Draw the midterm figures from the CSV and JSON files written by scripts.midterm_evidence."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pilot import ROOT

HOME = ROOT / "reports/midterm_evidence"
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#c4c8ce"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "text.color": INK,
                     "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True,
                     "legend.frameon": False, "figure.facecolor": "white"})


def rows(name):
    with (HOME / f"data/{name}.csv").open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def finish(fig, name):
    (HOME / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(HOME / f"figures/{name}.png", dpi=170)
    plt.close(fig)


def stacked(ax, labels, parts, unit=100, minimum=4, total=None):
    """Horizontal stacked bars with a white gap and labels only where they fit."""
    left = np.zeros(len(labels))
    for name, values, color in parts:
        values = np.asarray(values, float)
        ax.barh(labels, values, left=left, color=color, height=.55, edgecolor="white", linewidth=2, label=name)
        for i, v in enumerate(values):
            if v >= minimum:
                ax.text(left[i] + v / 2, i, f"{v:.0f}{'%' if unit == 100 else ''}", ha="center", va="center", fontsize=10,
                        color="white" if color == BLUE else INK)
        left += values
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)
    ax.tick_params(length=0)
    ax.set_xlim(0, total or max(left))


def coverage():
    data = rows("eda_coverage_distribution")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained", sharey=True)
    colors = {"full": BLUE, "verified partial": ORANGE, "verified nonmatch": AQUA, "unresolved": GRAY}
    for ax, name, title in ((axes[0], "Whole dataset", "Whole dataset: 300 cases, 2,901 candidates"),
                            (axes[1], "Headline run, partial negatives", "Headline training run: 100 cases, 300 candidates")):
        part = [r for r in data if r["set"] == name]
        n = sum(int(r[k]) for r in part for k in colors)
        base = np.zeros(len(part))
        for k, c in colors.items():
            v = np.array([100 * int(r[k]) / n for r in part])
            ax.bar([r["supported_fraction"] for r in part], v, bottom=base, color=c, width=.6, edgecolor="white", linewidth=2, label=k.capitalize())
            base += v
        for i, b in enumerate(base):
            ax.text(i, b + 1, f"{b:.0f}%" if b >= 1 or b == 0 else "<1%", ha="center", color=INK)
        ax.set(title=title, xlabel="Fraction of requirements verified as supported")
        ax.grid(axis="y", color=GRID)
        ax.tick_params(length=0)
    axes[0].set_ylim(0, 64)
    axes[0].set_ylabel("Share of candidates (%)")
    axes[0].legend(loc="upper left")
    finish(fig, "01_candidate_coverage")


def categories():
    data = rows("eda_candidate_categories")
    fig, ax = plt.subplots(figsize=(11, 3.8), layout="constrained")
    share = lambda k: [100 * int(r[k]) / int(r["candidates"]) for r in data]
    stacked(ax, [f"{r['set']}\n{int(r['cases'])} cases, {int(r['candidates']):,} candidates" for r in data],
            [("Full", share("full"), BLUE), ("Verified partial", share("verified partial"), ORANGE),
             ("Verified nonmatch", share("verified nonmatch"), AQUA), ("Unresolved", share("unresolved"), GRAY)], total=100)
    ax.set(xlabel="Share of candidates (%)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper left", ncols=4)
    finish(fig, "02_candidate_categories")


def structure():
    data = rows("eda_structure")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained", sharey=True)
    for ax, what in zip(axes, ("speakers", "requirements")):
        values = sorted({int(r["value"]) for r in data if r["measure"] == what})
        for i, (name, color) in enumerate((("Whole training set", BLUE), ("Headline run", ORANGE), ("Open development", AQUA))):
            part = {int(r["value"]): int(r["count"]) for r in data if r["measure"] == what and r["set"] == name}
            total = sum(part.values())
            y = [100 * part.get(v, 0) / total for v in values]
            xs = [j + (i - 1) * .27 for j in range(len(values))]
            ax.bar(xs, y, .25, color=color, label=f"{name} (n={total})")
            for x, v in zip(xs, y):
                if v:
                    ax.text(x, v + 1, f"{v:.0f}", ha="center", fontsize=9)
        ax.set_xticks(range(len(values)), ["None listed\n(no-answer)" if v == 0 else str(v) for v in values])
        ax.set(xlabel=f"{what.capitalize()} per conversation", title=f"{what.capitalize()} per conversation")
        ax.grid(axis="y", color=GRID)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Share of conversations (%)")
    axes[1].legend(loc="upper right")
    finish(fig, "03_speakers_requirements")


def lengths():
    data = json.loads((HOME / "data/eda_token_lengths.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, name, title, top in ((axes[0], "Training conversations", "Training conversations", 560),
                                 (axes[1], "Training documents, all", "Training documents", None),
                                 (axes[2], "Selected open passages", "Selected open passages", 660)):
        v = np.array(data[name])
        ax.hist(v, bins=np.linspace(0, top or v.max(), 45), color=BLUE, edgecolor="white", linewidth=.6)
        ax.axvline(512, color=MUTED, ls=(0, (6, 4)), lw=1.5)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        right = name.endswith("all")
        ax.annotate("512 limit", (512, .97), xycoords=("data", "axes fraction"), xytext=(5 if right else -5, 0), textcoords="offset points",
                    color=MUTED, va="top", ha="left" if right else "right")
        ax.set(title=f"{title} (n={len(v):,})", xlabel=f"Tokens\nMedian {np.median(v):,.0f}, above 512: {np.sum(v > 512):,} of {len(v):,}")
        ax.grid(axis="y", color=GRID)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Count")
    finish(fig, "04_token_lengths")


def domains():
    data = rows("eda_domains")
    names = [r["domain"] for r in data]
    total, used = (np.array([int(r[k]) for r in data]) for k in ("whole_dataset", "headline_run"))
    fig, ax = plt.subplots(figsize=(10, 5.6), layout="constrained")
    y = np.arange(len(names))
    for off, v, n, color, label in ((-.2, total, 300, BLUE, "Whole dataset (300 cases)"), (.2, used, 100, ORANGE, "Headline run (100 cases)")):
        ax.barh(y + off, 100 * v / n, .36, color=color, label=label)
        for i, x in enumerate(v):
            ax.text(100 * x / n + .5, i + off, f"{100 * x / n:.0f}", va="center", fontsize=9)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("Share of training cases (%)")
    ax.grid(axis="x", color=GRID)
    ax.tick_params(length=0)
    ax.legend(loc="lower right")
    finish(fig, "05_domains")


def labels():
    data = rows("eda_requirement_labels")
    fig, ax = plt.subplots(figsize=(11, 3.6), layout="constrained")
    share = lambda k: [100 * int(r[k]) / int(r["cells"]) for r in data]
    stacked(ax, [f"{r['set']}\n{int(r['cells']):,} labels" for r in data],
            [("Supported", share("supported"), BLUE), ("Contradicted", share("contradicted"), ORANGE), ("Unknown", share("unknown"), GRAY)], total=100)
    ax.set_xlabel("Share of requirement labels (%)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper left", ncols=3)
    finish(fig, "06_label_uncertainty")


def supervision():
    data = [r for r in rows("supervision_reconciliation") if r["single_factor"] == "yes"]
    pretrained = {(r["protocol"][0], r["model"]): int(r["expanded_full_at_1"]) for r in rows("fixed_pool_results") if r["method"] == "Pretrained"}
    fig, ax = plt.subplots(figsize=(12, 5.4), layout="constrained")
    for i, r in enumerate(data):
        a, b = int(r["control_expanded"]), int(r["intervention_expanded"])
        ax.plot([a, b], [i, i], color=GRAY, lw=2, zorder=1)
        same = a == b
        ax.scatter([a], [i - (.13 if same else 0)], s=90, color=ORANGE, edgecolor="white", linewidth=2, zorder=3, label="Control" if not i else None)
        ax.scatter([b], [i + (.13 if same else 0)], s=90, color=BLUE, edgecolor="white", linewidth=2, zorder=3, label="After the one change" if not i else None)
        ax.scatter([pretrained[r["protocol"], r["model"]]], [i], marker="|", s=420, color=MUTED, linewidth=2, zorder=2, label="Pretrained, same protocol" if not i else None)
        ax.text(56.2, i, f"{a} to {b}", va="center")
        ax.text(57.6, i, f"{int(r['wins'])} won, {int(r['losses'])} lost", va="center", color=MUTED)
    ax.set_yticks(range(len(data)), [f"{r['what_changed']}\nStudy {r['protocol']}, Qwen {r['model']}" for r in data], fontsize=10)
    ax.invert_yaxis()
    ax.set(xlim=(46, 60), xlabel="Known full match ranked first, out of 71 answerable fixed-pool cases. Axis starts at 46.")
    ax.set_xticks(range(46, 57, 2))
    ax.grid(axis="x", color=GRID)
    ax.tick_params(length=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper left", ncols=3)
    finish(fig, "07_supervision_contrasts")


def open_results():
    data = rows("open_retrieval_results")
    fig, ax = plt.subplots(figsize=(12, 5.4), layout="constrained")
    known = [int(r["known_full_at_1"]) for r in data]
    extra = [int(r["source_checked_full_at_1"]) - k for r, k in zip(data, known)]
    stacked(ax, [r["method"] for r in data], [("Known reference first", known, BLUE), ("Valid alternative first (provisional)", extra, ORANGE),
                                              ("Unresolved document first", [int(r["unresolved_at_1"]) for r in data], GRAY)], unit=1, total=101)
    hit = [int(r["known_hit_at_20"]) for r in data]
    ax.scatter(hit, range(len(hit)), marker="|", s=420, color=INK, linewidth=2.2, zorder=4, label="Known reference in top 20")
    ax.set_xlabel("Cases, out of 101 answerable open-retrieval conversations")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper left", ncols=4)
    finish(fig, "08_open_retrieval")


def by_requirements():
    data = rows("open_by_requirement_count")
    names = list(dict.fromkeys(r["method"] for r in data))
    fig, ax = plt.subplots(figsize=(11, 5.4), layout="constrained")
    y = np.arange(len(names))
    for off, n, color in ((-.2, "2", BLUE), (.2, "3", ORANGE)):
        part = [r for r in data if r["requirements"] == n]
        v = [100 * int(r["known_full_at_1"]) / int(r["cases"]) for r in part]
        ax.barh(y + off, v, .36, color=color, label=f"{n} requirements (n={part[0]['cases']})")
        for i, (x, r) in enumerate(zip(v, part)):
            ax.text(x + .8, i + off, f"{int(r['known_full_at_1'])}/{r['cases']}", va="center", fontsize=9)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set(xlabel="Known full match ranked first (%)", xlim=(0, 75))
    ax.grid(axis="x", color=GRID)
    ax.tick_params(length=0)
    ax.legend(loc="upper right")
    finish(fig, "09_by_requirement_count")


def errors():
    data = rows("error_partition")
    keep = ["Hybrid RRF", "RRF + pretrained Qwen 0.6B", "RRF + pretrained Qwen 4B", "RRF + ordinary LoRA Qwen 4B"]
    value = {(r["method"], r["outcome"]): int(r["cases"]) for r in data}
    wrong = [value[m, "Verified partial above known full"] + value[m, "Incompatible above known full"] for m in keep]
    fig, ax = plt.subplots(figsize=(12, 3.9), layout="constrained")
    stacked(ax, keep, [("Known reference first", [value[m, "Known reference first"] for m in keep], BLUE),
                       ("Valid alternative first", [value[m, "Valid alternative first"] for m in keep], AQUA),
                       ("Partial or incompatible above full", wrong, ORANGE),
                       ("Known reference not retrieved", [value[m, "Known reference not retrieved"] for m in keep], YELLOW),
                       ("Unresolved above full", [value[m, "Unresolved above known full"] for m in keep], GRAY)], unit=1, minimum=2, total=101)
    ax.set_xlabel("Cases, out of 101 answerable. Alternatives and partial verdicts are provisional.")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper left", ncols=3)
    finish(fig, "10_error_partition")


def example():
    data = json.loads((HOME / "data/example_within-ml-06.json").read_text(encoding="utf-8"))
    r = data["reference_rank"]
    names = ["BM25", "Dense", "RRF", "Qwen 0.6B\npretrained", "Qwen 0.6B\ncoverage-graded", "Qwen 4B\npretrained", "Qwen 4B\nordinary LoRA"]
    values = [r[k] for k in ("bm25", "dense", "rrf", "pretrained_0.6b", "coverage_graded_0.6b", "pretrained_4b", "ordinary_4b")]
    fig, ax = plt.subplots(figsize=(11, 4.2), layout="constrained")
    ax.vlines(range(len(values)), 0, values, color=GRAY, lw=2)
    ax.scatter(range(len(values)), values, s=130, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    for i, v in enumerate(values):
        ax.text(i + .13, v, f"#{v}", va="center", fontweight="bold")
    ax.axhline(20, color=MUTED, ls=(0, (6, 4)), lw=1.5)
    ax.text(6.4, 19.5, "Top-20 cutoff", ha="right", va="bottom", color=MUTED)
    ax.set_xticks(range(len(names)), names)
    ax.set(ylim=(26, -1), ylabel="Rank (1 is best)", title="Rank of HistGradientBoostingClassifier, the document meeting all three requirements")
    ax.grid(axis="y", color=GRID)
    ax.tick_params(length=0)
    finish(fig, "11_worked_example")


if __name__ == "__main__":
    for draw in (coverage, categories, structure, lengths, domains, labels, supervision, open_results, by_requirements, errors, example):
        draw()
