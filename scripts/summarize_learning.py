"""Summarize matched experiments and pool first recommendations for blind review."""

import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from src.learning import OUTPUT
from src.learning_evaluation import summarize, summary
from src.pilot import ROOT, load, write

CURVES = Path("reports/figures")


def reversal_pairs():
    raw = load("data/optimization/counterfactuals.json")["development"]
    named = [("read-scalar", "check-type"), ("asof-earlier", "union-forward-fill"),
             ("ttl-read", "ttl-write"), ("volatile-scratch", "host-files")]
    return [tuple(row["source_cases"]) for row in raw] + named


def paired_difference(reference, candidate):
    baseline = {row["id"]: row for row in reference["fixed_predictions"]}
    result = defaultdict(Counter)
    for row in candidate["fixed_predictions"]:
        if not row["answerable"] or row["id"] not in baseline:
            continue
        before = baseline[row["id"]]["known_full_at_1"]
        after = row["known_full_at_1"]
        counts = result[row["split"]]
        counts["answerable_pairs"] += 1
        counts["new_hits"] += after and not before
        counts["lost_hits"] += before and not after
    return dict(result)


def main():
    train = {path.stem.removesuffix("-train"): load(path) for path in sorted((ROOT / OUTPUT).glob("*-train.json"))}
    scores = {path.stem.removesuffix("-eval"): load(path) for path in sorted((ROOT / OUTPUT).glob("*-eval.json"))}
    retrieval = load(OUTPUT / "retrieval.json")
    by_id = {row["id"]: row for row in retrieval["predictions"]}
    original = load("data/raw/accuracy_extended_technical.json")
    audited = load("data/raw/learning_corrected_v1.json")
    audited_train = {row["id"]: row for row in audited["train"]}
    promotions = [(row["id"], candidate) for row in original["train"]
                  for candidate in sorted(set(audited_train[row["id"]]["positive_ids"]) - set(row["positive_ids"]))]
    corpora = {split: [r for r in retrieval["predictions"] if r["split"] == split]
               for split in ("legacy", "expanded")}
    selection = {scope: {str(depth): {
        "cases": len(rows), "answerable": sum(bool(row["positives"]) for row in rows),
        "known_hit": sum(bool(set(row["positives"]) & set(row["urls"][:depth])) for row in rows),
        "known_or_alias_hit": sum(any(row["state_by_url"][u] in {"positive", "version_alias"}
                                      for u in row["urls"][:depth]) for row in rows)}
        for depth in (20, 50)} for scope, rows in corpora.items()}
    spot_path = ROOT / OUTPUT / "open_source_spot_review.json"
    additional = {(row["id"], row["url"]) for row in load(spot_path)["cases"]
                  if row["judgment"] == "verified_positive"} if spot_path.exists() else set()
    top = defaultdict(set)
    errors = {}
    measured = {}
    for tag, result in scores.items():
        predictions = {row["id"]: row for row in result["fixed_predictions"]}
        reversals = [(a, b) for a, b in reversal_pairs() if a in predictions and b in predictions]
        open_rows = result.get("open_predictions", {})
        measured[tag] = {"fixed": summarize(predictions.values()),
                         "open": {key: summary([row["depths"][key] for row in open_rows.values()])
                                  for key in ("20", "50")} if open_rows else None,
                         "paired_source_cases": {"total": len(reversals),
                             "both_positives_first": sum(predictions[a]["known_full_at_1"] and predictions[b]["known_full_at_1"]
                                                         for a, b in reversals)}}
        measured[tag]["spot_review_additional_hits"] = {
            "expanded": sum((row["id"], row["ranking"][0]) in additional for row in predictions.values()
                            if row["split"] == "expanded" and not row["known_full_at_1"]),
            "open": {key: sum((sid, row["depths"][key]["ranking"][0]) in additional for sid, row in result["open_predictions"].items())
                     for key in ("20", "50")} if result.get("open_predictions") else None}
        suffix = "4b" if result["config"]["model"].endswith("4b") else "compact"
        reference = scores.get(f"pretrained-{suffix}")
        if reference is not None and not tag.startswith("pretrained-"):
            measured[tag]["paired_against_pretrained"] = paired_difference(reference, result)
        if tag in train:
            work = train[tag]
            measured[tag]["training"] = {k: work[k] for k in ("scenarios", "passage_exposures", "unique_documents", "families")}
            measured[tag]["training"]["completed_updates"] = len(work["steps"])
        for sid, row in result.get("open_predictions", {}).items():
            for ranking in row["depths"].values():
                first = ranking["ranking"][0]
                if ranking["top_state"] in {"unjudged", "version_alias"}:
                    top[sid].add(first)
            details = {}
            for depth, row_at_depth in row["depths"].items():
                first = row_at_depth["ranking"][0]
                details[depth] = {
                    "known_positive_in_pool": row_at_depth["candidate_has_positive"],
                    "known_positive_first": row_at_depth["known_full_at_1"],
                    "retrieval_miss_against_known_refs": row_at_depth["answerable"] and not row_at_depth["candidate_has_positive"],
                    "rerank_miss_against_known_refs": row_at_depth["candidate_has_positive"] and not row_at_depth["known_full_at_1"],
                    "first_state": row_at_depth["top_state"],
                    "pending_relevance_review": row_at_depth["top_state"] in {"unjudged", "version_alias"},
                    "accepted": row_at_depth["accepted"],
                }
                if first not in by_id[sid]["urls"][:int(depth)]:
                    raise ValueError("A reranker swapped candidates into a frozen pool")
            errors.setdefault(tag, {})[sid] = details
    payload = load("data/learning/development_open.json")
    queries = {row["id"]: (row["queries"][0], row["requirements"]) for row in payload["cases"]}
    queries.update({row["id"]: (row["queries"][0], [original["requirements"][key] for key in row["requirements"]])
                    for family, rows in original["evaluation"].items()
                    if family != "unseen_api_families" for row in rows})
    review = [{"id": case, "conversation": queries[case][0], "requirements": queries[case][1], "candidate_urls": sorted(urls)}
              for case, urls in sorted(top.items())]
    write("data/learning/blind_top_open_review.json", {"status": "Independent human relevance judgments pending.",
                                                       "batches": [review[i:i+6] for i in range(0, len(review), 6)]})
    fingerprints = {}
    for path in map(Path, ("data/raw/learning_corrected_v1.json", "data/raw/learning_expanded_v1.json",
                           "data/raw/learning_evaluation_plan.json", "data/raw/accuracy_external.json")):
        with (ROOT / path).open("rb") as stream:
            fingerprints[path.as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    write(OUTPUT / "summary.json", {"retrieval": selection, "models": measured,
                                   "applied_promotions": promotions, "open_diagnostics": errors,
                                   "data_sha256": fingerprints})
    plots(train, scores)


def plots(train, scores):
    import matplotlib.pyplot as plt

    destination = ROOT / CURVES
    destination.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    names = ("conventional-compact", "graded-compact", "conventional-4b", "graded-4b")
    for name in names:
        if name not in train:
            continue
        steps = train[name]["steps"]
        bins = [steps[i:i+5] for i in range(0, len(steps), 5)]
        axes[0].plot([group[-1]["update"] for group in bins], [mean(step["loss"] for step in group) for group in bins],
                     marker=".", label=name.replace("-", " "))
    axes[0].set(xlabel="Optimizer updates (6 candidate exposures each)", ylabel="Mean loss per five updates")
    if axes[0].lines:
        axes[0].legend(frameon=False, fontsize=8)
    for size in ("compact", "4b"):
        tags = (f"pretrained-{size}", f"graded-mid-{size}", f"graded-{size}")
        if any(name not in scores for name in tags):
            continue
        subset = {row["id"] for row in scores[tags[1]]["fixed_predictions"]}
        trend = []
        for name in tags:
            rows = [row for row in scores[name]["fixed_predictions"] if row["id"] in subset]
            result = summary(rows)
            trend.append(result["known_full_at_1"] / result["answerable"])
        axes[1].plot([0, 25, 50], trend, marker="o", label=size)
    axes[1].set(xlabel="Optimizer updates", ylabel="Known Full Satisfaction@1", xticks=[0, 25, 50], ylim=(0, 1.04))
    if axes[1].lines:
        axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(axis="y", alpha=.25)
    fig.savefig(destination / "learning_curves.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
