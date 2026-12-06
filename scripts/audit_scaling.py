"""Record realized training interventions and grouped abstention sensitivity."""

from collections import Counter, defaultdict
from itertools import combinations
from math import exp, log1p
from statistics import mean

from scripts.summarize_qwen_research import compare, scope_sensitivity
from src.milestone_models import scores_artifact
from src.pilot import ROOT, load, write
from src.qwen_dataset import PHASE
from src.qwen_research import data_sources, with_q5
from src.scaling_retrieval import OUT, metrics, page_key


def traits(rows):
    return {"exposures": len(rows), "scenarios": len({r[0] for r in rows}),
            "positive_documents": len({r[2] for r in rows}), "negative_documents": len({r[3] for r in rows}),
            "document_pairs": len({tuple(r[2:4]) for r in rows}), "scenario_document_pairs": len({(r[0], r[2], r[3]) for r in rows}),
            "variants": Counter(row[1] for row in rows)}


def development_pair_loss(run, cases):
    by_case = []
    for row in run["predictions"]:
        positives = set(cases[row["scenario"]]["positive_ids"])
        delta = [row["scores"][n] - row["scores"][p] for p in positives for n in row["ranking"] if n not in positives]
        if delta:
            by_case.append(mean(max(x, 0) + log1p(exp(-abs(x))) for x in delta))
    return mean(by_case)


def calibrate(rows):
    points = sorted({score for score, _ in rows})
    points = [points[0] - 1, *points]
    def utility(t):
        success = {label: mean((s > t) == label for s, actual in rows if actual == label) for label in (False, True)}
        return (mean(success.values()), success[True], t)
    return max(points, key=utility)


def abstention(run, cases, groups):
    folds, full, withheld = defaultdict(list), [], []
    for row in run["predictions"]:
        sid = row["scenario"]
        positives = set(cases[sid]["positive_ids"])
        negatives = [d for d in row["ranking"] if d not in positives]
        if positives and negatives:
            top = row["ranking"][0]
            folds[groups[sid]].append((sid, row["scores"][top], top in positives, row["scores"][negatives[0]]))
    thresholds = {}
    for group, evaluation in folds.items():
        train = [x for key, vals in folds.items() if key != group for x in vals]
        threshold = calibrate([(a, b) for _, a, b, _ in train] + [(c, False) for _, _, _, c in train])
        thresholds[" / ".join(group)] = threshold
        full.extend((sid, top_positive, score > threshold, score > 0) for sid, score, top_positive, _ in evaluation)
        withheld.extend((sid, score > threshold, score > 0) for sid, _, _, score in evaluation)
    rejected_scope = {
        row["scenario"] for row in run["predictions"]
        if any(cases[row["scenario"]]["judgments"][d]["contradicted"] for d in row["ranking"]
               if d not in cases[row["scenario"]]["positive_ids"])
    }
    return {"paired_cases": len(full), "calibrated_correct_accepts": sum(correct and accepted for _, correct, accepted, _ in full),
            "zero_correct_accepts": sum(correct and accepted for _, correct, _, accepted in full),
            "calibrated_wrong_full_pool_accepts": sum(not correct and accepted for _, correct, accepted, _ in full),
            "calibrated_withheld_false_accepts": sum(accepted for _, accepted, _ in withheld),
            "zero_withheld_false_accepts": sum(accepted for _, _, accepted in withheld),
            "withheld_pools_with_explicit_contradiction": sum(sid in rejected_scope for sid, _, _ in withheld),
            "calibrated_accepts_in_withheld_pools_with_contradiction": sum(
                accepted for sid, accepted, _ in withheld if sid in rejected_scope),
            "thresholds_by_held_out_topic": thresholds, "full_decisions": full, "withheld_decisions": withheld}


def main():
    data, docs = data_sources()
    cases = {c["id"]: c for rows in data["evaluation"].values() for c in rows}
    groups = {c["id"]: (group, c["topic"]) for group, rows in data["evaluation"].items() for c in rows}
    raw = load(PHASE / "Q0-multiparty-first.json")
    base = load(PHASE / "Q0-consolidated-first.json")
    revised = scope_sensitivity(data)

    def revised_metrics(run):
        results = {row["scenario"]: row["scores"] for row in run["predictions"]}
        return scores_artifact(revised, [results[c["id"]] for c in revised])["summary"]
    names = sorted(p.stem for p in (ROOT / PHASE).glob("Q[1-5]-*.json"))
    runs = {name: load(PHASE / f"{name}.json") for name in names}
    historic = {arm: runs[f"{arm}-first"] for arm in ("Q1", "Q2", "Q3", "Q4")}
    diagnostics = {"historic": {arm: traits(row["train_pairs"]) for arm, row in historic.items()},
                   "historic_q2_q3_differences": sum(a != b for a, b in zip(historic["Q2"]["train_pairs"],
                                                                           historic["Q3"]["train_pairs"], strict=True)),
                   "new": {}, "matched_arm_comparisons": {},
                   "source_corrected_q0_kubernetes": revised_metrics(base),
                   "pretrained_development_pair_loss": {"direct": development_pair_loss(raw, cases),
                                                        "consolidated": development_pair_loss(base, cases)}}
    mined = load(PHASE / "mining-first.json")
    available = with_q5(mined, {c["id"]: c for c in data["train"]}, ["Q5"])
    diagnostics["q5_design"] = {
        "available_slots": 2 * len(available),
        "q4_q5_changed_slots": sum(a != b for r in available.values() for a, b in zip(r["Q4"], r["Q5"], strict=True)),
        "q5_cases_matching_q4_coverage_strata": sum(r["diagnostics"]["q5_matches_q4_strata"] for r in available.values()),
        "mean_q5_rank_gap_to_q4": mean(r["diagnostics"]["q5_mean_rank_gap_from_q4"] for r in available.values()),
    }
    if (ROOT / PHASE / "mining-consolidated-mining.json").exists():
        consolidated = load(PHASE / "mining-consolidated-mining.json")["selections"]
        diagnostics["mining_presentation"] = {
            "matched_cases": len(set(available) & set(consolidated)),
            "q4_changed_slots": sum(a != b for sid, sample in consolidated.items() if sid in available
                                    for a, b in zip(available[sid]["Q4"], sample["Q4"], strict=True)),
        }
    calibration = {"pretrained_consolidated": abstention(base, cases, groups)}
    current = {name: row for name, row in runs.items() if "train_schedule" in row}
    for name, row in current.items():
        baseline_pairs = row["train_pairs"]
        realized = defaultdict(list)
        for item, index in zip(baseline_pairs, row["train_schedule"], strict=True):
            realized[item[0]].append(index)
        diagnostics["new"][name] = {**traits(baseline_pairs), "updates": row["updates"],
            "negative_slots": Counter(s[2] for s in row["train_schedule"]),
            "scenarios_exposed_to_both_slots": sum(len({x[2] for x in r}) == 2 for r in realized.values()),
            "query_styles": Counter(row["train_query_styles"]), "seconds": row["training_seconds"],
            "peak_mib": row["peak_training_mib"], "direct": row["summary"], "consolidated": row["consolidated"]["summary"],
            "mean_training_pair_loss": mean(row["train_losses"]),
            "direct_development_pair_loss": development_pair_loss(row, cases),
            "consolidated_development_pair_loss": development_pair_loss(row["consolidated"], cases),
            "source_corrected_consolidated_kubernetes": revised_metrics(row["consolidated"]),
            "vs_q0_direct": compare(raw, row, groups),
            "vs_q0_consolidated": compare(base, row["consolidated"], groups)}
        calibration[name] = abstention(row["consolidated"], cases, groups)
    for left, right in combinations(current, 2):
        x, y = current[left], current[right]
        if x["train_schedule"] == y["train_schedule"] and x["train_query_styles"] == y["train_query_styles"]:
            if [r[:3] for r in x["train_pairs"]] != [r[:3] for r in y["train_pairs"]]:
                raise ValueError(f"Positive schedules differ for {left} and {right}")
            diagnostics["matched_arm_comparisons"][f"{left}/{right}"] = {
                "changed_exposures": sum(a[3] != b[3] for a, b in zip(x["train_pairs"], y["train_pairs"], strict=True))
            }
    write(OUT / "realized_training.json", diagnostics)
    write(OUT / "grouped_abstention.json", {"method": (
        "Select a score threshold for balanced decision accuracy on other development topics. "
        "Each topic is scored with the threshold fitted outside it. Negative-only pools withhold every known positive; "
        "the protocol is a derived diagnostic with non-independent inputs."
    ), "conditions": calibration})
    pooled = defaultdict(set)
    for path in sorted((ROOT / OUT).glob("*.json")):
        results = load(path)
        if not isinstance(results.get("summary"), dict) or "exact_available" not in results["summary"]:
            continue
        predictions = results["predictions"]
        for row in predictions:
            row["exact_positive_count"] = len({page_key(docs[d]["url"]) for d in cases[row["scenario"]]["positive_ids"]})
        groups = {row["group"] for row in predictions}
        summary = metrics(predictions)
        by_group = {group: metrics([row for row in predictions if row["group"] == group]) for group in sorted(groups)}
        if summary != results["summary"] or by_group != results["groups"]:
            write(path, {**results, "summary": summary, "groups": by_group})
        if path.stem.endswith("-official"):
            for row in predictions:
                pooled[row["scenario"]].update(row["urls"][:5])
    write("data/scaling/blind_open_predictions.json", {
        "status": "Blind pool of top-five results across official-supplement runs.",
        "cases": [{"id": sid, "conversation": cases[sid]["queries"][0], "candidate_urls": sorted(urls)}
                  for sid, urls in sorted(pooled.items())],
    })


if __name__ == "__main__":
    main()
