"""Aggregate completed runs, paired uncertainty estimates and blind open review."""

import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.completion import DATA, OUT
from src.pilot import ROOT, load, order, write


def bootstrap(wins, seed=42):
    families = list(wins.values())
    if not families:
        return None
    rng = random.Random(seed)
    estimates = []
    for _ in range(2000):
        draw = rng.choices(families, k=len(families))
        estimates.append(sum(map(sum, draw)) / sum(map(len, draw)))
    estimates.sort()
    return [estimates[50], estimates[1949]]


def paired(reference, candidate):
    if reference["plan_sha256"] != candidate["plan_sha256"]:
        raise ValueError("Paired scores use different evaluation plans")
    by_id = {row["id"]: row for row in reference["predictions"]}
    by_split = defaultdict(lambda: defaultdict(list))
    for row in candidate["predictions"]:
        other = by_id.get(row["id"])
        if not other or not row["answerable"]:
            continue
        if set(other["scores"]) != set(row["scores"]):
            raise ValueError(f"Candidate IDs differ for {row['id']}")
        diff = int(row["known_full_at_1"]) - int(other["known_full_at_1"])
        by_split[row["split"]][row["family"]].append(diff)
    result = {}
    for split, families in by_split.items():
        differences = [x for rows in families.values() for x in rows]
        result[split] = {"cases": len(differences), "won": differences.count(1), "lost": differences.count(-1),
                         "family_bootstrap_95": bootstrap(families), "observed_delta": sum(differences) / len(differences)}
    return result


def scorer_sensitivity(baseline):
    comparison = {}
    for size, run in baseline.items():
        archived = {r["id"]: r for r in load(f"experiments/learning/pretrained-{size}-eval.json")["fixed_predictions"]}
        if set(archived) != {row["id"] for row in run["predictions"]}:
            raise ValueError("Archived and current pretrained case sets differ")
        changes = []
        for row in run["predictions"]:
            old = archived[row["id"]]
            if set(old["ranking"]) != set(row["ranking"]):
                raise ValueError(f"Archived and current pretrained candidates differ for {row['id']}")
            before, after = old["ranking"][0], row["ranking"][0]
            if before != after:
                changes.append({"id": row["id"], "split": row["split"], "archived_first": before, "current_first": after,
                                "known_full_before": old["known_full_at_1"], "known_full_after": row["known_full_at_1"],
                                "current_gap": row["scores"][after] - row["scores"][before]})
        comparison[size] = {"cases": len(archived), "changed_first": changes}
    return comparison


def contrast_metrics(rows):
    by_id = {row["id"]: row for row in rows}
    families = sorted({row["family"] for row in rows})
    pairs = 0
    counts = Counter()
    details = {}
    for family in families:
        if not all(f"{family}-{s}" in by_id for s in ("a", "b", "paraphrase")):
            continue
        a, b, paraphrase = (by_id[f"{family}-{s}"] for s in ("a", "b", "paraphrase"))
        pairs += 1
        success = a["known_full_at_1"] and b["known_full_at_1"]
        stable = a["ranking"][0] == paraphrase["ranking"][0]
        counts.update({"a_correct": a["known_full_at_1"], "b_correct": b["known_full_at_1"],
                       "both_directions_correct": success, "same_paraphrase_top": stable,
                       "correct_paraphrase_top": paraphrase["known_full_at_1"],
                       "explicit_incompatible_first": int(a["top_state"] == "incompatible") + int(b["top_state"] == "incompatible")})
        details[family] = {"success_both": success, "same_paraphrase_top": stable}
    return {"pairs": pairs, **counts, "families": details}


def calibrate(rows):
    """A nonnegative score threshold chosen on other families, with a 90% retention constraint."""
    scored = [(r["family"], r["answerable"], r["known_full_at_1"], r["scores"][r["ranking"][0]]) for r in rows]
    baseline_accepts = dict(Counter(
        "no_answer" if not needs else "correct" for _, needs, correct, v in scored if v > 0 and (not needs or correct)))
    outcomes = Counter()
    thresholds = {}
    for family in sorted({pair[0] for pair in scored}):
        train = [r for r in scored if r[0] != family]
        holdout = [r for r in scored if r[0] == family]
        target = math.ceil(.9 * sum(needs and correct and v > 0 for _, needs, correct, v in train))
        best = 0.
        for threshold in sorted({0., *(v for _, _, _, v in train if v > 0)}):
            if sum(needs and correct and v > threshold for _, needs, correct, v in train) >= target:
                best = threshold
        thresholds[family] = best
        outcomes["answerable"] += sum(needs for _, needs, _, _ in holdout)
        outcomes["no_answer"] += sum(not needs for _, needs, _, _ in holdout)
        outcomes["correct_accepts"] += sum(needs and correct and v > best for _, needs, correct, v in holdout)
        outcomes["no_answer_false_accepts"] += sum(not needs and v > best for _, needs, _, v in holdout)
    return {"zero_threshold_accepts": baseline_accepts, "held_out_counts": outcomes,
            "threshold_per_excluded_family": thresholds}


def check_pool(row, expected):
    for depth, measure in row["depths"].items():
        if set(measure["ranking"]) != set(expected["urls"][:int(depth)]):
            raise ValueError(f"Open pool changed for {row['id']} at depth {depth}")


def independent_reviews(expected):
    path = ROOT / "data/raw/validation/open_human_adjudications.json"
    legacy = ROOT / DATA / "open_human_adjudications.json"
    if not path.is_file():
        path = legacy
    reviewed = {}
    supplement = ROOT / "data/raw/validation/supplement/open_human_adjudications.json"
    sources = [(path, expected)]
    if supplement.is_file():
        from scripts.open_review_coverage import pair_inventory
        sources.append((supplement, {"pairs": pair_inventory()}))
    for source, allowed in sources:
        if not source.is_file():
            continue
        for row in load(source)["judgments"]:
            case, url, label = (row[k] for k in ("case", "source_url", "label"))
            key = case, url
            reviewers = row["reviewers"]
            eligible = key in allowed["pairs"] if source == supplement else url in allowed.get(case, {}).get("urls", ())
            if (not eligible or key in reviewed
                    or not isinstance(reviewers, list) or not all(isinstance(p, str) and p.strip() for p in reviewers)
                    or len({p.strip().casefold() for p in reviewers}) < 2 or not row["adjudicator"].strip()
                    or row["adjudicator"].strip().casefold() in {p.strip().casefold() for p in reviewers}
                    or label not in {"fully_satisfies", "verified_partial", "incompatible", "insufficient_evidence", "ambiguous_scope"}
                    or not row["evidence"].strip()):
                raise ValueError(f"Incomplete or duplicated independent open judgment: {key}")
            reviewed[key] = label
    return {key: label for key, label in reviewed.items() if key[1] in expected.get(key[0], {}).get("urls", ())}


def open_scores(runs):
    ledger = load("experiments/learning/retrieval.json")
    expected = {r["id"]: r for r in ledger["predictions"]}
    spot = {(r["id"], r["url"]): r["judgment"] for r in load("experiments/learning/open_source_spot_review.json")["cases"]}
    human = independent_reviews(expected)
    pooled = defaultdict(set)
    table = {}
    matched = defaultdict(dict)
    for method, arrays in sorted(runs.items()):
        seen = set()
        counts = defaultdict(Counter)
        depth_pairs = Counter()
        for row in arrays:
            sid = row["id"]
            if sid in seen:
                raise ValueError(f"Duplicate open score for {method}: {sid}")
            seen.add(sid)
            check_pool(row, expected[sid])
            if "50" in row["depths"]:
                near, deep = (row["depths"][key] for key in ("20", "50"))
                if deep["answerable"]:
                    depth_pairs.update({"answerable": 1, "reference_at_twenty": near["candidate_has_positive"],
                                        "reference_at_fifty": deep["candidate_has_positive"],
                                        "known_first_at_twenty": near["known_full_at_1"],
                                        "known_first_at_fifty": deep["known_full_at_1"],
                                        "top_document_changed": near["ranking"][0] != deep["ranking"][0],
                                        "won": deep["known_full_at_1"] and not near["known_full_at_1"],
                                        "lost": near["known_full_at_1"] and not deep["known_full_at_1"]})
            for depth, measure in row["depths"].items():
                first = measure["ranking"][0]
                reviewed = spot.get((sid, first))
                adjudicated = human.get((sid, first))
                label = measure["top_state"]
                count = counts[depth]
                if measure["answerable"]:
                    matched[method][sid, depth] = (expected[sid]["family"], bool(measure["known_full_at_1"]))
                count.update({"cases": 1, "answerable": measure["answerable"],
                              "retrieved_reference": measure["candidate_has_positive"],
                              "known_full_at_one": measure["known_full_at_1"], "known_hit_at_five": measure["known_hit_at_5"],
                              "source_supported_first": measure["known_full_at_1"] or reviewed == "verified_positive",
                              "human_judged_first": adjudicated is not None,
                              "human_full_first": adjudicated == "fully_satisfies",
                              "prior_reference_miss": measure["answerable"] and not measure["candidate_has_positive"],
                              "reference_in_pool_but_not_first": measure["candidate_has_positive"] and not measure["known_full_at_1"],
                              "no_answer_false_accept": not measure["answerable"] and measure["accepted"]})
                count[f"first_{reviewed or label}"] += 1
                if not adjudicated and label in {"unjudged", "version_alias"} and reviewed not in {
                        "verified_positive", "verified_partial", "incompatible"}:
                    count["unresolved_first_on_answerable"] += measure["answerable"]
                    pooled[sid].add(first)
        table[method] = {k: dict(value) for k, value in counts.items()}
        if depth_pairs:
            table[method]["50"]["depth_pair"] = dict(depth_pairs)
    dialogue = {r["id"]: r["queries"][0] for r in load("data/learning/development_open.json")["cases"]}
    legacy = load("data/raw/accuracy_extended_technical.json")["evaluation"]
    dialogue.update({r["id"]: r["queries"][0] for cases in legacy.values() for r in cases})
    packet = [{"case": case, "conversation": dialogue[case], "source_urls": sorted(urls)}
              for case, urls in sorted(pooled.items(), key=lambda p: (-len(p[1]), p[0]))]
    if packet:
        write(DATA / "blind_open_completion.json", {"status": "Independent human review pending.",
                                                     "batches": [packet[i:i+8] for i in range(0, len(packet), 8)]})
    for method, scores in matched.items():
        if not method.startswith("open-adapted-"):
            continue
        baseline = matched.get(method.replace("open-adapted-", "open-pretrained-"), {})
        by_depth = defaultdict(lambda: defaultdict(list))
        for (case, depth), (family, hit) in scores.items():
            if (case, depth) in baseline:
                by_depth[depth][family].append(int(hit) - int(baseline[case, depth][1]))
        for depth, families in by_depth.items():
            values = [value for group in families.values() for value in group]
            table[method][depth]["paired_known_vs_pretrained"] = {
                "cases": len(values), "won": values.count(1), "lost": values.count(-1),
                "family_bootstrap_95": bootstrap(families),
            }
    return table


def main():
    from src.learning_evaluation import summary

    visibility = load(OUT / "context_visibility.json")
    results = {}
    fixed_runs = {}
    open_runs = defaultdict(list)
    open_protocol = {}
    analyses = {}
    baseline = {}
    for size in ("compact", "4b"):
        path = ROOT / OUT / f"fixed-pretrained-{size}-eval.json"
        if path.is_file():
            baseline[size] = load(path)
    for file in sorted((ROOT / OUT).glob("*-eval.json")):
        run = load(file)
        scope = run["config"]["scope"]
        tag = file.stem.removesuffix("-eval")
        if scope == "open":
            cohort = tag.rsplit("-shard", 1)[0]
            protocol = {key: run["config"][key] for key in ("model", "adapter", "context", "batch", "depth")}
            protocol["plan_sha256"] = run["plan_sha256"]
            protocol["revision"] = run["revision"]
            if cohort in open_protocol and protocol != open_protocol[cohort]:
                raise ValueError(f"Open evaluation changed its configuration within {cohort}")
            open_protocol[cohort] = protocol
            open_runs[cohort].extend(run["predictions"])
        elif scope == "contrast":
            analyses[tag] = contrast_metrics(run["predictions"])
        elif scope == "compatibility":
            analyses[tag] = calibrate(run["predictions"])
        else:
            info = {"summary": run["summary"], "truncated": run["truncated"], "seconds": run["seconds"]}
            if scope in {"context", "focused_context"}:
                info["overall"] = summary(run["predictions"])
                series = visibility["metrics" if scope == "context" else "focused_metrics"]
                audited = next(row for row in series if row["tokens"] == run["config"]["context"])
                info["evidence_visible"] = run.get("evidence_visible", audited["visible_anchors"])
                info["evidence_total"] = run.get("evidence_total", audited["total_anchors"])
            if scope == "fixed":
                fixed_runs[tag.removeprefix("fixed-")] = run
                name = "4b" if run["config"]["model"].endswith("4b") else "compact"
                if name in baseline and run["config"]["adapter"]:
                    info["paired_against_pretrained"] = paired(baseline[name], run)
            results[tag] = info
    checkpoint_summary = {}
    for file in sorted((ROOT / OUT).glob("*-train.json")):
        run = load(file)
        checkpoints = []
        for entry in run["checkpoints"]:
            rows = [r for batch in run["schedule"][:entry["step"]] for r in batch]
            external = sum(sum(not yes for yes in row["positives"]) for row in rows
                           if row["family"] in {"FollowIR", "ProCIS"})
            counts = entry["counts"].copy()
            if "weak_external_negatives" not in counts:
                counts["verified_negatives"] -= external
            counts["weak_external_negatives"] = external
            artificial = sum(doc.startswith("artificial:") for row in rows for doc in row["ids"])
            counts["verified_negatives"] -= artificial
            counts["artificial_negatives"] = artificial
            counts["unresolved_negatives"] = counts["exposures"] - sum(counts[key] for key in (
                "positives", "verified_negatives", "weak_external_negatives", "artificial_negatives"))
            if counts["unresolved_negatives"] < 0 or counts["verified_negatives"] < 0:
                raise ValueError(f"Inconsistent target counts in {file.name}")
            if run["config"].get("variant") == "ordinary-reversal":
                counts["distinct_underlying_conditions"] = counts["distinct_scenarios"] - sum(
                    row["case"].endswith(":second") for row in rows)
            checkpoints.append({**entry, "counts": counts})
        checkpoint_summary[file.stem.removesuffix("-train")] = {
            "completed": run["completed"], "planned_steps": run["planned_steps"],
            "completed_steps": len(run["steps"]), "checkpoints": checkpoints, "peak_mib": run["peak_mib"],
            "seconds": run["seconds"], "sources": run["config"]["source"],
            "objective": run["config"].get("objective", "graded"), "revision": run["revision"],
            "token_truncations": run["token_truncations"],
        }
    if len({row["plan_sha256"] for row in open_protocol.values()}) > 1:
        raise ValueError("Open rankers used different candidate plans")
    comparisons = [("scale-compact-50", tag) for tag in ("hard-compact", "artificial-compact", "behavior-compact", "downweighted-compact")]
    comparisons += [("hard-compact", "partial-compact"), ("partial-compact", "balanced-compact"),
                    ("repeat100-compact", "scale-compact-100"), ("mixed-4b", "sequential-4b"),
                    ("repeat100-partial-compact-50", "repeat100-partial-compact-100"),
                    ("repeat100-partial-compact-100", "scale-partial-compact-100"),
                    ("scale-partial-compact-50", "scale-partial-compact-137")]
    for size in ("compact", "4b"):
        comparisons.extend([(f"reversal-control-{size}", f"reversal-{size}"),
                            (f"reversal-{size}", f"reversal-conventional-{size}")])
    matched_interventions = {f"{control} → {intervention}": paired(fixed_runs[control], fixed_runs[intervention])
                             for control, intervention in comparisons if {control, intervention} <= fixed_runs.keys()}
    write(OUT / "summary.json", {"evaluation": results, "analyses": analyses, "open_protocol": open_protocol,
                                  "open": open_scores(open_runs), "training": checkpoint_summary,
                                  "matched_interventions": matched_interventions,
                                  "archived_pretrained_scorer_sensitivity": scorer_sensitivity(baseline)})


if __name__ == "__main__":
    main()
