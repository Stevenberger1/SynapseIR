"""Verify and summarize matched final-stage predictions without changing judgments."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

from scripts.final_open_audit import REVIEW
from scripts.summarize_completion import bootstrap, independent_reviews
from src.learning_evaluation import evaluate_ranking, summary
from src.pilot import BM25, ROOT, load, write

OUT = Path("experiments/final_checks")
PREVIOUS = Path("experiments/completion")
RAW = Path("data/raw")
FOLLOWUP_REVIEW = Path("data/final_checks/open_source_review_round2.json")
OPEN_TAGS = {
    "pretrained-4b": (PREVIOUS, "open-pretrained-4b-shard", None),
    "ordinary-seed42": (PREVIOUS, "open-adapted-4b-shard", "reversal-control-4b"),
    "ordinary-seed7": (OUT, "final-ordinary-4b-seed7-open-shard", "final-ordinary-4b-seed7"),
    "ordinary-seed13": (OUT, "final-ordinary-4b-seed13-open-shard", "final-ordinary-4b-seed13"),
    "graded-partial-4b": (OUT, "final-partial-4b-open-shard", "local-4070-partial-4b"),
}
EXTERNAL_TAGS = ("base-compact", "trained-compact", "base-4b", "ordinary-4b", "partial-4b", "hard-4b", "bge")


def plan_hash(path):
    with (ROOT / path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_results(path, cohort, plan, *, depth=None):
    run = load(path)
    if run["config"]["tag"] != path.name.removesuffix("-eval.json") or run["plan_sha256"] != plan:
        raise ValueError(f"Different evaluation tag or input for {path}")
    predictions = {}
    for raw in run["predictions"]:
        case = raw["id"]
        row = raw if depth is None else raw["depths"].get(str(depth))
        if row is None:
            continue
        ids = cohort[case]["ids"]
        ids = ids if depth is None else ids[:depth]
        if case in predictions or set(ids) != set(row["ranking"]) or len(ids) != len(row["ranking"]):
            raise ValueError(f"Candidate pool mismatch for {case} in {path}")
        scores = raw["scores"]
        if not set(ids) <= scores.keys() or not all(math.isfinite(scores[doc]) for doc in ids):
            raise ValueError(f"Incomplete or non-finite scores for {case} in {path}")
        canonical = evaluate_ranking(cohort[case], ids, scores)
        numerical_fields = ("coverage_at_1", "ndcg_at_10")
        same = all(row[key] == value or (key in numerical_fields and row[key] is not None and value is not None
                                        and math.isclose(row[key], value, abs_tol=1e-12))
                   for key, value in canonical.items())
        if not same:
            raise ValueError(f"Saved metrics differ from the frozen plan for {case} in {path}")
        predictions[case] = canonical
    return run, predictions


def paired(a, b, *, known=None):
    if a.keys() != b.keys():
        raise ValueError("Paired comparison requires identical cases")
    if known is None:
        known = lambda row: bool(row["known_full_at_1"])
    wins = losses = 0
    families = defaultdict(list)
    for case, first in a.items():
        second = b[case]
        diff = int(known(second)) - int(known(first))
        wins += diff > 0
        losses += diff < 0
        families[first["family"]].append(diff)
    return {"cases": len(a), "wins": wins, "losses": losses, "delta_cases": wins - losses,
            "family_bootstrap_95": bootstrap(families)}


def open_results(require_complete, *, include_compact=False, write_packet=True):
    path = RAW / "completion_evaluation.json"
    cohort = {r["id"]: r for r in load(path)["open"]}
    archived_ledger = {r["id"]: r for r in load("experiments/learning/retrieval.json")["predictions"]}
    old = {(r["id"], r["url"]): r["judgment"] for r in load("experiments/learning/open_source_spot_review.json")["cases"]}
    old_packet = {row["case"]: row for batch in load("data/completion/blind_open_completion.json")["batches"] for row in batch}
    previous_pairs = {(case, url) for case, row in old_packet.items() for url in row["source_urls"]}
    labels = {"fully_satisfies", "verified_partial", "incompatible", "insufficient_evidence", "ambiguous_scope"}
    audits = {}
    for review_path in (REVIEW, FOLLOWUP_REVIEW):
        for row in load(review_path)["judgments"]:
            key = row["case"], row["url"]
            if key not in previous_pairs or key in audits or row["label"] not in labels or not row["evidence"].strip():
                raise ValueError(f"Invalid or duplicated source audit record: {key}")
            audits[key] = row["label"]
    if audits.keys() != previous_pairs:
        raise ValueError("Source audit must account for the original blind packet")
    human = independent_reviews({**archived_ledger, **{
        case: {"urls": row["ids"]} for case, row in cohort.items()
    }})
    expected = {20: set(cohort), 50: {case for case, row in cohort.items() if row["depth"] == 50}}
    fingerprint = plan_hash(path)
    all_results = {}
    open_tags = dict(OPEN_TAGS)
    if include_compact:
        open_tags.update({"pretrained-0.6b": (PREVIOUS, "open-pretrained-compact-shard", None),
                          "graded-partial-0.6b": (PREVIOUS, "open-adapted-compact-shard", "partial-compact")})
    for model, (folder, prefix, adapter) in open_tags.items():
        predictions = {depth: {} for depth in expected}
        files = sorted((ROOT / folder).glob(prefix + "*-eval.json"))
        expected_adapter = (RAW / "completion_adapters" / adapter / "50").as_posix() if adapter else None
        for file in files:
            for depth, scores in predictions.items():
                run, rows = checked_results(file, cohort, fingerprint, depth=depth)
                config = run["config"]
                expected_model = "qwen-reranker" if model.endswith("0.6b") else "qwen-reranker-4b"
                if (config["adapter"] != expected_adapter or config["context"] != 512
                        or config["scope"] != "open" or config["model"] != expected_model):
                    raise ValueError(f"Different open model or context for {file}")
                if set(rows) & scores.keys():
                    raise ValueError(f"Duplicate open slice for {model} depth {depth}")
                scores.update(rows)
        if any(scores.keys() != expected[d] for d, scores in predictions.items()):
            if require_complete:
                raise ValueError(f"Incomplete open evaluation for {model}")
            continue
        all_results[model] = predictions

    top_choices = {(case, row["ranking"][0]) for depths in all_results.values()
                   for rows in depths.values() for case, row in rows.items()}
    added_audits = {}
    for row in load(FOLLOWUP_REVIEW).get("new_top_judgments", []):
        key = row["case"], row["url"]
        if (key in previous_pairs or key in added_audits or row["label"] not in labels
                or not row["evidence"].strip() or key[0] not in cohort or key[1] not in cohort[key[0]]["ids"]):
            raise ValueError(f"Invalid follow-up source assessment: {key}")
        if key not in top_choices and require_complete:
            raise ValueError(f"Follow-up source assessment lacks a matching top result: {key}")
        added_audits[key] = row["label"]
    spot = {**old, **audits, **added_audits}

    def verdict(row, use_provisional=True):
        key = row["id"], row["ranking"][0]
        label = human.get(key) or (spot.get(key) if use_provisional else None) or row["top_state"]
        if label in {"positive", "verified_positive", "fully_satisfies"}:
            return 1, 1
        if label in {"verified_partial", "incompatible", "judged_nonrelevant"}:
            return 0, 0
        return 0, 1

    result = {}
    review_needed = defaultdict(set)
    for model, depths in all_results.items():
        base_name = "pretrained-0.6b" if model.endswith("0.6b") else "pretrained-4b"
        baseline = all_results.get(base_name)
        result[model] = {}
        for depth, scores in depths.items():
            eligible = {case: row for case, row in scores.items() if row["answerable"]}
            bounds = []
            for case, row in eligible.items():
                low, high = verdict(row)
                bounds.append((low, high))
                if low != high:
                    review_needed[case].add(row["ranking"][0])
            outcome = summary(list(scores.values()))
            outcome["source_supported_first"] = sum(a for a, _ in bounds)
            outcome["unresolved_first"] = sum(b - a for a, b in bounds)
            outcome["independently_reviewed_first"] = sum(
                (case, row["ranking"][0]) in human for case, row in scores.items())
            human_bounds = [verdict(row, False) for row in eligible.values()]
            outcome["original_plus_independent_bounds_at_1"] = [sum(bound[index] for bound in human_bounds)
                                                                for index in (0, 1)]
            if baseline and model != base_name:
                reference = {case: row for case, row in baseline[depth].items() if row["answerable"]}
                outcome["paired_vs_pretrained"] = paired(reference, eligible)
                for name, use_provisional in (("provisional_paired_effect", True),
                                               ("original_plus_independent_paired_effect", False)):
                    lo = hi = supported = 0
                    for case, old_row in reference.items():
                        new_row = eligible[case]
                        if old_row["ranking"][0] != new_row["ranking"][0]:
                            a, b = verdict(old_row, use_provisional)
                            c, d = verdict(new_row, use_provisional)
                            lo += c - b
                            hi += d - a
                            supported += c - a
                    outcome[name] = {"supported_delta": supported, "possible_delta_cases": [lo, hi]}
            result[model][str(depth)] = outcome
    replicates = [result[key]["20"]["known_full_at_1"] for key in ("ordinary-seed42", "ordinary-seed7", "ordinary-seed13")
                  if key in result]
    seed_summary = {"count": len(replicates), "mean_known_full_at_1": mean(replicates) if replicates else None,
                    "sample_sd_cases": stdev(replicates) if len(replicates) > 1 else None}
    for case, url in previous_pairs | added_audits.keys():
        if (case, url) not in human:
            review_needed[case].add(url)
    conversations = {row["id"]: row["queries"][0] for row in load("data/learning/development_open.json")["cases"]}
    conversations.update({case: row["conversation"] for case, row in old_packet.items()})
    packet = []
    for case, urls in sorted(review_needed.items(), key=lambda item: hashlib.sha256(item[0].encode()).hexdigest()):
        row = cohort[case]
        texts = dict(zip(row["ids"], row["texts"], strict=True))
        conversation = conversations.get(case, row["query"])
        packet.append({"case": case, "conversation": conversation, "sources": [
            {"url": url, "archived_selected_passage": texts[url]} for url in sorted(urls)]})
    if write_packet:
        write(RAW / "final_augmented_blind_review.json", {
            "status": "Independent review pending. Model identities, ranks and expected labels are withheld.",
            "batches": [packet[i:i+8] for i in range(0, len(packet), 8)],
        })
    return {"systems": result, "replication": seed_summary, "provisional_source_audit": dict(Counter(audits.values())),
            "followup_top_source_audit": dict(Counter(added_audits.values())),
            "independent_judgments": len(human), "blind_worklist": {
        "cases": len(packet), "pairs": sum(len(row["sources"]) for row in packet), "original_pairs": len(previous_pairs),
        "added_pairs": sum((row["case"], src["url"]) not in previous_pairs for row in packet for src in row["sources"]),
    }}


def graded_procis_ndcg(ranking, qrels):
    def dcg(grades):
        return sum((2**grade - 1) / math.log2(i+2) for i, grade in enumerate(grades[:10]))
    return dcg([qrels.get(doc, 0) for doc in ranking]) / dcg(sorted(qrels.values(), reverse=True))


def external_results(require_complete):
    result = {}
    predictions = {}
    natural_pool = None
    for cohort_name, raw, scope in (("freshstack", "final_freshstack.json", "fixed"),
                                    ("procis", "final_procis_natural.json", "procis"),
                                    ("procis-opener", "final_procis_opener.json", "procis")):
        path = RAW / raw
        cohort = {r["id"]: r for r in load(path)[scope]}
        if scope == "procis":
            pool = {case: (row["ids"], row["texts"], row["published_qrels"]) for case, row in cohort.items()}
            if natural_pool is not None and pool != natural_pool:
                raise ValueError("The ProCIS opener comparison uses different articles or relevance judgments")
            natural_pool = pool
        fingerprint = plan_hash(path)
        results = {"bm25": {
            row["id"]: evaluate_ranking(row, row["ids"], BM25(dict(zip(row["ids"], row["texts"], strict=True))).score(row["query"]))
            for row in cohort.values()}}
        for tag in EXTERNAL_TAGS:
            if cohort_name == "procis-opener" and "4b" not in tag:
                continue
            path = ROOT / OUT / f"final-{cohort_name}-{tag}-eval.json"
            if not path.is_file():
                if require_complete:
                    raise ValueError(f"Missing external prediction {path.name}")
                continue
            _, tested = checked_results(path, cohort, fingerprint)
            if tested.keys() != cohort.keys():
                raise ValueError(f"Missing external cases for {tag} and {cohort_name}")
            results[tag] = tested
        predictions[cohort_name] = results
        result[cohort_name] = {}
        for tag, rows in results.items():
            aggregate = summary(list(rows.values()))
            if scope == "procis":
                aggregate["graded_target_ndcg_at_10"] = mean(
                    graded_procis_ndcg(row["ranking"], cohort[case]["published_qrels"]) for case, row in rows.items())
            if tag in {"ordinary-4b", "partial-4b", "hard-4b", "trained-compact"}:
                ref = results.get("base-compact" if tag == "trained-compact" else "base-4b")
                if ref:
                    aggregate["paired_vs_base"] = paired(ref, rows)
            result[cohort_name][tag] = aggregate
    result["speaker_context"] = {
        tag: paired(predictions["procis-opener"][tag], rows)
        for tag, rows in predictions["procis"].items() if tag in predictions["procis-opener"]}
    result["uncapped_speaker_context"] = uncapped_speaker_results(require_complete)
    result["procis_specialized"] = specialized_procis_results(predictions["procis"].get("base-compact"), require_complete)
    return result


def specialized_procis_results(pretrained, require_complete):
    plan = RAW / "final_procis_natural.json"
    cohort = {row["id"]: row for row in load(plan)["procis"]}
    fingerprint = plan_hash(plan)
    result = {}
    scores = {"pretrained-compact": pretrained} if pretrained else {}
    holdout_posts = {case.rsplit("-", 1)[0] for case in cohort}
    holdout_titles = {title for row in cohort.values() for title in row["ids"]}
    membership = None
    for arm in ("original", "ordinary", "collective"):
        tag = f"procis-{arm}"
        path = ROOT / OUT / f"final-procis-specialized-{arm}-eval.json"
        if not path.is_file():
            if require_complete:
                raise ValueError(f"Missing specialized ProCIS prediction {path.name}")
            continue
        run, rows = checked_results(path, cohort, fingerprint)
        train = load(PREVIOUS / f"{tag}-train.json")
        checkpoint = train["checkpoints"][-1]
        config = run["config"]
        if (rows.keys() != cohort.keys() or not train["completed"] or checkpoint["step"] != 60
                or config["context"] != 512 or config["scope"] != "procis"
                or config["adapter"] != checkpoint["adapter"] or run["revision"] != train["revision"]):
            raise ValueError(f"Unexpected specialist model or incomplete set for {arm}")
        groups = [group for update in train["schedule"] for group in update]
        inventory = Counter(json.dumps(group, sort_keys=True) for group in groups)
        titles = {title for group in groups for title in group["ids"]}
        if (len(groups) != 180 or (membership is not None and membership != inventory)
                or holdout_titles & titles or holdout_posts & {g["case"] for g in groups}):
            raise ValueError(f"Unmatched or overlapping ProCIS training groups for {arm}")
        membership = inventory
        result[arm] = {**summary(list(rows.values())), "graded_target_ndcg_at_10": mean(
            graded_procis_ndcg(row["ranking"], cohort[case]["published_qrels"]) for case, row in rows.items()),
            "checkpoint_sha256": checkpoint["sha256"],
            "training_groups": len(groups), "distinct_training_titles": len(titles),
            "paired": {name: paired(reference, rows) for name, reference in scores.items()}}
        scores[arm] = rows
    return result


def uncapped_speaker_results(require_complete):
    result = {}
    views = (("full", "final_procis_natural.json"), ("opener", "final_procis_opener.json"))
    for arm in ("base-4b", "ordinary-4b"):
        scores, totals = {}, {}
        for view, plan in views:
            path = ROOT / OUT / f"final-procis-uncapped-{view}-{arm}-eval.json"
            if not path.is_file():
                if require_complete:
                    raise ValueError(f"Missing uncapped ProCIS prediction {path.name}")
                continue
            plan_path = RAW / plan
            cohort = {row["id"]: row for row in load(plan_path)["procis"]}
            run, rows = checked_results(path, cohort, plan_hash(plan_path))
            config = run["config"]
            if (rows.keys() != cohort.keys() or run["truncated"] or run["queries_truncated"]
                    or config["context"] != 2048 or config["procis_query_limit"] != 0):
                raise ValueError(f"The uncapped ProCIS input was incomplete or truncated in {path.name}")
            scores[view] = rows
            totals[view] = {**summary(list(rows.values())), "graded_target_ndcg_at_10": mean(
                graded_procis_ndcg(row["ranking"], cohort[case]["published_qrels"]) for case, row in rows.items())}
        if len(scores) == 2:
            result[arm] = {**totals, "paired_full_vs_opener": paired(scores["opener"], scores["full"])}
    return result


def context_results(require_complete):
    path = RAW / "completion_evaluation.json"
    cohort = {row["id"]: row for row in load(path)["context"]}
    fingerprint = plan_hash(path)
    result = {}
    for method in ("partial-compact", "reversal-control-4b", "final-partial-4b"):
        pairs = []
        groups = {}
        adapter = "local-4070-partial-4b" if method == "final-partial-4b" else method
        expected_adapter = (RAW / "completion_adapters" / adapter / "50").as_posix()
        for context in (512, 1024):
            path = ROOT / OUT / f"final-context-{method}-{context}-eval.json"
            if not path.is_file():
                if require_complete:
                    raise ValueError(f"Missing context prediction {path.name}")
                continue
            run, tested = checked_results(path, cohort, fingerprint)
            if (tested.keys() != cohort.keys() or run["config"]["context"] != context
                    or run["config"]["adapter"] != expected_adapter or run["config"]["scope"] != "context"):
                raise ValueError(f"Incomplete context files for {method}")
            pairs.append(tested)
            groups[str(context)] = {**summary(list(tested.values())), "evidence_visible": run["evidence_visible"],
                                    "evidence_total": run["evidence_total"], "truncated": run["truncated"]}
        if len(pairs) == 2:
            if groups["512"]["evidence_total"] != groups["1024"]["evidence_total"]:
                raise ValueError(f"Different evidence anchors across context lengths for {method}")
            groups["paired_1024_vs_512"] = paired(*pairs)
        if groups:
            result[method] = groups
    return result


def fixed_replication(require_complete):
    plan = RAW / "learning_evaluation_plan.json"
    cohort = {row["id"]: row for row in load(plan)["fixed"]}
    fingerprint = plan_hash(plan)
    _, baseline = checked_results(PREVIOUS / "fixed-pretrained-4b-eval.json", cohort, fingerprint)
    result = {"pretrained": summarize_fixed(baseline)}
    membership = None
    for seed in (42, 7, 13):
        tag = "reversal-control-4b" if seed == 42 else f"final-ordinary-4b-seed{seed}"
        score_file = PREVIOUS / f"fixed-{tag}-eval.json" if seed == 42 else OUT / f"{tag}-eval.json"
        train_file = PREVIOUS / f"{tag}-train.json"
        if not all((ROOT / path).is_file() for path in (score_file, train_file)):
            if require_complete:
                raise ValueError(f"Missing fixed scores or training manifest for seed {seed}")
            continue
        train = load(train_file)
        config = train["config"]
        gradient_updates = sum(math.isfinite(row["gradient_norm"]) and row["gradient_norm"] > 0 for row in train["steps"])
        if (not train["completed"] or train["planned_steps"] != 50 or len(train["steps"]) != 50
                or config["seed"] != seed or (config.get("cohort_seed") or seed) != 42
                or config["source"] != "technical" or config["policy"] != "verified"
                or config["variant"] != "ordinary-reversal" or config.get("objective", "graded") != "graded"
                or gradient_updates != 50):
            raise ValueError(f"Different control training protocol for seed {seed}")
        groups = Counter(json.dumps(row, sort_keys=True) for update in train["schedule"] for row in update)
        if groups.total() != 100 or (membership is not None and groups != membership):
            raise ValueError(f"Different training group membership for seed {seed}")
        membership = groups
        run, scores = checked_results(score_file, cohort, fingerprint)
        checkpoint = train["checkpoints"][-1]
        if run["config"]["adapter"] != checkpoint["adapter"] or run["revision"] != train["revision"]:
            raise ValueError(f"Fixed evaluation did not use the final checkpoint for seed {seed}")
        adapter = Path(checkpoint["adapter"]) / "adapter_model.safetensors"
        if require_complete and plan_hash(adapter) != checkpoint["sha256"]:
            raise ValueError(f"Local checkpoint hash mismatch for seed {seed}")
        result[f"seed{seed}"] = {**summarize_fixed(scores), "paired_vs_pretrained": {
            split: paired({case: r for case, r in baseline.items() if r["split"] == split},
                          {case: r for case, r in scores.items() if r["split"] == split})
            for split in ("legacy", "expanded")},
            "checkpoint_sha256": checkpoint["sha256"], "training_groups": groups.total(),
            "training_updates": len(train["steps"]), "nonzero_gradient_updates": gradient_updates,
            "train_seconds": train["seconds"], "training_peak_mib": train["peak_mib"]}
    return result


def summarize_fixed(predictions):
    return {split: summary([row for row in predictions.values() if row["split"] == split])
            for split in ("legacy", "expanded")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    write(OUT / "final_comparisons.json", {"worker_open": open_results(args.complete),
                                          "trained_context": context_results(args.complete),
                                          "fixed_replication": fixed_replication(args.complete),
                                          "external": external_results(args.complete)})


if __name__ == "__main__":
    main()
