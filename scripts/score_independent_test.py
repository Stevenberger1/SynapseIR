"""Prepare unlabeled reranker input and score sealed predictions after review."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from scripts.summarize_final_checks import paired
from src.learning_evaluation import evaluate_ranking, summary
from src.pilot import load


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_cases(review_file, manifest_file):
    manifest = load(manifest_file)
    raw = review_file.read_bytes()
    if manifest["status"] != "frozen" or hashlib.sha256(raw).hexdigest() != manifest["source_file_sha256"]:
        raise ValueError("The independent review file does not match its freeze manifest")
    cases = json.loads(raw)["cases"]
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)) or len(ids) != manifest["independent_cases"] or sorted(ids) != manifest["case_ids"]:
        raise ValueError("The independent case inventory does not match its freeze manifest")
    return sorted(cases, key=lambda case: case["id"])


def blind_plan(cases):
    rows = []
    for case in cases:
        candidates = sorted(case["judgments"], key=lambda row: row["source_url"])
        ids = [row["source_url"] for row in candidates]
        rows.append({
            "id": case["id"], "query": case["conversation"], "family": case.get("resampling_cluster") or case["id"],
            "split": "independent", "ids": ids, "texts": [row["text"] for row in candidates],
            "answerable": False, "positives": [],
            "states": {url: {"state": "unjudged", "coverage": None} for url in ids},
        })
    return {"fixed": rows}


def evaluate(cases, plan, prediction, digest):
    if prediction["plan_sha256"] != digest or prediction["config"]["scope"] != "fixed":
        raise ValueError("Predictions were not made on this independent plan")
    scores = {row["id"]: row["scores"] for row in prediction["predictions"]}
    expected = {case["id"] for case in cases}
    if scores.keys() != expected or len(scores) != len(prediction["predictions"]):
        raise ValueError("Expected one prediction for every independent case")
    results = []
    for case, row in zip(cases, plan["fixed"], strict=True):
        positives = [r["source_url"] for r in case["judgments"] if r["joint"]]
        states = {}
        for candidate in case["judgments"]:
            cells = list(candidate["requirements"].values())
            supported = sum(cell["label"] == "supported" for cell in cells)
            state = "positive" if candidate["joint"] else "verified_partial"
            if not candidate["joint"] and any(cell["label"] == "contradicted" for cell in cells):
                state = "incompatible"
            elif not candidate["joint"] and any(cell["label"] == "unknown" for cell in cells):
                state = "unjudged"
            if candidate.get("verdict") in {"insufficient_evidence", "ambiguous_scope"}:
                state = "unjudged"
            states[candidate["source_url"]] = {"state": state, "coverage": supported / len(cells)}
        raw = scores[case["id"]]
        if raw.keys() != set(row["ids"]) or not all(math.isfinite(value) for value in raw.values()):
            raise ValueError(f"Incomplete or non-finite candidate scores for {case['id']}")
        labeled = {**row, "positives": positives, "states": states, "answerable": bool(positives)}
        results.append(evaluate_ranking(labeled, row["ids"], raw))
    unknown = sum(row["answerable"] and row["top_state"] == "unjudged" for row in results)
    known = sum(row["known_full_at_1"] for row in results)
    return {"plan_sha256": digest, "config": prediction["config"], "revision": prediction["revision"],
            "acceptance_threshold": 0, "answerable_rank_one_correct_bounds": [known, known + unknown],
            "metrics": summary(results), "predictions": results}


def compare_to_baseline(baseline, report):
    if baseline["plan_sha256"] != report["plan_sha256"]:
        raise ValueError("The baseline was scored on a different independent plan")
    left = {row["id"]: row for row in baseline["predictions"]}
    right = {row["id"]: row for row in report["predictions"]}
    if left.keys() != right.keys() or any(left[case]["answerable"] != row["answerable"] for case, row in right.items()):
        raise ValueError("The baseline was evaluated against different independent cases")
    answerable = {case for case, row in right.items() if row["answerable"]}
    if not answerable:
        return None
    effect = paired({case: row for case, row in left.items() if case in answerable},
                    {case: row for case, row in right.items() if case in answerable})
    lower = upper = 0
    for case in answerable:
        a, b = left[case], right[case]
        if a["ranking"][0] != b["ranking"][0]:
            lower += int(b["known_full_at_1"]) - int(a["known_full_at_1"] or a["top_state"] == "unjudged")
            upper += int(b["known_full_at_1"] or b["top_state"] == "unjudged") - int(a["known_full_at_1"])
    effect["possible_joint_delta_cases"] = [lower, upper]
    if len({right[case]["family"] for case in answerable}) < 2:
        effect["family_bootstrap_95"] = None
    discordant = effect["wins"] + effect["losses"]
    tail = sum(math.comb(discordant, i) for i in range(min(effect["wins"], effect["losses"]) + 1))
    return {**effect, "mcnemar_exact_two_sided": min(1.0, (2 * tail) / (2**discordant)),
            "baseline_config": baseline["config"]}


def main():
    from scripts.validation_registration import ARMS, checked_registry, registration_hash, verify_run

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "evaluate"))
    parser.add_argument("adjudicated", type=Path)
    parser.add_argument("freeze_manifest", type=Path)
    parser.add_argument("blinded_plan", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--baseline", type=Path, help="A scored report from the pre-registered baseline")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    checked_registry()
    manifest = load(args.freeze_manifest)
    if manifest.get("registration_sha256") != registration_hash():
        parser.error("The case freeze is missing the registered evaluation fingerprint")
    cases = frozen_cases(args.adjudicated, args.freeze_manifest)
    plan = blind_plan(cases)
    if args.mode == "prepare":
        output, payload = args.blinded_plan, plan
    else:
        if args.predictions is None or args.output is None or args.arm is None:
            parser.error("Use --arm, --predictions and --output for evaluation")
        if plan != load(args.blinded_plan) or fingerprint(args.blinded_plan) != manifest["blind_plan_sha256"]:
            parser.error("The scoring plan differs from the verified blind plan")
        output = args.output
        prediction = load(args.predictions)
        verify_run(prediction, args.arm)
        payload = evaluate(cases, plan, prediction, fingerprint(args.blinded_plan))
        payload["registered_arm"] = args.arm
        payload["source_file_sha256"] = manifest["source_file_sha256"]
        if args.baseline:
            baseline = load(args.baseline)
            if baseline.get("source_file_sha256") != payload["source_file_sha256"]:
                parser.error("The baseline must use the same sealed labels")
            payload["paired_vs_baseline"] = compare_to_baseline(baseline, payload)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
