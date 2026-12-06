"""Summarize paired development outcomes with grouped descriptive uncertainty."""

import random
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

from scripts.audit_qwen_failures import ROLLBACK
from src.milestone import DATA
from src.milestone_models import scores_artifact
from src.pilot import ROOT, annotation, load, write
from src.qwen_dataset import DATASET, PHASE
from src.qwen_mining import missing


def compare(reference, treatment, groups, seed=42):
    baseline = {r["scenario"]: r for r in reference["predictions"]}
    current = {r["scenario"]: r for r in treatment["predictions"]}
    if set(current) != set(baseline):
        raise ValueError("Paired evaluation case IDs differ")
    paired = defaultdict(list)
    recovered, regressions = [], []
    for sid in baseline:
        a, b = baseline[sid], current[sid]
        if set(a["ranking"]) != set(b["ranking"]):
            raise ValueError(f"Paired evaluation candidate pools differ for {sid}")
        old, new = a["metrics"]["full_at_1"], b["metrics"]["full_at_1"]
        if old is None or new is None:
            continue
        paired[groups[sid]].append(new - old)
        if old < new:
            recovered.append(sid)
        elif old > new:
            regressions.append(sid)
    buckets = list(paired.values())
    randomizer = random.Random(seed)
    draws = sorted(mean(v for group in randomizer.choices(buckets, k=len(buckets)) for v in group)
                   for _ in range(1000))
    return {"recovered": recovered, "regressions": regressions, "group_count": len(buckets),
            "rank_one_delta": mean(v for bucket in buckets for v in bucket),
            "descriptive_cluster_bootstrap_95": [draws[25], draws[974]]}


def describe_mining(scenarios, mined):
    train = {case["id"]: case for case in scenarios}
    arms = ("Q1", "Q2", "Q3", "Q4")
    comparisons = Counter()
    distributions = {arm: defaultdict(Counter) for arm in arms}
    patterns, cooccurrence, methods = Counter(), Counter(), defaultdict(Counter)
    for sid, sample in mined["selections"].items():
        case = train[sid]
        total = len(case["requirements"])
        partial = [doc for doc, judgment in case["judgments"].items() if 0 < judgment["supported"] < total]
        patterns[len({missing(case, doc) for doc in partial})] += 1
        methods[case["generation"]]["scenarios"] += 1
        methods[case["generation"]]["negative_above_every_positive"] += sample["diagnostics"]["model_false_positive"]
        methods[case["generation"]]["balanced_changes_selection"] += sample["Q2"] != sample["Q3"]
        for doc in partial:
            for pair in combinations(missing(case, doc), 2):
                cooccurrence[" + ".join(pair)] += 1
        for arm in arms:
            for doc in sample[arm]:
                judgment = case["judgments"][doc]
                dist = distributions[arm]
                dist["supported_of_total"][f"{judgment['supported']}/{total}"] += 1
                dist["contradictions"][judgment["contradicted"]] += 1
                dist["pretrained_rank"][1 + sample["diagnostics"]["rank"][doc]] += 1
                dist["single_requirement_near_miss"]["yes" if len(missing(case, doc)) == 1 else "no"] += 1
                dist["joint_scope_failure"]["yes" if judgment["supported"] == total else "no"] += 1
        for first, second in combinations(arms, 2):
            comparisons[f"{first}/{second}"] += len(set(sample[first]) & set(sample[second]))
    return {"training_cohort": len(train), "partial_failure_patterns_per_case": patterns,
            "partial_failure_cooccurrence": cooccurrence, "shared_document_slots": comparisons,
            "negative_distributions": distributions, "by_generation": methods}


def scope_sensitivity(dataset):
    docs = {d["id"]: d for d in load(DATA / "source_documents.json")}
    corrected = load("configs/milestone.json")["kubernetes_coverage"]
    corrected["rollback"]["kube-statefulset"] = ["supported", ROLLBACK, "rolling"]
    return [{**case, "judgments": {
        d: {**annotation(case["requirements"], docs[d], corrected), "same_domain": True}
        for d in case["candidate_ids"]}} for case in dataset["evaluation"]["unseen_kubernetes"]]


def abstention_diagnostic(results, cases):
    winners, withheld = [], []
    for row in results["predictions"]:
        positives = set(cases[row["scenario"]]["positive_ids"])
        alternatives = [d for d in row["ranking"] if d not in positives]
        if not positives or not alternatives:
            continue
        winners.append(row["scores"][row["ranking"][0]] > 0)
        withheld.append(row["scores"][alternatives[0]] > 0)
    return {"paired_cases": len(withheld), "accept_full_pool_at_positive_logit_gap": sum(winners),
            "accept_after_removing_every_known_positive": sum(withheld)}


def main():
    dataset = load(DATASET / "judged_cases.json")
    cases = {case["id"]: case for cases in dataset["evaluation"].values() for case in cases}
    groups = {case["id"]: (name, case["topic"]) for name, rows in dataset["evaluation"].items() for case in rows}
    reference = load(PHASE / "Q0-multiparty-first.json")
    consolidated_reference = load(PHASE / "Q0-consolidated-first.json")
    revised_cases = scope_sensitivity(dataset)

    def revised_metrics(artifact):
        scores = {r["scenario"]: r["scores"] for r in artifact["predictions"]}
        return scores_artifact(revised_cases, [scores[c["id"]] for c in revised_cases])["summary"]

    measurements = {}
    abstention = {}
    for p in sorted((ROOT / PHASE).glob("Q*.json")) + [ROOT / PHASE / "prompted_reference.json"]:
        if not p.exists():
            continue
        data = load(p)
        misses = {}
        for row in data["predictions"]:
            if row["metrics"]["full_at_1"] == 0:
                doc = row["ranking"][0]
                case = cases[row["scenario"]]
                misses[row["scenario"]] = {"top_document": doc, "positive_documents": case["positive_ids"],
                                           "unsatisfied_requirements": missing(case, doc)}
        predictions = {r["scenario"]: r["scores"] for r in data["predictions"]}
        split_metrics = {split: scores_artifact(cases, [predictions[c["id"]] for c in cases])["summary"]
                         for split, cases in dataset["evaluation"].items()}
        measurements[p.stem] = {
            **compare(reference, data, groups),
            "metrics": data["summary"], "groups": split_metrics, "errors": misses,
            "kubernetes_with_rollback_evidence": revised_metrics(data),
        }
        if p.stem in {"Q0-multiparty-first", "Q0-consolidated-first", "Q4-first"}:
            abstention[p.stem] = abstention_diagnostic(data, cases)
        if data.get("consolidated"):
            measurements[p.stem + "-consolidated"] = {
                **compare(reference, data["consolidated"], groups),
                "metrics": data["consolidated"]["summary"], "groups": data["consolidated"]["groups"],
                "kubernetes_with_rollback_evidence": revised_metrics(data["consolidated"]),
                "against_pretrained_consolidation": compare(consolidated_reference, data["consolidated"], groups),
            }
            if p.stem == "Q4-first":
                abstention[p.stem + "-consolidated"] = abstention_diagnostic(data["consolidated"], cases)
    write(PHASE / "paired_comparisons.json", {"reference": "Q0 multiparty", "method": (
        "Paired percentile bootstrap over development topic groups. Few correlated provisional groups; descriptive only."
    ), "measurements": measurements})
    write(PHASE / "mining_diagnostics.json", describe_mining(dataset["train"], load(PHASE / "mining-first.json")))
    write(PHASE / "abstention_diagnostic.json", {"method": (
        "Paired candidate withholding on fixed provisional judgments, using zero as an uncalibrated yes/no threshold. "
        "Ranks are unchanged for the retained candidates. These derived cases are not an independent no-answer split."
    ), "measurements": abstention})


if __name__ == "__main__":
    main()
