"""Summarize paired accuracy experiments and create reviewable local manifests."""

from collections import Counter, defaultdict
from math import log2
from pathlib import Path
from statistics import mean

from src.accuracy_train import inputs, summary
from src.pilot import ROOT, load, write

OUT = Path("experiments/accuracy")


def ndcg(ranking, positives):
    gains = sum(1 / log2(index + 2) for index, doc in enumerate(ranking[:10]) if doc in positives)
    ideal = sum(1 / log2(index + 2) for index in range(min(10, len(positives))))
    return gains / ideal


def fixed_summary(result, rows, lookup):
    """Recover metrics for the early artifacts that predate per-case nDCG reporting."""
    if "ndcg_at_10" in result:
        return result
    answerable = [row for row in rows.values() if lookup[row["scenario"]]["positive_ids"]]
    scores = []
    partial_accuracy = []
    for row in answerable:
        case = lookup[row["scenario"]]
        positives = case["positive_ids"]
        scores.append(ndcg(row["ranking"], positives))
        partials = [doc for doc, labels in case.get("judgments", {}).items()
                    if not labels["joint"] and labels["supported"]]
        if partials:
            partial_accuracy.append(mean(row["scores"][pos] > row["scores"][neg]
                                         for pos in positives for neg in partials))
    return {**result, "ndcg_at_10": mean(scores) if scores else None,
            "partial_ranking_accuracy": mean(partial_accuracy) if partial_accuracy else None}


def main():
    data, docs, dev = inputs()
    lookup = {r["id"]:r for _,r in dev}
    lookup.update({row["id"]:row for row in load("data/accuracy/authored_challenge.json")["cases"]})
    result = {"fixed":{},"retrieval":{},"open":{}}
    pooled = defaultdict(set)
    priority = defaultdict(set)
    extended = load("data/raw/accuracy_extended_technical.json")
    write("data/accuracy/runtime_label_manifest.json", {
        "status": "Machine judgments derived from executable, versioned API contracts. Independent human review pending.",
        "requirements": {key: value for key, value in extended["requirements"].items()
                         if key.startswith(("api19:", "numeric:"))},
        "cases": [{key: row[key] for key in ("id", "requirements", "candidate_ids", "positive_ids", "judgments")}
                  for row in [*extended["train"], *(case for cases in extended["evaluation"].values() for case in cases)]
                  if row.get("generation") in {"runtime_api_contract", "authored_api_challenge"}],
    })
    for file in sorted((ROOT/OUT).glob("*.json")):
        artifact = load(file)
        if "predictions" in artifact and "exact_hit_at_10" in artifact.get("summary",{}):
            if file.stem.startswith("open-"):
                by_group = defaultdict(list)
                for row in artifact["predictions"]:
                    by_group[row["group"]].append(row)
                    if row["states"][0] in {"version_alias", "unjudged"}:
                        priority[row["scenario"]].add(row["urls"][0])
                result["open"][file.stem] = {**artifact["summary"], "exact_hit_at_5":
                    sum("positive" in row["states"][:5] for row in artifact["predictions"]),
                    "groups": {group: {"cases": len(rows), "exact_hit_at_1":
                                       sum(row["states"][0] == "positive" for row in rows)}
                               for group, rows in by_group.items()}}
            else:
                result["retrieval"][file.stem] = artifact["summary"]
            for row in artifact["predictions"]:
                pooled[row["scenario"]].update(url for url,status in zip(row["urls"][:5],row["states"][:5],strict=True)
                                               if status in {"version_alias","unjudged"})
        if "config" not in artifact or file.stem.startswith("open-"):
            continue
        measurements = artifact.get("checkpoints",[artifact])
        for run in measurements:
            rows = {r["scenario"]:r for r in run["predictions"]}
            reversals = []
            for a,b in [("read-scalar","check-type"),("authored-split-gap","authored-split-fraction"),
                        ("union-forward-fill","asof-earlier")]:
                if a in rows and b in rows and set(lookup[a]["positive_ids"]).isdisjoint(lookup[b]["positive_ids"]):
                    reversals.append(rows[a]["full_at_one"] and rows[b]["full_at_one"])
            paraphrases = []
            a, b = "authored-split-gap", "authored-split-revised"
            if a in rows and b in rows:
                paraphrases.append(rows[a]["ranking"][0] == rows[b]["ranking"][0])
            configuration = None
            if {"asof-earlier", "asof-revision"} <= rows.keys():
                configuration = all(rows[key]["full_at_one"] for key in ("asof-earlier", "asof-revision"))
            run_name = file.stem if "epoch" not in run else f"{file.stem}-epoch-{run['epoch']}"
            result["fixed"][run_name] = {"scores":fixed_summary(run["summary"], rows, lookup),"groups":run["groups"],
                "paired_reversals":[sum(reversals),len(reversals)],"paraphrase_stability":[sum(paraphrases),len(paraphrases)],
                "correct_same_api_after_configuration_change":configuration,
                "actual_groups":len(artifact.get("schedule",[])),"candidate_exposures":artifact.get("exposures"),
                "flip_exposures":sum(r[2] for r in artifact.get("schedule",[])),
                "training_seconds":run.get("training_seconds"),"loss":run.get("loss"),
                "peak_mib":artifact.get("peak_mib"),"runtime_seconds":artifact.get("seconds")}
    for name, compare_name in (("baseline-4b","graded-4b-epoch-1"),("baseline-compact","graded-compact-epoch-1")):
        if name in result["fixed"] and compare_name in result["fixed"]:
            result["fixed"][compare_name]["paired_reference"]=name
    write(OUT/"summary.json",result)
    legacy = {r["id"]:r for rows in data["evaluation"].values() for r in rows}
    for filename, cases in (("blind_open_review.json", pooled), ("blind_open_priority.json", priority)):
        write(f"data/accuracy/{filename}", {"cases": [
            {"id": sid, "conversation": legacy[sid]["queries"][0], "candidate_urls": sorted(urls)}
            for sid, urls in sorted(cases.items())],
            "status": "Unjudged open candidates, including version aliases. No model order shown."})
    procis = load("data/raw/procis_milestone.json")
    participants = procis["train_prefixes"]
    post_ids = {r["post_id"] for r in participants}
    titles = Counter(title for r in participants for title in r["positive_titles"])
    write(OUT/"procis_audit.json",{"weak_prefixes":len(participants),"unique_conversation_families":len(post_ids),
        "positive_article_titles":len(titles),"available_wikipedia_articles":len(procis["wikipedia"]),
        "previous_trained_group_slots":69,"recommended_evaluation":"Adjudicate related article pools with scoreable incompatibility and no-answer cases before retraining.",
        "retrained":False})


if __name__=="__main__":
    main()
