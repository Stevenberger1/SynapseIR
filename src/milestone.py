"""Build leakage-separated provisional SynapseIR scenarios and fixed candidate pools."""

import hashlib
import itertools
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from .pilot import BM25, annotation, evaluate, load, order, select_negatives, tokens, write

DATA = Path("data/milestone")
OUT = Path("experiments/milestone")


def judgments_for(requirements, docs, coverage):
    return {d["id"]: {**annotation(requirements, d, coverage), "same_domain": True} for d in docs}


def template(topic, requirement_ids, requirements, seed, noisy=False):
    rng = random.Random(seed)
    shuffled = list(requirement_ids)
    rng.shuffle(shuffled)
    speakers = rng.sample(["Dana", "Amir", "Noa", "Lior", "Maya"], len(shuffled) + 1)
    turns = [f"{speakers[0]}: {topic}"]
    prompts = ("We need this capability. ", "For my part, this is essential. ", "Please include this. ")
    for i, key in enumerate(shuffled, 1):
        turns.append(f"{speakers[i]}: {prompts[rng.randrange(len(prompts))]}{requirements[key]}")
    if noisy:
        position = rng.randrange(1, len(turns))
        turns.insert(position, f"{speakers[0]}: I will put the remaining agenda items in the meeting notes.")
    return "\n".join(turns)


def visible_passage(doc, query, width=800, count=3):
    """Fetch generic lexical context from a whole page without judgment access."""
    text = doc["text"]
    step = width * 3 // 4
    windows = {i: text[i:i + width] for i in range(0, len(text), step)}
    if not windows:
        return doc["title"]
    best = sorted(order(BM25(windows).score(query))[:count])
    merged = []
    for start in best:
        end = min(start + width, len(text))
        if merged and start <= merged[-1][1]:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return doc["title"] + "\n\n" + "\n\n".join(text[start:end] for start, end in merged)


def difficulties(selections, scores, docs):
    result = {}
    for name in ("N1", "N2", "N3"):
        selected = selections[name]
        result[name] = {"mean_bm25": mean(scores[d] for d in selected) if selected else None,
                        "mean_words": mean(len(tokens(docs[d]["text"])) for d in selected) if selected else None}
    return result


def build():
    cfg = load("configs/milestone.json")
    prior = load("configs/pilot.json")
    requirements = {**prior["requirements"], **cfg["kubernetes_requirements"]}
    coverage = {**load("configs/coverage.json"), **cfg["kubernetes_coverage"]}
    coverage["classifier"]["BaggingClassifier"] = "A Bagging classifier."
    coverage["fit_parallel"]["BaggingClassifier"] = "The number of jobs to run in parallel for both :meth:`fit` and :meth:`predict`."
    coverage["oob_accuracy"]["BaggingClassifier"] = [
        "supported", "Whether to use out-of-bag samples to estimate the generalization error. Only available if bootstrap=True.",
        "bootstrap=True;oob_score=True",
    ]
    docs = {d["id"]: d for d in [*load("data/processed/documents.json"), *load(DATA / "source_documents.json")]}
    family = {d: ("development" if row["domain"] == cfg["dev_domain"] else "train") for d, row in docs.items()}
    train, dev, held = [], [], []
    existing = {tuple(sorted(s["requires"])) for s in prior["scenarios"]}
    for split, menus in (("train", cfg["training_menus"]), ("development", cfg["development_menus"])):
        for menu in menus:
            domain = menu.get("domain", cfg["dev_domain"])
            candidates = [d for d in docs.values() if d["domain"] == domain and family[d["id"]] == split]
            candidate_ids = [d["id"] for d in candidates]
            index = BM25({d["id"]: d["title"] + "\n" + d["text"] for d in candidates})
            required = menu.get("required", [])
            for size in (2, 3):
                for extra in itertools.combinations(menu["options"], size):
                    keys = tuple(sorted([*required, *extra]))
                    # Shorter and longer conversations within one case go in the same split.
                    key = f"{split}|{menu['topic']}|{'-'.join(keys)}"
                    identity = hashlib.sha256(key.encode()).hexdigest()[:12]
                    judgments = judgments_for(keys, candidates, coverage)
                    positives = sorted(d for d, j in judgments.items() if j["joint"])
                    if not positives:
                        continue
                    variants = [template(menu["topic"], keys, requirements, f"{cfg['seed']}:{identity}:{i}", bool(i))
                                for i in range(cfg["variants_per_training_scenario"] if split == "train" else 1)]
                    scores = index.score(variants[0])
                    chosen = select_negatives(judgments, scores, cfg["negative_count"], cfg["seed"])
                    case = {"id": identity, "domain": domain, "topic": menu["topic"], "requirements": list(keys),
                            "candidate_ids": candidate_ids, "positive_ids": positives, "judgments": judgments,
                            "queries": variants, "baseline_scores": scores}
                    if split == "development":
                        case["ranking"] = order(scores)
                        dev.append(case)
                        continue
                    if keys in existing:
                        continue
                    measure = difficulties(chosen, scores, docs)
                    complete = all(len(chosen[name]) == cfg["negative_count"] for name in ("N1", "N2", "N3"))
                    if not complete:
                        continue
                    lexical = [v["mean_bm25"] for v in measure.values()]
                    lengths = [v["mean_words"] for v in measure.values()]
                    match = max(lexical) - min(lexical) <= cfg["max_bm25_score_shift"]
                    match = match and max(lengths) <= min(lengths) * cfg["max_length_ratio"]
                    case.update(negatives=chosen, difficulty=measure, matched=match)
                    (train if match else held).append(case)
    return cfg, requirements, docs, train, dev, held


def main():
    cfg, reqs, docs, train, dev, excluded = build()
    training_ids = {d for s in train for d in s["candidate_ids"]}
    development_ids = {d for s in dev for d in s["candidate_ids"]}
    if training_ids & development_ids:
        raise ValueError("Training and development document groups overlap")
    if ({docs[d]["sha256"] for d in training_ids} & {docs[d]["sha256"] for d in development_ids}):
        raise ValueError("Identical document content across partitions")
    train_stats = {}
    for strategy in ("N1", "N2", "N3"):
        omitted, co_occurrence = Counter(), Counter()
        for case in train:
            for candidate in case["negatives"][strategy]:
                failed = [r for r, cell in case["judgments"][candidate]["cells"].items() if cell["label"] != "supported"]
                omitted.update(failed)
                co_occurrence.update("+".join(pair) for pair in itertools.combinations(failed, 2))
        train_stats[strategy] = {"negatives": sum(len(s["negatives"][strategy]) for s in train),
                                 "omissions": omitted, "co_occurrence": co_occurrence}
    diagnostics = {
        "train": len(train), "development": len(dev), "rejected_by_difficulty_caliper": len(excluded),
        "train_topic_groups": len({s["topic"] for s in train}),
        "development_topic_groups": len({s["topic"] for s in dev}),
        "train_with_multiple_positives": sum(len(s["positive_ids"]) > 1 for s in train),
        "n1_vs_n2_different": sum(set(s["negatives"]["N1"]) != set(s["negatives"]["N2"]) for s in train),
        "n2_vs_n3_different": sum(set(s["negatives"]["N2"]) != set(s["negatives"]["N3"]) for s in train),
        "exposure": train_stats,
    }
    write(DATA / "scenarios.json", {"seed": cfg["seed"], "requirements": reqs, "train": train,
          "development": dev, "final_test": [], "labels": "provisional capability judgments with source offsets"})
    write(DATA / "splits.json", {"training_document_ids": sorted(training_ids),
          "development_document_ids": sorted(development_ids), "final_test": [],
          "training": [s["id"] for s in train], "development": [s["id"] for s in dev],
          "holdout": "All Kubernetes workload pages and candidates, disjoint from the training technologies.",
          "independent_test_status": "Awaiting independently authored and reviewed data."})
    review_rows = []
    for s in dev:
        review_rows.append({"id": s["id"], "query": s["queries"][0],
                            "requirements": [reqs[r] for r in s["requirements"]],
                            "candidate_ids": sorted(s["candidate_ids"])})
    write(DATA / "review_packet.json", {"cases": review_rows,
          "documents": {d: {k: docs[d][k] for k in ("title", "url", "text")} for d in sorted(development_ids)}})
    write(OUT / "dataset_statistics.json", diagnostics)
    rows = [{"scenario": s["id"], "ranking": s["ranking"], "scores": s["baseline_scores"],
             "metrics": evaluate(s["ranking"], s["judgments"])} for s in dev]
    write(OUT / "bm25.json", {"mode": "BM25 whole-document, fixed provisional development candidates", "predictions": rows})
    print(f"Built {len(train)} train and {len(dev)} provisional development cases. "
          f"N2/N3 differ in {diagnostics['n2_vs_n3_different']} train cases.")


if __name__ == "__main__":
    main()
