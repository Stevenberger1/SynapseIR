"""Evidence validation and bounded retrieval experiments for CollectiveIR."""

import hashlib
import json
import math
import platform
import random
import re
import time
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RUN = Path("experiments/revised")
VARIANTS = ("consolidated", "single", "multi", "noisy", "rotated", "dominant")


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def write(path, data):
    target = ROOT / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def tokens(text):
    return re.findall(r"[\w]+", text.casefold())


class BM25:
    def __init__(self, texts):
        self.counts = {doc: Counter(tokens(text)) for doc, text in texts.items()}
        self.lengths = {doc: counts.total() for doc, counts in self.counts.items()}
        self.avg = mean(self.lengths.values()) or 1
        self.df = Counter(term for counts in self.counts.values() for term in counts)

    def score(self, query):
        terms = set(tokens(query)) & self.df.keys()
        size = len(self.counts)
        idf = {t: math.log1p((size - self.df[t] + 0.5) / (self.df[t] + 0.5)) for t in sorted(terms)}
        scores = {}
        for doc, counts in self.counts.items():
            norm = 1.2 * (0.25 + 0.75 * self.lengths[doc] / self.avg)
            scores[doc] = sum(weight * (2.2 * counts[t]) / (counts[t] + norm) for t, weight in idf.items())
        return scores


def order(scores):
    return sorted(scores, key=lambda doc: (-scores[doc], doc))


def rrf(score_sets, k=60):
    scores = Counter()
    for score_set in score_sets:
        for rank, doc in enumerate(order(score_set), 1):
            scores[doc] += 1 / (k + rank)
    return dict(scores)


def conversation(scenario, variant):
    turns = scenario.get("turns") or [
        {"speaker": i % 4, "text": text}
        for i, text in enumerate([scenario["topic"], *scenario["messages"]])
    ]
    if variant == "consolidated":
        return scenario.get("consolidated") or " ".join(turn["text"] for turn in turns)
    names = ["Dana", "Amir", "Noa", "Lior"]
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported presentation: {variant}")
    speaker_map = {
        "single": (0, 0, 0, 0), "rotated": (2, 3, 0, 1), "dominant": (0, 0, 0, 3),
    }.get(variant, (0, 1, 2, 3))
    speaker_turns = [
        f"{names[speaker_map[turn['speaker']]]}: {turn['text']}"
        for turn in turns
    ]
    if variant == "noisy":
        speaker_turns[1:1] = ["Dana: I'll move the planning call to Thursday.",
                              "Dana: I'll update the shared notes afterward."]
    return "\n".join(speaker_turns)


def evidence_span(text, phrase):
    if not phrase.strip():
        raise ValueError("Evidence must contain text")
    pattern = r"\s+".join(re.escape(word) for word in phrase.split())
    match = re.search(pattern, text)
    if match is None:
        raise ValueError(f"Evidence missing: {phrase}")
    return {"start": match.start(), "end": match.end(), "text": match[0]}


def annotation(requirements, doc, coverage):
    cells = {}
    for requirement in requirements:
        claim = coverage[requirement].get(doc["id"])
        if claim is None:
            cells[requirement] = {"label": "unknown"}
            continue
        label, phrase, *scopes = claim if isinstance(claim, list) else ["supported", claim]
        if label not in {"supported", "contradicted"}:
            raise ValueError(f"Invalid evidence label: {label}")
        cells[requirement] = {
            "label": label, "scopes": scopes, "evidence": evidence_span(doc["text"], phrase),
        }
    supported = [cell for cell in cells.values() if cell["label"] == "supported"]
    restricted = [set(cell["scopes"]) for cell in supported if cell["scopes"]]
    common = set.intersection(*restricted) if restricted else set()
    joint = len(supported) == len(cells) and (not restricted or bool(common))
    return {
        "cells": cells, "joint": joint, "supported": len(supported),
        "joint_scopes": sorted(common) if joint else [],
        "contradicted": sum(c["label"] == "contradicted" for c in cells.values()),
        "same_domain": False,
    }


def get_pilot():
    config = load("configs/pilot.json")
    rows = load("data/processed/documents.json")
    docs = {doc["id"]: doc for doc in rows}
    if len(docs) != len(rows):
        raise ValueError("Duplicate document IDs")
    coverage = load("configs/coverage.json")
    scenarios = config["scenarios"]
    annotations = {}
    for scenario in scenarios:
        needs = scenario["requires"]
        if not 2 <= len(needs) <= 5 or len(set(needs)) != len(needs):
            raise ValueError(f"Invalid requirements for {scenario['id']}")
        judgments = {}
        for doc_id, doc in docs.items():
            judgment = annotation(needs, doc, coverage)
            judgment["same_domain"] = scenario["domain"] == doc["domain"]
            judgments[doc_id] = judgment
        annotations[scenario["id"]] = judgments
    return config, docs, scenarios, annotations


def select_negatives(judgments, scores, count, seed):
    known_negative = [d for d in order(scores) if not judgments[d]["joint"]]
    relevant = [d for d in known_negative if judgments[d]["same_domain"]]
    random_pool = sorted(set(known_negative) - set(relevant))
    partial = [
        d for d in relevant
        if 0 < judgments[d]["supported"] < len(judgments[d]["cells"])
    ]
    n2 = partial[:count]
    n3 = balanced_subset(judgments, scores, partial, n2)
    return {
        "N0": random.Random(seed).sample(random_pool, min(count, len(random_pool))),
        "N1": relevant[:count], "N2": n2, "N3": n3,
        "N4": [d for d in relevant if judgments[d]["supported"] == len(judgments[d]["cells"])],
    }


def balanced_subset(judgments, scores, candidates, control):
    """Optimize the entire subset while matching the control's strata counts exactly."""
    if not control:
        return []
    requirements = tuple(judgments[control[0]]["cells"])

    def misses(doc):
        return tuple(int(judgments[doc]["cells"][r]["label"] != "supported") for r in requirements)

    strata = Counter((sum(misses(doc)), judgments[doc]["contradicted"]) for doc in control)
    stratum_ids = list(strata)
    quotas = tuple(strata[s] for s in stratum_ids)
    # Keep the most lexically difficult subset for each feasible quota and exposure vector.
    states = {((0,) * len(quotas), (0,) * len(requirements)): (0.0, ())}
    for doc in candidates:
        mask = misses(doc)
        stratum = (sum(mask), judgments[doc]["contradicted"])
        if stratum not in strata:
            continue
        index = stratum_ids.index(stratum)
        for (counts, exposure), (difficulty, selected) in list(states.items()):
            if counts[index] >= quotas[index]:
                continue
            updated = counts[:index] + (counts[index] + 1,) + counts[index + 1:]
            exposures = tuple(a + b for a, b in zip(exposure, mask))
            key = (updated, exposures)
            candidate = (difficulty + scores[doc], (*selected, doc))
            if key not in states or candidate[0] > states[key][0]:
                states[key] = candidate
    feasible = [
        (sum(v > 0 for v in exposure), -sum(v * v for v in exposure), difficulty, selected)
        for (counts, exposure), (difficulty, selected) in states.items() if counts == quotas
    ]
    if not feasible:
        raise ValueError("Candidate pool cannot match the control's missing/contradiction quotas")
    return list(max(feasible)[-1])


def evaluate(ranking, judgments):
    positives = {doc for doc, j in judgments.items() if j["joint"]}
    requirements = len(next(iter(judgments.values()))["cells"]) if judgments else 0
    head = judgments[ranking[0]] if ranking else None
    partial = {doc for doc, j in judgments.items() if 0 < j["supported"] < requirements}
    positions = {doc: i for i, doc in enumerate(ranking)}
    present_pairs = [(p, n) for p in positives & positions.keys() for n in partial & positions.keys()]

    def gain(judgment):
        return requirements + 1 if judgment["joint"] else min(judgment["supported"], requirements - 1)

    def dcg(grades):
        return sum((2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades[:10]))

    ideal = dcg(sorted((gain(j) for j in judgments.values()), reverse=True))
    return {
        "known_positives": len(positives),
        "full_at_1": int(bool(ranking and ranking[0] in positives)) if positives else None,
        "full_hit_at_5": int(bool(positives.intersection(ranking[:5]))) if positives else None,
        "candidate_recall": len(positives.intersection(ranking)) / len(positives) if positives else None,
        **{f"recall_at_{k}": len(positives.intersection(ranking[:k])) / len(positives) if positives else None
           for k in (1, 3, 5)},
        "partial_accuracy": mean(positions[p] < positions[n] for p, n in present_pairs) if present_pairs else None,
        "partial_pairs": len(present_pairs),
        "coverage_at_1": head["supported"] / requirements if head else None,
        "contradiction_at_1": int(head["contradicted"] > 0) if head else None,
        "ndcg_at_10": dcg([gain(judgments[doc]) for doc in ranking]) / ideal if ideal else None,
        "top_misses": {r: c["label"] for r, c in head["cells"].items() if c["label"] != "supported"} if head else {},
        "top_joint_failure": bool(head and head["supported"] == requirements and not head["joint"]),
    }


def summarize(predictions):
    groups = {}
    for row in predictions:
        groups.setdefault((row["method"], row["variant"]), []).append(row)
    keys = ("full_at_1", "full_hit_at_5", "candidate_recall", "recall_at_1", "recall_at_3", "recall_at_5", "partial_accuracy",
            "coverage_at_1", "contradiction_at_1", "ndcg_at_10")
    return [
        {"method": method, "variant": variant, "scenarios": len(rows),
         **{k: mean(values) if (values := [r["metrics"][k] for r in rows if r["metrics"][k] is not None]) else None
            for k in keys},
         "mean_ms": mean(r["elapsed_ms"] for r in rows),
         "top_misses": Counter(f"{r}:{label}" for row in rows for r, label in row["metrics"]["top_misses"].items())}
        for (method, variant), rows in groups.items()
    ]


def main():
    config, docs, scenarios, annotations = get_pilot()
    index = BM25({doc_id: f"{doc['title']}\n{doc['text']}" for doc_id, doc in docs.items()})
    predictions, pools, negatives, review = [], {}, {}, []
    for scenario in scenarios:
        sid = scenario["id"]
        judgments = annotations[sid]
        for variant in VARIANTS:
            query = conversation(scenario, variant)
            start = time.perf_counter()
            scores = index.score(query)
            ranking = order(scores)[:config["pool_size"]]
            elapsed = (time.perf_counter() - start) * 1000
            predictions.append({"method": "bm25", "variant": variant, "scenario": sid, "ranking": ranking,
                                "scores": {d: scores[d] for d in ranking}, "elapsed_ms": elapsed,
                                "metrics": evaluate(ranking, judgments)})
            if variant != "multi":
                continue
            pools[sid] = ranking
            selections = select_negatives(judgments, scores, config["negative_count"], config["seed"])
            negatives[sid] = {
                method: {"ids": chosen, "requirement_exposure": Counter(
                    r for doc in chosen for r, c in judgments[doc]["cells"].items() if c["label"] != "supported"),
                    "strata": dict(Counter(
                        f"{len(judgments[d]['cells']) - judgments[d]['supported']}_missing/"
                        f"{judgments[d]['contradicted']}_contradicted" for d in chosen)),
                    "bm25": [scores[doc] for doc in chosen], "word_counts": [len(tokens(docs[doc]["text"])) for doc in chosen]}
                for method, chosen in selections.items()
            }
            # Stage-aware diagnostic using annotated requirement wording to isolate retrieval.
            start = time.perf_counter()
            oracle_scores = rrf([index.score(config["requirements"][need]) for need in scenario["requires"]])
            oracle = order(oracle_scores)[:config["pool_size"]]
            predictions.append({"method": "bm25-requirement-rrf", "variant": variant, "scenario": sid,
                                "ranking": oracle, "scores": {d: oracle_scores[d] for d in oracle},
                                "elapsed_ms": (time.perf_counter() - start) * 1000,
                                "metrics": evaluate(oracle, judgments)})
            reviewer_ids = sorted(docs)
            random.Random(f"{config['seed']}:{sid}").shuffle(reviewer_ids)
            review.append({"scenario": sid, "conversation": query,
                           "requirements": {r: config["requirements"][r] for r in scenario["requires"]},
                           "candidates": [{k: docs[d][k] for k in ("id", "title", "url", "text")} for d in reviewer_ids],
                           "annotations": []})
    manifest = {d: {k: v for k, v in row.items() if k != "text"} for d, row in docs.items()}
    write("data/manifests/corpus.json", manifest)
    write("data/manifests/splits.json", {
        "development": [s["id"] for s in scenarios], "train": [], "test": [],
        "scenario_groups": {s["id"]: s.get("parent", s["id"]) for s in scenarios},
        "test_status": "uncreated. Requires independently authored and reviewed source families.",
    })
    write("data/processed/coverage.json", annotations)
    write("data/processed/human_review.json", review)
    write(RUN / "bm25.json", {
        "config_sha256": hashlib.sha256((ROOT / "configs/pilot.json").read_bytes()).hexdigest(),
        "platform": platform.platform(), "python": platform.python_version(),
        "metrics": summarize(predictions), "predictions": predictions,
    })
    write(RUN / "candidates.json", pools)
    write(RUN / "negatives.json", negatives)
    print(f"Evaluated {len(scenarios)} scenarios against {len(docs)} documents")


if __name__ == "__main__":
    main()
