"""Acquire the author-released QUEST train split and audit source differences."""

import hashlib
import json
from argparse import Namespace
from collections import Counter
from pathlib import Path
from statistics import median
from urllib.request import urlopen

from src.completion import OUT, experiment_plan
from src.pilot import ROOT, load, tokens, write

QUEST = "fc7ca40ba290bf9a9bd346d95f988795054acdfe"
QUEST_URL = f"https://huggingface.co/datasets/cmalaviya/quest/resolve/{QUEST}/train.jsonl"


def profile(source):
    args = Namespace(source=source, seed=42, groups=100 if source == "technical" else 0,
                     policy="verified", epochs=1, variant="standard", tag="source-audit")
    groups = [g for update in experiment_plan(args) for g in update]
    overlaps = []
    for group in groups:
        q = set(tokens(group.query))
        vals = []
        for text in group.texts:
            doc = set(tokens(text))
            vals.append(len(q & doc) / len(q | doc) if q or doc else 0.)
        pos = max(v for v, positive in zip(vals, group.positives, strict=True) if positive)
        neg = max(v for v, positive in zip(vals, group.positives, strict=True) if not positive)
        overlaps.append(pos - neg)
    return {"groups": len(groups), "distinct_passages": len({d for g in groups for d in g.ids}),
            "median_query_tokens": median(len(tokens(g.query)) for g in groups),
            "median_positive_minus_hard_negative_lexical_overlap": median(overlaps),
            "groups_where_negative_has_equal_or_higher_overlap": sum(v <= 0 for v in overlaps)}


def main():
    with urlopen(QUEST_URL, timeout=25) as file:
        raw = file.read()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(records) != 1307:
        raise ValueError("Expected exactly the pinned authors' training rows")
    raw_path = ROOT / "data/raw/completion_quest_train.jsonl"
    raw_path.write_bytes(raw)
    wiki = set(load("data/raw/procis_milestone.json")["wikipedia"])
    heldout = {t for row in load("data/learning/procis_development.json")["cases"] for t in row["candidate_titles"]}
    usable, domains, shapes = [], Counter(), Counter()
    for row in records:
        metadata = row["metadata"]
        if not metadata:
            continue
        domains[metadata.get("domain")] += 1
        shapes[metadata.get("template")] += 1
        relevance = metadata.get("relevance_ratings") or {}
        evidence = metadata.get("evidence_ratings") or {}
        titles = {title.casefold() for title in row["docs"]} & (wiki - heldout)
        if titles:
            usable.append({"matched_titles": len(titles),
                           "rated_titles": len({title.casefold() for title in relevance} & titles),
                           "has_partial_annotation": any("Partial" in labels for labels in evidence.values())})
    write(OUT / "source_audit.json", {
        "quest": {"train": len(records), "source": QUEST_URL, "sha256": hashlib.sha256(raw).hexdigest(),
                  "release_license_metadata": "Apache-2.0", "domains": domains, "condition_templates": shapes,
                  "local_document_overlap": len(usable),
                  "overlap_with_partial_evidence_annotation": sum(r["has_partial_annotation"] for r in usable),
                  "decision": "Retain the official train query and judgment split locally. No full Wikipedia dump or training reuse this run."},
        "multiconir": {"revision": "8091a3be52f21b61ea61b0185875baffa0da7246",
                       "source": "https://huggingface.co/datasets/Lux1997/MultiConIR_v2",
                       "release_license_metadata": None, "repository_license": "Apache-2.0",
                       "decision": "Published package has query, corpus and qrel files per domain but no separate training partition. Reserve it as a benchmark. Respect source terms by domain."},
        "freshstack": {"source": "https://huggingface.co/datasets/freshstack/queries-oct-2024", "license": "CC BY-SA 4.0",
                       "decision": "The five subject areas in this release are test splits."},
        "contextual_ai": {"source": "https://huggingface.co/datasets/ContextualAI/source-based-instructions",
                          "license": "CC BY-NC-SA 4.0", "decision": "Source-level compliance is relevant but this release is designed for evaluation and does not supply technical conjunctive ground truth."},
        "comparison_scope": "Lexical overlap and length are descriptive; sources differ in topical domain, documents per group, and label design.",
        "technical_profile": profile("technical"), "followir_profile": profile("followir"),
    })


if __name__ == "__main__":
    main()
