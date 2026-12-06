"""Compare provisional evidence labels with an independent NLI checkpoint."""

import argparse
import random
from collections import Counter

from .pilot import BM25, RUN, get_pilot, load, order, write


def main():
    import torch
    import transformers as tr

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=36, help="Maximum number of requirement/document cells.")
    args = parser.parse_args()
    if args.limit < 3 or torch.cuda.device_count() != 1:
        parser.error("Use one GPU and at least three cells")
    config, docs, scenarios, judgments = get_pilot()
    model_id, revision = load("configs/models.json")["deberta-nli"]
    tokenizer = tr.AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = tr.AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16,
    ).cuda().eval()
    groups = {label: [] for label in ("supported", "contradicted", "unknown")}
    seen = set()
    for scenario in scenarios:
        for doc_id, judgment in judgments[scenario["id"]].items():
            if not judgment["same_domain"]:
                continue
            for req, cell in judgment["cells"].items():
                key = (req, doc_id)
                if key in seen:
                    continue
                seen.add(key)
                groups[cell["label"]].append((req, doc_id, cell))
    counts, records = Counter(), []
    mapping = {"entailment": "supported", "contradiction": "contradicted", "neutral": "unknown"}
    with torch.inference_mode():
        rng = random.Random(config["seed"])
        for group in groups.values():
            selected = rng.sample(group, min(len(group), args.limit // len(groups)))
            for req, doc_id, cell in selected:
                doc = docs[doc_id]
                text = doc["text"]
                if "evidence" in cell:
                    anchor = cell["evidence"]
                    premise = text[max(0, anchor["start"] - 290):anchor["end"] + 290]
                else:
                    parts = {i: p for i, p in enumerate(text.split("\n\n")) if p.strip()}
                    premise = parts[order(BM25(parts).score(config["requirements"][req]))[0]]
                need = config["requirements"][req]
                hypothesis = "The documented solution can " + need[0].lower() + need[1:]
                inputs = tokenizer(doc["title"] + "\n" + premise, hypothesis, truncation="only_first",
                                   max_length=512, return_tensors="pt").to("cuda")
                logits = model(**inputs).logits[0].float()
                names = [mapping[model.config.id2label[i].casefold()] for i in range(len(logits))]
                probabilities = dict(zip(names, logits.softmax(0).tolist()))
                prediction = max(probabilities, key=probabilities.get)
                counts[f"{cell['label']} -> {prediction}"] += 1
                records.append({"requirement": req, "document": doc_id, "curated": cell["label"],
                                "hypothesis": hypothesis,
                                "nli": prediction, "source_excerpt": premise, "probabilities": probabilities})
    write(RUN / "label_audit.json", {
        "model": model_id, "revision": revision,
        "agreement": sum(row["curated"] == row["nli"] for row in records) / len(records),
        "cells": len(records), "confusion": dict(counts), "records": records,
        "method": "Stratified excerpt-level screening. Curated labels supply evidence excerpts when available.",
    })


if __name__ == "__main__":
    main()
