"""Acquire an auditable ProCIS slice and measure the partial-index baseline separately."""

import argparse
import json
import math
import zipfile
from itertools import islice
from statistics import mean

from scripts.audit import RangeArchive
from src.milestone import OUT
from src.pilot import BM25, order, write
from src.procis import prefix_before_turn

ARCHIVE_URL = "https://archive.org/download/procis/procis.zip"
OFFICIAL_CODE = "9b8bd6754eb9a8a20cbc7b2b6720fb16256dbec3"


def normalized_title(name):
    return name.replace("_", " ").strip().casefold()


def positive_links(record, cutoff):
    """Only weak labels from the withheld comment that do not occur earlier."""
    seen = {normalized_title(link) for comment in record["thread"][:cutoff - 1]
            for link in comment.get("wiki_links", [])}
    return {normalized_title(link) for link in record["thread"][cutoff - 1].get("wiki_links", [])} - seen


def npdcg(turns, cutoff=5):
    first = {}
    for i, (_, judgments) in enumerate(turns):
        for doc, rank in judgments:
            if rank > 0:
                first.setdefault(doc, (i, rank))

    def gain(ideal):
        seen = set()
        gains = []
        for i, (retrieved, judgments) in enumerate(turns):
            ranking = [d for d, _ in sorted(judgments, key=lambda p: -p[1])] if ideal else retrieved
            if not ranking:
                continue
            terms = []
            for position, doc in enumerate(ranking[:cutoff], 2):
                if doc in first and doc not in seen and i >= first[doc][0]:
                    turn, grade = first[doc]
                    seen.add(doc)
                    terms.append(grade / (math.log2(position) * math.log2(2 + i - turn)))
            gains.append(sum(terms))
        return mean(gains) if gains else 0

    normalizer = gain(True)
    return gain(False) / normalizer if normalizer else 0


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--wiki-rows", type=int, default=18000)
    cli.add_argument("--train-rows", type=int, default=2000)
    args = cli.parse_args()
    archive = RangeArchive(ARCHIVE_URL, 5374422886, budget=28 * 1024**2, block_size=1024**2)
    with zipfile.ZipFile(archive) as zipped:
        splits = {}
        for name, n in (("train", args.train_rows), ("dev", 300), ("future_dev", 300), ("test", 100)):
            with zipped.open(name + ".jsonl") as stream:
                splits[name] = [json.loads(line) for line in islice(stream, n)]
        labels = {normalized_title(label["wiki"]) for row in splits["test"] for label in row["annotations"]}
        wanted = set(labels)
        for name in ("train", "dev", "future_dev"):
            wanted.update(normalized_title(title) for row in splits[name] for title in row["wiki_links"])
        collection, wiki_seen = {}, 0
        with zipped.open("collection.jsonl") as stream:
            for line in islice(stream, args.wiki_rows):
                row = json.loads(line)
                wiki_seen += 1
                title = normalized_title(row["wiki"])
                if title in wanted or len(collection) < 350:
                    collection.setdefault(title, row["contents"])
    index = BM25(collection)
    predictions = []
    for row in splits["test"]:
        turns = []
        for target, comment in enumerate(row["thread"], 1):
            queries = prefix_before_turn(row, target)
            query = "\n".join(turn["text"] for turn in queries)
            judgments = [(normalized_title(r["wiki"]), r["score"]) for r in comment.get("annotations", [])
                         if normalized_title(r["wiki"]) in collection and r["score"] > 0]
            turns.append((order(index.score(query))[:5], judgments))
        if any(judgments for _, judgments in turns):
            predictions.append({"post_id": row["post"]["id"], "npdcg_at_5": npdcg(turns),
                                "wiki_rankings": [rank for rank, _ in turns]})
    training = []
    for row in splits["train"]:
        for target in range(1, len(row["thread"]) + 1):
            labels_here = sorted(positive_links(row, target) & collection.keys())
            prefix = prefix_before_turn(row, target)
            if labels_here:
                training.append({"post_id": row["post"]["id"], "target": target,
                                 "prefix": [entry["text"] for entry in prefix], "positive_titles": labels_here})
                break
    write("data/raw/procis_milestone.json", {"train_prefixes": training, "wikipedia": collection})
    write(OUT / "procis_slice.json", {
        "archive": ARCHIVE_URL, "official_code_revision": OFFICIAL_CODE, "downloaded_bytes": archive.transferred,
        "sampled_conversations": {split: len(rows) for split, rows in splits.items()},
        "wiki_rows_read": wiki_seen, "partial_index_size": len(collection), "matched_test_article_titles": len(labels & collection.keys()),
        "eligible_weak_train_prefixes": len(training), "test_posts_scored": len(predictions),
        "partial_index_npdcg_at_5": mean(p["npdcg_at_5"] for p in predictions) if predictions else None,
        "protocol": "Prefix-only BM25, always emit a shortlist. Judgments are restricted to the partial index.",
        "plans": {"P1": "original weak prefix/target pairs", "P2": "matched ordinary Wikipedia augmentation pending",
                  "P3": "matched collective-requirement Wikipedia augmentation pending"},
        "predictions": predictions,
    })
    print(f"Scored {len(predictions)} ProCIS test posts on a partial index and prepared {len(training)} weak training prefixes.")


if __name__ == "__main__":
    main()
