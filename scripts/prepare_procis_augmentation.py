"""Prepare equal-budget Wikipedia arms from verified illustrative article anchors."""

import argparse
import json
import zipfile
from itertools import islice

from scripts.audit import RangeArchive
from scripts.procis_milestone import ARCHIVE_URL, normalized_title
from src.milestone import OUT
from src.pilot import BM25, evidence_span, load, order, write

ANCHORS = {
    "cobol": [
        ("compiled English-like computer programming language designed for business use",
         "We want a compiled, English-like language designed for business applications."),
        ("primarily used in business, finance, and administrative systems",
         "I'd also like the reference to cover its use in finance and administration."),
    ],
    "zx spectrum": [
        ("8-bit personal home computer released in the United Kingdom in 1982",
         "I'm looking for an eight-bit home computer released in the UK in 1982."),
        ("It was manufactured in Dundee, Scotland",
         "The reference should identify the one manufactured in Dundee, Scotland."),
    ],
    "fibonacci number": [
        ("every number after the first two is the sum of the two preceding ones",
         "I need the integer sequence built by adding the previous two terms."),
        ("the sequence is extended by one more initial term: 0 , 1 , 1",
         "Use the description with zero and one as its usual starting values."),
    ],
    "approval voting": [
        ("single-winner electoral system", "We want a voting rule that chooses one winner."),
        ("approve\" of (i.e., select) any number of candidates",
         "Each voter should be able to select as many candidates as they like."),
    ],
}
ADDITIONAL = {
    "brainfuck": [("only eight simple commands", "I need an esoteric language limited to eight instructions."),
                  ("fully Turing-complete", "It should still be capable of general computation.")],
    "knapsack problem": [("each with a weight and a value", "Our items have separate weights and values."),
                          ("total value is as large as possible", "We must maximize the sum of values under a weight budget.")],
    "vacuum tube": [("between electrodes in an evacuated container", "It should control current inside an evacuated enclosure."),
                    ("thermionic emission of electrons", "Find an explanation of electrons emitted when heated.")],
    "drake equation": [("active, communicative extraterrestrial civilizations", "I want to estimate how many civilizations can communicate."),
                       ("mathematical product", "I need a formulation built from multiplying separate factors.")],
    "standard deviation": [("variation or dispersion of a set of data values", "We need a numerical measure of data spread."),
                           ("data points tend to be close to the mean", "Low values should reflect concentration around the mean.")],
    "proportional representation": [("reflected proportionately in the elected body", "We want representation to follow the electorate's shares."),
                    ("all votes contribute to the result", "Specify the rationale for counting votes beyond a local plurality winner.")],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    data = load("data/raw/procis_milestone.json")
    wiki = data["wikipedia"]
    archive = RangeArchive(ARCHIVE_URL, 5374422886, budget=4 * 1024**2, block_size=1024**2)
    with zipfile.ZipFile(archive) as zipped, zipped.open("test.jsonl") as stream:
        heldout = {normalized_title(j["wiki"]) for line in islice(stream, 100)
                   for j in json.loads(line)["annotations"]}
    if args.expanded:
        from scripts.prepare_procis_learning import CHALLENGES, HARDER
        heldout.update(d for _, title, _, negatives in (*CHALLENGES, *HARDER) for d in (title, *negatives))

    original = [row for row in data["train_prefixes"] if not set(row["positive_titles"]) & heldout]
    index = BM25({title: text[:12000] for title, text in wiki.items() if title not in heldout})
    arms = {k: [] for k in ("P1", "P2", "P3")}
    provenance = []
    reserved = set()
    excluded = {}
    for title, anchors in (ANCHORS | ADDITIONAL if args.expanded else ANCHORS).items():
        if title in heldout:
            excluded[title] = "overlaps official test article judgments"
            continue
        row = next((row for row in original if title in row["positive_titles"] and row["post_id"] not in reserved), None)
        if row is None:
            excluded[title] = "no distinct matching weak training prefix"
            continue
        spans = [evidence_span(wiki[title], anchor) for anchor, _ in anchors]
        messages = [message for _, message in anchors]
        reserved.add(row["post_id"])
        query = "\n".join(row["prefix"])
        negative = next(d for d in order(index.score(query)) if d not in row["positive_titles"])
        variants = {"P1": query, "P2": " ".join(messages),
                    "P3": f"Dana: {messages[0]}\nAmir: {messages[1]}"}
        for arm, conversation in variants.items():
            arms[arm].append({"post_id": row["post_id"], "positive": title, "negative": negative,
                              "conversation": conversation, "augmentation": arm != "P1"})
        provenance.append({"post_id": row["post_id"], "positive": title, "negative": negative, "evidence": spans})
    shared = []
    for row in original:
        if row["post_id"] in reserved:
            continue
        query = "\n".join(row["prefix"])
        negative = next(d for d in order(index.score(query)) if d not in row["positive_titles"])
        shared.append({"post_id": row["post_id"], "positive": row["positive_titles"][0], "negative": negative,
                       "conversation": query, "augmentation": False})
        reserved.add(row["post_id"])
        if len(shared) == (60 if args.expanded else 24):
            break
    combined = {arm: shared + extras for arm, extras in arms.items()}
    write("data/raw/procis_expanded_arms.json" if args.expanded else "data/raw/procis_augmentation_arms.json", combined)
    manifest = "experiments/scaling/procis_expanded_design.json" if args.expanded else OUT / "procis_matched_arms.json"
    if args.expanded:
        provenance = [{"positive": row["positive"], "negative": row["negative"], "anchors": len(row["evidence"])}
                      for row in provenance]
    write(manifest, {"counts": {arm: len(rows) for arm, rows in combined.items()},
          "shared_original": len(shared), "augmented_slots": len(provenance),
          "matched": ["source post families", "positive article", "candidate negative", "pair count"],
          "official_test_titles_excluded": len(heldout), "excluded_augmentation_topics": excluded,
          "provenance": provenance, "training": "Prepared illustrative matched arms. Training not run."})
    print(f"Prepared {len(shared)} shared original and {len(provenance)} intervention slots per ProCIS arm.")


if __name__ == "__main__":
    main()
