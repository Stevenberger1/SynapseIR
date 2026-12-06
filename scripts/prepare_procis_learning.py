"""Prepare separate official-prefix and synthetic collective Wikipedia evaluation."""

import json
import zipfile
from itertools import islice

from scripts.audit import RangeArchive
from scripts.procis_milestone import ARCHIVE_URL, normalized_title
from src.pilot import BM25, evidence_span, load, order, write
from src.procis import prefix_before_turn

CHALLENGES = (
    ("software", "python (programming language)", [
        ("first released in 1991", "Dana: The language first appeared in 1991."),
        ("An interpreted language", "Amir: We need the language described as interpreted.")],
     ["java (programming language)", "algorithm", "functional programming"]),
    ("software", "java (programming language)", [
        ("concurrent, class-based, object-oriented", "Noa: Look for a concurrent and class-based language."),
        ("as few implementation dependencies as possible", "Lior: We also need its portability goal to be explicit.")],
     ["python (programming language)", "algorithm", "functional programming"]),
    ("computer-science", "functional programming", [
        ("evaluation of mathematical functions", "Dana: I need a programming paradigm built around evaluation of mathematical functions."),
        ("avoids changing-state and mutable data", "Noa: It should minimize changing state and mutable data.")],
     ["algorithm", "python (programming language)", "java (programming language)"]),
    ("astronomy", "moon", [
        ("Earth's only permanent natural satellite", "Amir: It has to be Earth's one permanent natural satellite."),
        ("fifth-largest natural satellite in the Solar System", "Dana: The article should also document its size rank among Solar System satellites.")],
     ["mercury (planet)", "algorithm", "aluminium"]),
    ("astronomy", "mercury (planet)", [
        ("smallest and innermost planet", "Dana: Find the smallest planet and the one closest to the Sun."),
        ("orbital period around the Sun of 88 days", "Amir: Its orbit should be about eighty-eight days.")],
     ["moon", "aluminium", "silicon"]),
    ("chemistry", "aluminium", [
        ("symbol Al and atomic number 13", "Noa: We need the metal with atomic number thirteen."),
        ("silvery-white, soft, nonmagnetic, ductile metal", "Amir: The reference should establish that it is ductile and nonmagnetic.")],
     ["silicon", "moon", "mercury (planet)"]),
    ("chemistry", "silicon", [
        ("symbol Si and atomic number 14", "Dana: Look for the element with atomic number fourteen."),
        ("tetravalent metalloid and semiconductor", "Noa: It should be documented as both a metalloid and a semiconductor.")],
     ["aluminium", "moon", "mercury (planet)"]),
)


def main():
    wiki = load("data/raw/procis_milestone.json")["wikipedia"]
    arms = load("data/raw/procis_augmentation_arms.json")
    train_docs = {row[k] for rows in arms.values() for row in rows for k in ("positive", "negative")}
    test_index = {d: text[:10000] for d, text in wiki.items() if d not in train_docs}
    index = BM25(test_index)
    archive = RangeArchive(ARCHIVE_URL, 5374422886, budget=5 * 1024**2, block_size=1024**2)
    examples = []
    with zipfile.ZipFile(archive) as zipped, zipped.open("test.jsonl") as stream:
        for line in islice(stream, 100):
            row = json.loads(line)
            for target, turn in enumerate(row["thread"], 1):
                qrels = {normalized_title(j["wiki"]): j["score"] for j in turn.get("annotations", [])
                         if j["score"] > 0 and normalized_title(j["wiki"]) in test_index}
                if not qrels:
                    continue
                q = "\n".join(item["text"] for item in prefix_before_turn(row, target))
                ranked = order(index.score(q))
                pool = list(dict.fromkeys([*sorted(qrels), *ranked]))[:8]
                examples.append({"id": row["post"]["id"], "target": target, "query": q, "qrels": qrels, "candidates": pool})
                break
            if len(examples) == 14:
                break
    challenge = []
    excluded = []
    for i, (topic, positive, anchors, negatives) in enumerate(CHALLENGES, 1):
        if {positive, *negatives} & train_docs:
            excluded.append(positive)
            continue
        evidence = [evidence_span(wiki[positive], phrase) for phrase, _ in anchors]
        challenge.append({"id": f"collective-{i}", "topic": topic, "qrels": {positive: 2},
                          "query": "\n".join(message for _, message in anchors),
                          "candidates": [positive, *negatives], "source_spans": evidence})
    write("data/raw/procis_qwen_evaluation.json", {"ordinary_prefixes": examples, "collective_challenge": challenge,
          "excluded_challenge_titles_overlap_training": excluded})
    print(f"Prepared {len(examples)} prefix judgments and {len(challenge)} source-backed collective cases.")


if __name__ == "__main__":
    main()
