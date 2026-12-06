"""Prepare separate official-prefix and synthetic collective Wikipedia evaluation."""

import argparse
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
HARDER = (
    ("programming", "ada (programming language)", [
        ("statically typed", "We are considering a language whose types are checked statically."),
        ("design-by-contract", "The language should provide built-in support for contracts."),
        ("synchronous message passing", "We also require synchronous communication between tasks.")],
     ["java (programming language)", "python (programming language)", "logo (programming language)", "formal language"]),
    ("programming", "logo (programming language)", [
        ("educational programming language", "Select a language aimed at teaching programming."),
        ("designed in 1967", "Its original design should date to the late 1960s."),
        ("Wally Feurzeig, Seymour Papert and Cynthia Solomon", "I need a source crediting Feurzeig, Papert and Solomon.")],
     ["ada (programming language)", "functional programming", "python (programming language)", "java (programming language)"]),
    ("algorithms", "algorithms for calculating variance", [
        ("computational statistics", "We need an algorithmic reference for a statistic of dispersion."),
        ("sums of squares", "Discuss the squared terms that appear in its formulas."),
        ("numerical instability as well as to arithmetic overflow", "Explain both numerical error and overflow with large inputs.")],
     ["statistics", "sorting algorithm", "arithmetic mean", "algorithm"]),
    ("politics", "single transferable vote", [
        ("proportional representation through ranked voting", "Find a system that combines ranked ballots with proportional outcomes."),
        ("multi-seat organizations or constituencies", "It must apply to districts that elect more than one representative."),
        ("initially allocated to their most preferred candidate", "Count the first ballot choice before any transfers.")],
     ["approval voting", "tactical voting", "anarchism"]),
    ("geography", "atlantic ocean", [
        ("second largest of the world's oceans", "Find the ocean ranked second by area."),
        ("20 percent of the Earth's surface", "The source should put its coverage at around one fifth of the Earth's surface."),
        ('separates the "Old World" from the "New World"', "It must separate the Old and New Worlds.")],
     ["oceania", "moon", "albedo"]),
    ("mathematics", "formal language", [
        ("set of strings of symbols", "I need a mathematical account of a language as a collection of strings."),
        ("set of rules that are specific to it", "The definition should include language-specific formation rules."),
        ("symbols, letters, or tokens", "It should define an alphabet from which those strings are constructed.")],
     ["ada (programming language)", "algorithm", "functional programming", "logo (programming language)"]),
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    wiki = load("data/raw/procis_milestone.json")["wikipedia"]
    arms = load("data/raw/procis_expanded_arms.json" if args.expanded else "data/raw/procis_augmentation_arms.json")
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
            if len(examples) == (42 if args.expanded else 14):
                break
    challenge = []
    excluded = []
    for i, (topic, positive, anchors, negatives) in enumerate(CHALLENGES + HARDER if args.expanded else CHALLENGES, 1):
        if {positive, *negatives} & train_docs:
            excluded.append(positive)
            continue
        evidence = [evidence_span(wiki[positive], phrase) for phrase, _ in anchors]
        challenge.append({"id": f"collective-{i}", "topic": topic, "qrels": {positive: 2},
                          "query": "\n".join(message for _, message in anchors),
                          "candidates": [positive, *negatives], "source_spans": evidence})
    write("data/raw/procis_expanded_evaluation.json" if args.expanded else "data/raw/procis_qwen_evaluation.json",
          {"ordinary_prefixes": examples, "collective_challenge": challenge,
          "excluded_challenge_titles_overlap_training": excluded})
    print(f"Prepared {len(examples)} prefix judgments and {len(challenge)} source-backed collective cases.")


if __name__ == "__main__":
    main()
