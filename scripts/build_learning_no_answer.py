"""Prepare no-answer groups whose registered APIs each fail a requested direct option."""

from collections import defaultdict
from itertools import combinations

from src.pilot import load, write


def main():
    dataset = load("data/raw/learning_expanded_v1.json")
    documents = load("data/raw/learning_expanded_documents.json")
    families = defaultdict(dict)
    for case in dataset["train"]:
        if case["generation"] != "independent_runtime_signature":
            continue
        entries = families[case["family"]]
        for doc, verdict in case["judgments"].items():
            entries.setdefault(doc, {}).update({key: cell["label"] == "supported" for key, cell in verdict["cells"].items()})
    output = []
    for family, columns in sorted(families.items()):
        traits = sorted(set.intersection(*(set(row) for row in columns.values())))
        for options in combinations(traits, 3):
            matches = {doc: tuple(values[k] for k in options) for doc, values in columns.items()}
            if (True, True, True) in matches.values() or not all({True, False} <= {m[i] for m in matches.values()} for i in range(3)):
                continue
            best = sorted(matches, key=lambda doc: (-sum(matches[doc]), doc))
            different = list({mask: doc for doc, mask in reversed(list(matches.items()))}.values())
            picked = list(dict.fromkeys([best[0], *sorted(different, key=lambda doc: (-sum(matches[doc]), doc)), *best]))[:3]
            if len(picked) != 3 or max(sum(matches[doc]) for doc in picked) < 2:
                continue
            needs = [dataset["requirements"][opt] for opt in options]
            names = ", ".join(documents[doc]["title"] for doc in sorted(columns))
            query = (f"Lee: These {family.replace('-', ' ')} APIs are already in our wrapper: {names}. Use one existing call.\n"
                     f"Noa: It has to {needs[0]}, and also {needs[1]}.\n"
                     f"Maya: That same call must {needs[2]}. Our wrapper cannot compose calls.")
            output.append({"id": f"no-answer:{family}", "family": family, "query": query, "selected": picked,
                           "registered_candidates": sorted(columns), "requirements": list(options),
                           "coverage": matches})
            break
        if len(output) == 12:
            break
    if len(output) != 12:
        raise ValueError(f"Expected 12 independently verified families, got {len(output)}")
    write("data/learning/no_answer_training.json", {"scope": "No qualifying single call within the named API registry.",
          "cases": [{**row, "sources": [documents[doc]["url"] for doc in row["registered_candidates"]]} for row in output]})


if __name__ == "__main__":
    main()
