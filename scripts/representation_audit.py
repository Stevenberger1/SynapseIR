"""Measure preservation of annotated spans under four representations."""

import re
from collections import Counter

from src.pilot import BM25, conversation, get_pilot, order, write


def sections(text, limit):
    """Pack complete paragraphs up to the budget and split oversized paragraphs."""
    spans = []
    start = end = 0
    for paragraph in re.finditer(r"\S.*?(?=\n\s*\n|\Z)", text, re.S):
        left, right = paragraph.span()
        if right - start > limit and end > start:
            spans.append((start, end))
            start = left
        if right - left > limit:
            spans.extend((i, min(i + limit, right)) for i in range(left, right, limit))
            start = end = right
        else:
            end = right
    if end > start:
        spans.append((start, end))
    return spans


def main():
    _, docs, scenarios, annotations = get_pilot()
    totals = Counter()
    output = []
    for scenario in scenarios:
        for doc_id, judgment in annotations[scenario["id"]].items():
            if not judgment["joint"]:
                continue
            text = docs[doc_id]["text"]
            evidence = [cell["evidence"] for cell in judgment["cells"].values()]
            semantic = sections(text, 1600)
            query = conversation(scenario, "multi")
            scored = BM25({i: text[start:end] for i, (start, end) in enumerate(semantic)}).score(query)
            units = {
                "single_800_char_chunk": [(i, min(i + 800, len(text))) for i in range(0, len(text), 800)],
                "full_parent": [(0, len(text))],
                "single_paragraph_section_1600_chars": semantic,
                "parent_with_top_two_1600_char_sections": [semantic[i] for i in order(scored)[:2]],
                "parent_prefix_2000_chars": [(0, min(len(text), 2000))],
            }
            row = {}
            for name, spans in units.items():
                retained = [
                    {i for i, e in enumerate(evidence) if a <= e["start"] and e["end"] <= b}
                    for a, b in spans
                ]
                count = len(set().union(*retained)) if name.startswith("parent_with") else max(map(len, retained))
                totals[name] += count == len(evidence)
                row[name] = count
            output.append({"scenario": scenario["id"], "document": doc_id,
                           "requirements": len(evidence), "retained": row})
    write("experiments/audit/representations.json", {
        "positive_pairs": len(output), "all_evidence_retained": totals, "predictions": output,
    })


if __name__ == "__main__":
    main()
