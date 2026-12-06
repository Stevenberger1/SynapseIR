"""Find which annotated evidence remains visible within document token budgets."""

from collections import Counter

from src.pilot import BM25, RUN, conversation, get_pilot, load, order, write


def main():
    from transformers import AutoTokenizer

    _, docs, scenarios, annotations = get_pilot()
    output = {}
    for key in ("bge", "qwen-reranker"):
        model, revision = load("configs/models.json")[key]
        tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, use_fast=True)
        retained = Counter()
        positives = 0
        for scenario in scenarios:
            for doc_id, judgment in annotations[scenario["id"]].items():
                if not judgment["joint"]:
                    continue
                positives += 1
                text = docs[doc_id]["text"]
                offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                                    verbose=False)["offset_mapping"]
                evidence = [cell["evidence"] for cell in judgment["cells"].values()]
                for budget in (256, 512, 1024, 2048, 4096):
                    end = offsets[min(budget, len(offsets)) - 1][1]
                    retained[f"prefix_{budget}"] += all(e["end"] <= end for e in evidence)
                width = 256
                bounds = [(offsets[i][0], offsets[min(i + width, len(offsets)) - 1][1])
                          for i in range(0, len(offsets), width)]
                local = BM25({i: text[start:end] for i, (start, end) in enumerate(bounds)})
                best = order(local.score(conversation(scenario, "multi")))[:2]
                retained["retrieved_two_256_token_passages"] += all(
                    any(bounds[i][0] <= e["start"] and e["end"] <= bounds[i][1] for i in best)
                    for e in evidence
                )
        output[key] = {"model": model, "revision": revision, "known_positive_pairs": positives,
                       "all_evidence_visible": retained}
    write(RUN / "token_budgets.json", output)


if __name__ == "__main__":
    main()
