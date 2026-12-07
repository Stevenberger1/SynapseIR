"""Measure visibility of labeled source anchors before running a reranker."""

from src.completion import OUT
from src.completion_eval import EXTRA, FOCUSED
from src.evidence_context import normalized
from src.pilot import ROOT, load, write
from src.pretrained import QWEN_PREFIX, QWEN_SUFFIX, RANK_INSTRUCTION


def main():
    from transformers import AutoTokenizer

    name, revision = load("configs/models.json")["qwen-reranker"]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    wrapper = sum(len(tokenizer.encode(piece, add_special_tokens=False)) for piece in (QWEN_PREFIX, QWEN_SUFFIX))
    rows = load(EXTRA)["context"]
    report = {"scope": "Exact normalized evidence substring in the visible token window.", "cases": len(rows),
              "metrics": measure(rows, tokenizer, wrapper)}
    if (ROOT / FOCUSED).exists():
        focused = load(FOCUSED)
        report["anchors_present_in_full_source"] = focused["anchors_present_in_full_source"]
        report["focused_metrics"] = measure(focused["focused_context"], tokenizer, wrapper)
    write(OUT / "context_visibility.json", report)


def measure(rows, tokenizer, wrapper):
    stats = []
    for limit in (512, 1024, 2048):
        visible = anchors = truncations = 0
        for row in rows:
            header = f"<Instruct>: {RANK_INSTRUCTION}\n<Query>: {row['query']}\n<Document>: "
            for text, evidence in zip(row["texts"], row["evidence"], strict=True):
                ids = tokenizer.encode(header + text, add_special_tokens=False)
                windows = normalized(tokenizer.decode(ids[:limit-wrapper], clean_up_tokenization_spaces=False))
                visible += sum(normalized(anchor) in windows for anchor in evidence)
                anchors += len(evidence)
                truncations += len(ids) > limit-wrapper
        stats.append({"tokens": limit, "visible_anchors": visible, "total_anchors": anchors, "truncations": truncations})
    return stats


if __name__ == "__main__":
    main()
