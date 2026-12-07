"""Score unchanged fixed pools, authored contrast cases, or shared open candidates."""

import argparse
import hashlib
import time
from collections import defaultdict
from pathlib import Path

from .completion import OUT, PROCIS_INSTRUCTION, procis_query
from .evidence_context import normalized
from .learning import load_model, relevance
from .learning_evaluation import PLAN, evaluate_ranking, summarize, summary
from .pilot import ROOT, load, write
from .pretrained import QWEN_PREFIX, QWEN_SUFFIX, RANK_INSTRUCTION, yes_no_ids

EXTRA = Path("data/raw/completion_evaluation.json")
DIAGNOSTICS = Path("data/raw/completion_diagnostics.json")
FOCUSED = Path("data/raw/completion_focused_context.json")


def score(args):
    import torch
    from peft import PeftModel

    model, tokenizer, revision = load_model(args.model)
    if args.adapter:
        model = PeftModel.from_pretrained(model, ROOT / args.adapter).eval()
    tokens = yes_no_ids(tokenizer)
    if args.scope == "fixed":
        plan_path = PLAN
        artifact = load(plan_path)
        rows = artifact["fixed"]
    else:
        plan_path = (EXTRA if args.scope in {"context", "open"} else FOCUSED if args.scope == "focused_context"
                     else DIAGNOSTICS)
        artifact = load(plan_path)
        rows = artifact[args.scope]
    rows = rows[args.offset:args.offset + args.limit] if args.limit else rows[args.offset:]
    if not rows:
        raise ValueError("Evaluation slice is empty")
    prefix = tokenizer.encode(QWEN_PREFIX, add_special_tokens=False)
    suffix = tokenizer.encode(QWEN_SUFFIX, add_special_tokens=False)
    available = args.context - len(prefix) - len(suffix)
    entries = []
    truncated = 0
    anchor_count = visible_anchors = 0
    start = time.perf_counter()
    for row in rows:
        depth = min(row.get("depth", 50), args.depth) if args.scope == "open" else len(row["ids"])
        is_procis = args.scope == "procis"
        query = procis_query(tokenizer, row["query"]) if is_procis else row["query"]
        instruction = PROCIS_INSTRUCTION if is_procis else RANK_INSTRUCTION
        header = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: "
        for index, (doc, text) in enumerate(zip(row["ids"][:depth], row["texts"][:depth], strict=True)):
            ids = tokenizer.encode(header + text, add_special_tokens=False)
            truncated += len(ids) > available
            if args.scope in {"context", "focused_context"}:
                evidence = row.get("evidence", [])[index]
                visible = normalized(tokenizer.decode(ids[:available], clean_up_tokenization_spaces=False))
                anchor_count += len(evidence)
                visible_anchors += sum(normalized(anchor) in visible for anchor in evidence)
            entries.append((row["id"], doc, prefix + ids[:available] + suffix))
    entries.sort(key=lambda item: len(item[2]))
    scores = defaultdict(dict)
    with torch.inference_mode():
        for offset in range(0, len(entries), args.batch):
            batch = entries[offset:offset + args.batch]
            encoded = tokenizer.pad({"input_ids": [row[2] for row in batch]}, padding=True,
                                    return_attention_mask=True, return_tensors="pt")
            values = relevance(model, encoded.to("cuda"), tokens).tolist()
            for (sid, doc, _), value in zip(batch, values, strict=True):
                scores[sid][doc] = value
    predictions = []
    for row in rows:
        raw = scores[row["id"]]
        if args.scope == "open":
            depths = {str(k): evaluate_ranking(row, row["ids"][:k], raw) for k in (20, 50) if len(raw) >= k}
            predictions.append({"id": row["id"], "depths": depths, "scores": raw})
        else:
            prediction = evaluate_ranking(row, row["ids"], raw)
            predictions.append({**prediction, "scores": raw})
    metrics = ({str(k): summary([r["depths"][str(k)] for r in predictions if str(k) in r["depths"]])
                for k in (20, 50) if any(str(k) in r["depths"] for r in predictions)}
               if args.scope == "open" else summarize(predictions))
    with (ROOT / plan_path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {"config": vars(args), "revision": revision, "plan_sha256": digest,
              "candidates_scored": len(entries), "truncated": truncated, "summary": metrics,
              "evidence_visible": visible_anchors, "evidence_total": anchor_count,
              "seconds": time.perf_counter() - start, "predictions": predictions,
              "peak_mib": torch.cuda.max_memory_allocated() / 2**20}
    write(OUT / f"{args.tag}-eval.json", result)
    print(args.tag, len(rows), len(entries), round(result["seconds"], 2), flush=True)


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("fixed", "context", "focused_context", "contrast", "open", "compatibility", "procis"),
                        default="fixed")
    parser.add_argument("--model", choices=("qwen-reranker", "qwen-reranker-4b"), default="qwen-reranker")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--context", type=int, choices=(512, 640, 1024, 2048), default=512)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--depth", type=int, choices=(20, 50), default=50)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not args.tag.replace("-", "").isalnum() or args.batch < 1:
        parser.error("Expose one GPU and use a valid tag and batch size")
    if (ROOT / OUT / f"{args.tag}-eval.json").exists():
        parser.error("Choose a fresh output tag")
    score(args)


if __name__ == "__main__":
    main()
