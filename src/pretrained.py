"""Run one pinned model on fixed development candidates or the full tiny corpus."""

import argparse
import hashlib
import re
import statistics
import time

from .pilot import BM25, ROOT, RUN, VARIANTS, conversation, evaluate, get_pilot, load, order, rrf, summarize, write

QWEN_PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
    'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
RANK_INSTRUCTION = "Given a technical discussion, retrieve documentation that jointly addresses its requirements"
EMBED_INSTRUCTION = "Given a technical discussion, retrieve relevant documentation"


def qwen_batch(tokenizer, query, docs, limit, instruction):
    prefix = tokenizer.encode(QWEN_PREFIX, add_special_tokens=False)
    suffix = tokenizer.encode(QWEN_SUFFIX, add_special_tokens=False)
    header = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: "
    room = limit - len(prefix) - len(suffix)
    if room <= len(tokenizer.encode(header, add_special_tokens=False)):
        raise ValueError("Query and ranking instructions exhaust the context budget")
    bodies = [tokenizer.encode(header + doc, add_special_tokens=False) for doc in docs]
    inputs = tokenizer.pad(
        {"input_ids": [prefix + body[:room] + suffix for body in bodies]},
        padding=True, return_attention_mask=True, return_tensors="pt",
    )
    return inputs, sum(len(body) > room for body in bodies)


def yes_no_ids(tokenizer):
    ids = [tokenizer.encode(word, add_special_tokens=False) for word in ("yes", "no")]
    if any(len(token_ids) != 1 for token_ids in ids) or ids[0] == ids[1]:
        raise ValueError(f"Unexpected yes/no tokenization: {ids}")
    return ids[0][0], ids[1][0]


def main():
    import torch
    import torch.nn.functional as F
    import transformers as tr

    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["bge", "qwen-embedding", "bge-reranker", "qwen-reranker"])
    parser.add_argument("--max-scenarios", type=int)
    parser.add_argument("--presentation", choices=VARIANTS, default="multi")
    parser.add_argument("--scenario", action="append", help="Restrict the run to selected scenario IDs.")
    parser.add_argument("--generated", action="store_true", help="Score model-extracted subqueries on the fixed pool.")
    parser.add_argument("--generated-from", default=str(RUN / "language_model.json"),
                        help="Artifact containing model-extracted subqueries for --generated.")
    parser.add_argument("--tag", default="", help="Optional suffix for a distinct bounded run.")
    parser.add_argument("--max-input", type=int)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--oracle", action="store_true", help="Also rerank fixed candidates with gold subqueries.")
    args = parser.parse_args()
    if args.tag and not re.fullmatch("[a-z0-9-]+", args.tag):
        parser.error("tag must contain only lowercase letters, numbers or hyphens")
    config, docs, scenarios, annotations = get_pilot()
    model_id, revision = load("configs/models.json")[args.model]
    pools = load(RUN / "candidates.json")
    generated = load(args.generated_from)["scenarios"] if args.generated else {}
    if args.scenario:
        wanted = set(args.scenario)
        if wanted - {s["id"] for s in scenarios}:
            parser.error("unknown scenario ID")
        scenarios = [s for s in scenarios if s["id"] in wanted]
    embeddings = args.model in {"qwen-embedding", "bge"}
    qwen = args.model.startswith("qwen-")
    limit = args.max_input or (4096 if qwen else 512)
    if args.batch_size < 1 or limit < 128 or (args.max_scenarios is not None and args.max_scenarios < 1):
        parser.error("batch size and scenario count must be positive, and max input must be at least 128")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU to the process")
    torch.manual_seed(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    tokenizer = tr.AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left" if qwen else "right")
    loader = tr.AutoModel if embeddings else tr.AutoModelForCausalLM if qwen else tr.AutoModelForSequenceClassification
    model = loader.from_pretrained(model_id, revision=revision, dtype=torch.float16).eval().cuda()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    truncated = 0
    if qwen and not embeddings:
        yes, no = yes_no_ids(tokenizer)

    def embed(texts):
        nonlocal truncated
        chunks = []
        for offset in range(0, len(texts), args.batch_size):
            batch = texts[offset:offset + args.batch_size]
            truncated += sum(len(ids) > limit for ids in tokenizer(batch)["input_ids"])
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=limit, return_tensors="pt").to("cuda")
            hidden = model(**inputs).last_hidden_state
            chunks.append(F.normalize((hidden[:, -1] if qwen else hidden[:, 0]).float(), dim=-1))
        return torch.cat(chunks)

    def score_pairs(query, texts, instruction=RANK_INSTRUCTION):
        nonlocal truncated
        scores = []
        for offset in range(0, len(texts), args.batch_size):
            batch = texts[offset:offset + args.batch_size]
            if qwen:
                inputs, cut = qwen_batch(tokenizer, query, batch, limit, instruction)
                truncated += cut
                logits = model(**inputs.to("cuda"), logits_to_keep=1, use_cache=False).logits[:, -1].float()
                scores.extend((logits[:, yes] - logits[:, no]).tolist())
            else:
                truncated += sum(len(ids) > limit for ids in tokenizer([query] * len(batch), batch)["input_ids"])
                inputs = tokenizer([query] * len(batch), batch, padding=True, truncation="only_second",
                                   max_length=limit, return_tensors="pt").to("cuda")
                scores.extend(model(**inputs).logits[:, 0].float().tolist())
        return scores

    rows, index_seconds = [], 0
    all_ids = list(docs)
    all_texts = {d: f"{doc['title']}\n{doc['text']}" for d, doc in docs.items()}
    with torch.inference_mode():
        if embeddings:
            start = time.perf_counter()
            vectors = embed([all_texts[d] for d in all_ids])
            lexical = BM25(all_texts)
            torch.cuda.synchronize()
            index_seconds = time.perf_counter() - start
        for scenario in scenarios[:args.max_scenarios]:
            sid = scenario["id"]
            query = conversation(scenario, args.presentation)
            start = time.perf_counter()
            if embeddings:
                prompt = f"Instruct: {EMBED_INSTRUCTION}\nQuery: {query}" if qwen else f"Represent this sentence for searching relevant passages: {query}"
                scores = dict(zip(all_ids, (vectors @ embed([prompt])[0]).tolist()))
            else:
                ids = pools[sid]
                scores = dict(zip(ids, score_pairs(query, [all_texts[d] for d in ids])))
            torch.cuda.synchronize()
            variants = [(args.model, scores, (time.perf_counter() - start) * 1000)]
            if embeddings:
                hybrid_scores = rrf([scores, lexical.score(query)])
                variants.append((args.model + "-hybrid", hybrid_scores, (time.perf_counter() - start) * 1000))
            if not embeddings and args.oracle:
                oracle_start = time.perf_counter()
                texts = [all_texts[d] for d in ids]
                sub_scores = [
                    dict(zip(ids, score_pairs(need, texts)))
                    for need in (config["requirements"][r] for r in scenario["requires"])
                ]
                oracle_scores = rrf(sub_scores)
                torch.cuda.synchronize()
                variants.append((args.model + "-oracle-rrf", oracle_scores,
                                 (time.perf_counter() - oracle_start) * 1000))
            if not embeddings and sid in generated and generated[sid].get("subqueries"):
                generated_start = time.perf_counter()
                texts = [all_texts[d] for d in ids]
                scores_per_query = [dict(zip(ids, score_pairs(need, texts))) for need in generated[sid]["subqueries"]]
                variants.append((args.model + "-generated-rrf", rrf(scores_per_query),
                                 (time.perf_counter() - generated_start) * 1000))
            for method, ranking_scores, elapsed_ms in variants:
                ranking = order(ranking_scores)[:config["pool_size"]]
                rows.append({"method": method, "variant": args.presentation, "scenario": sid, "ranking": ranking,
                             "scores": ranking_scores, "elapsed_ms": elapsed_ms,
                             "metrics": evaluate(ranking, annotations[sid])})
            print(f"Scored {sid}", flush=True)
    output = {
        "model": model_id, "revision": revision, "seed": config["seed"], "batch_size": args.batch_size,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "transformers": tr.__version__, "load_seconds": load_seconds, "index_seconds": index_seconds,
        "max_input_tokens": limit, "truncated_inputs": truncated,
        "inputs_sha256": {
            str(path): hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for path in ("configs/pilot.json", "configs/coverage.json", RUN / "candidates.json",
                         *([args.generated_from] if args.generated else []))
        },
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
        "metrics": summarize(rows), "predictions": rows,
    }
    if rows:
        direct = [row for row in rows if row["method"] == args.model]
        output["direct_queries_per_second"] = 1000 / statistics.mean(row["elapsed_ms"] for row in direct)
    suffix = "" if args.presentation == "multi" else f"-{args.presentation}"
    if args.tag:
        suffix += f"-{args.tag}"
    write(RUN / f"{args.model}{suffix}.json", output)


if __name__ == "__main__":
    main()
