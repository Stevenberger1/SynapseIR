"""Measure evidence survival under real token budgets and rerank the known failures."""

import argparse
import time
from collections import Counter

from .evidence_context import choose_context, observed_queries, oracle_context, visible_evidence
from .milestone import DATA, OUT, visible_passage
from .milestone_models import scores_artifact
from .pilot import load, rrf, write
from .pretrained import QWEN_PREFIX, QWEN_SUFFIX, RANK_INSTRUCTION, qwen_batch, yes_no_ids

NEXT = OUT.parent / "next_milestone"


def qwen_visible_text(tokenizer, query, context, limit):
    header = f"<Instruct>: {RANK_INSTRUCTION}\n<Query>: {query}\n<Document>: "
    room = limit - sum(len(tokenizer.encode(s, add_special_tokens=False)) for s in (QWEN_PREFIX, QWEN_SUFFIX))
    offsets = tokenizer(header + context, add_special_tokens=False, return_offsets_mapping=True,
                        verbose=False)["offset_mapping"]
    if room < 1:
        raise ValueError("Token budget cannot hold the reranker instructions")
    end = offsets[min(room, len(offsets)) - 1][1]
    return context[:max(0, end - len(header))]


def main():
    import torch
    import transformers as tr

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("qwen", "encoder", "qwen-wide"))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose exactly one GPU")
    data = load(DATA / "scenarios.json")
    cases = data["development"]
    docs = {d["id"]: d for d in load(DATA / "source_documents.json")}
    saved = load(OUT / "qwen-reranker.json")["predictions"]
    failures = {r["scenario"] for r in saved if r["metrics"]["full_at_1"] == 0}
    qwen = args.mode.startswith("qwen")
    model_id, revision = load("configs/models.json")["qwen-reranker" if qwen else "bge-reranker"]
    started = time.perf_counter()
    tokenizer = tr.AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left" if qwen else "right")
    loader = tr.AutoModelForCausalLM if qwen else tr.AutoModelForSequenceClassification
    model = loader.from_pretrained(model_id, revision=revision, dtype=torch.float16).cuda().eval()
    if qwen:
        yes, no = yes_no_ids(tokenizer)

    def score(query, contexts, limit):
        values = []
        cuts = 0
        for offset in range(0, len(contexts), 1 if limit > 2048 else 3):
            batch_size = 1 if limit > 2048 else 3
            pieces = contexts[offset:offset + batch_size]
            with torch.inference_mode():
                if qwen:
                    inputs, truncated = qwen_batch(tokenizer, query, pieces, limit, RANK_INSTRUCTION)
                    cuts += truncated
                    logits = model(**inputs.to("cuda"), logits_to_keep=1, use_cache=False).logits[:, -1].float()
                    values.extend((logits[:, yes] - logits[:, no]).tolist())
                else:
                    without_cut = tokenizer([query] * len(pieces), pieces, verbose=False)["input_ids"]
                    cuts += sum(len(ids) > limit for ids in without_cut)
                    inputs = tokenizer([query] * len(pieces), pieces, truncation="only_second",
                                       max_length=limit, padding=True, return_tensors="pt").to("cuda")
                    values.extend(model(**inputs).logits[:, 0].float().tolist())
        return values, cuts

    conditions = {}
    visibility = []
    for case in cases:
        sid = case["id"]
        query = case["queries"][0]
        ids = case["candidate_ids"]
        topic, requests = observed_queries(query)
        if args.mode == "qwen-wide":
            layouts = {"wide_diversified_sections": [
                choose_context(docs[d], query, diversified=True, budget=10500) for d in ids
            ]}
        else:
            layouts = {
                "previous_windows": [visible_passage(docs[d], query) for d in ids],
                "coherent_sections": [choose_context(docs[d], query) for d in ids],
                "diversified_sections": [choose_context(docs[d], query, diversified=True) for d in ids],
            }
        add_failure_diagnostics = args.mode == "qwen" and sid in failures
        if add_failure_diagnostics:
            layouts["long_context"] = [docs[d]["title"] + "\n" + docs[d]["text"] for d in ids]
            layouts["oracle_evidence"] = [oracle_context(docs[d], query, case["judgments"][d]) for d in ids]
            layouts["consolidated_query"] = layouts["diversified_sections"]
            layouts["observed_request_rrf"] = layouts["diversified_sections"]
        for name, contexts in layouts.items():
            if not qwen and name == "coherent_sections":
                continue
            limit = {"long_context": 8192, "wide_diversified_sections": 4096}.get(name, 1024 if qwen else 512)
            actual_query = " ".join([topic, *requests]) if name == "consolidated_query" else query
            start = time.perf_counter()
            if name == "observed_request_rrf":
                parts = [score(f"{topic}\n{request}", contexts, limit) for request in requests]
                values = rrf([dict(zip(ids, vals, strict=True)) for vals, _ in parts])
                clipped = sum(cut for _, cut in parts)
            else:
                ranking, clipped = score(actual_query, contexts, limit)
                values = dict(zip(ids, ranking, strict=True))
            conditions.setdefault(name, []).append((case, values, time.perf_counter() - start, clipped))
            if qwen and name != "observed_request_rrf":
                for doc, context in zip(ids, contexts, strict=True):
                    judgment = case["judgments"][doc]
                    actual = qwen_visible_text(tokenizer, actual_query, context, limit)
                    visibility.append({"scenario": sid, "document": doc, "layout": name,
                                       "known_positive": judgment["joint"],
                                       "evidence": visible_evidence(actual, judgment)})
        if sid in failures:
            print(f"Diagnosed prior Qwen failure {sid}", flush=True)
    summary = {}
    for name, results in conditions.items():
        cases, ranked, times, cuts = zip(*results)
        summary[name] = {**scores_artifact(cases, ranked), "ranking_seconds": sum(times),
                         "truncated_pairs": sum(cuts), "case_count": len(cases)}
    complete = Counter()
    for row in visibility:
        if row["known_positive"]:
            complete[f"{row['layout']}:positives"] += 1
            complete[f"{row['layout']}:all_evidence_visible"] += all(row["evidence"].values())
    write(NEXT / f"context_{args.mode}.json", {"model": model_id, "revision": revision,
          "prior_failures": sorted(failures), "conditions": summary, "visibility": visibility,
          "positive_evidence_counts": complete, "runtime_seconds": time.perf_counter() - started,
          "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2, "gpu": torch.cuda.get_device_name()})


if __name__ == "__main__":
    main()
