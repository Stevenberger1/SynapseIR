"""Run the three small matched Wikipedia adaptation arms separately."""

import argparse
import hashlib
import math
import time
from statistics import mean

from .pilot import ROOT, load, order, write
from .pretrained import qwen_batch, yes_no_ids
from .qwen_dataset import PHASE

INSTRUCTION = "Given a conversation prefix, rank Wikipedia articles that address the participants' information needs."
LIMIT = 640
MAX_QUERY_TOKENS = 280


def ndcg_at_5(ranking, qrels):
    def dcg(grades):
        return sum((2 ** grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades[:5]))

    ideal = dcg(sorted(qrels.values(), reverse=True))
    return dcg([qrels.get(d, 0) for d in ranking]) / ideal if ideal else None


def main():
    import torch
    import torch.nn.functional as F
    import transformers as tr
    from peft import LoraConfig, PeftModel, get_peft_model

    parser = argparse.ArgumentParser()
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU")
    started = time.perf_counter()
    document_store = load("data/raw/procis_milestone.json")["wikipedia"]
    arms = load("data/raw/procis_expanded_arms.json" if args.expanded else "data/raw/procis_augmentation_arms.json")
    test = load("data/raw/procis_expanded_evaluation.json" if args.expanded else "data/raw/procis_qwen_evaluation.json")
    signals = [{(x["post_id"], x["positive"], x["negative"]) for x in cases} for cases in arms.values()]
    if any(signal != signals[0] for signal in signals[1:]) or any(len(rows) != len(signals[0]) for rows in arms.values()):
        raise ValueError("Wikipedia arms do not share positive, negative and family slots")
    train_docs = {d for signal in signals for _, p, n in signal for d in (p, n)}
    if {row["post_id"] for rows in arms.values() for row in rows} & {case["id"] for case in test["ordinary_prefixes"]}:
        raise ValueError("A training conversation family entered ProCIS evaluation")
    if train_docs & {d for group in ("ordinary_prefixes", "collective_challenge") for case in test[group]
                     for d in case["candidates"]}:
        raise ValueError("A training article entered ProCIS evaluation")
    model_id, revision = load("configs/models.json")["qwen-reranker"]
    tok = tr.AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    base = tr.AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16).cuda().eval()
    yes, no = yes_no_ids(tok)
    truncated_queries = set()

    def scores(model, query, ids):
        tokens = tok.encode(query, add_special_tokens=False)
        if len(tokens) > MAX_QUERY_TOKENS:
            truncated_queries.add(query)
            query = tok.decode(tokens[-MAX_QUERY_TOKENS:], clean_up_tokenization_spaces=False)
        text = [d + "\n" + document_store[d] for d in ids]
        inputs, _ = qwen_batch(tok, query, text, LIMIT, INSTRUCTION)
        l = model(**inputs.to("cuda"), logits_to_keep=1, use_cache=False).logits[:, -1].float()
        return l[:, yes] - l[:, no]

    def evaluate(model):
        model.eval()
        result = {}
        for group in ("ordinary_prefixes", "collective_challenge"):
            rows = []
            for case in test[group]:
                with torch.inference_mode():
                    values = dict(zip(case["candidates"], scores(model, case["query"], case["candidates"]).tolist(), strict=True))
                ranking = order(values)
                rows.append({"case": case["id"], "ranking": ranking, "scores": values,
                             "relevant_at_1": int(ranking[0] in case["qrels"]),
                             "ndcg_at_5": ndcg_at_5(ranking, case["qrels"])})
            result[group] = {"cases": len(rows), "ndcg_at_5": mean(r["ndcg_at_5"] for r in rows),
                             "rank_one": mean(r["relevant_at_1"] for r in rows), "predictions": rows}
        return result

    results = {"pretrained": evaluate(base)}
    for arm, rows in arms.items():
        torch.manual_seed(42)
        model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]))
        actual = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(actual, lr=1e-4)
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        model.train()
        losses = []
        for row in rows:
            optimizer.zero_grad(set_to_none=True)
            first, second = scores(model, row["conversation"], [row["positive"], row["negative"]])
            loss = F.softplus(second - first)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actual, 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        peak = torch.cuda.max_memory_allocated() / 1024**2
        path = ROOT / ("data/raw/procis_expanded_adapters" if args.expanded else "data/raw/procis_qwen_adapters") / arm
        model.save_pretrained(path)
        reloaded = PeftModel.from_pretrained(model.unload(), path).eval()
        results[arm] = {**evaluate(reloaded), "steps": len(losses), "losses": losses,
                        "train_seconds": elapsed, "peak_allocated_mib": peak,
                        "adapter": str(path.relative_to(ROOT)).replace("\\", "/"),
                        "sha256": hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest()}
        base = reloaded.unload()
        del model, reloaded, optimizer, actual
        torch.cuda.empty_cache()
        print(f"Completed ProCIS {arm}", flush=True)
    output = "experiments/scaling/procis_expanded_results.json" if args.expanded else PHASE / "procis_learning.json"
    write(output, {"model": model_id, "revision": revision, "seed": 42,
          "arms": results, "runtime_seconds": time.perf_counter() - started, "gpu": torch.cuda.get_device_name(),
          "context_tokens": LIMIT, "query_token_limit": MAX_QUERY_TOKENS,
          "distinct_queries_tail_truncated": len(truncated_queries),
          "protocol": "Fixed-pool reranking of labeled ProCIS prefixes plus a distinct provisional Wikipedia collective challenge."})


if __name__ == "__main__":
    main()
