"""Bounded, source-grounded BGE contrastive adaptation over isolated pairs."""

import argparse
import hashlib
import time
from statistics import mean

from .evidence_context import choose_context
from .optimization_rank import cohort
from .optimization_retrieval import OUT, load_encoder
from .pilot import ROOT, load, order, write
from .qwen_research import data_sources, representation


def main():
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    parser = argparse.ArgumentParser()
    parser.add_argument("condition", choices=("lexical", "flip"))
    parser.add_argument("--pairs", type=int, default=36)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or args.pairs < 2:
        parser.error("Expose one GPU and select at least two pairs")
    started = time.perf_counter()
    torch.manual_seed(42)
    data, docs = data_sources("expanded")
    cases = {r["id"]: r for r in data["train"]}
    flips = cohort(load("data/optimization/counterfactuals.json")["train"], args.pairs//2, 42)
    schedule = []
    for row in flips:
        for i, sid in enumerate(row["source_cases"]):
            case = cases[sid]
            good, counter = row["reversing_docs"][i], row["reversing_docs"][1-i]
            lexical = next(d for d in order(case["baseline_scores"]) if d not in case["positive_ids"])
            negative = counter if args.condition == "flip" else lexical
            if negative in case["positive_ids"]:
                raise ValueError("Known positive selected as a negative")
            observed = row["queries"][i] if args.condition == "flip" else case["queries"][0]
            schedule.append((sid, observed, good, negative))
    base, tok = load_encoder("bge")
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["query", "value"]))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-5)
    losses = []
    model.train()
    for _, observed, good, bad in schedule:
        q, = representation(observed, "consolidated")
        inputs = tok(["Represent this sentence for searching relevant passages: " + q,
                      *[choose_context(docs[d], observed, diversified=True, budget=1000) for d in (good, bad)]],
                      truncation=True, max_length=192, padding=True, return_tensors="pt").to("cuda")
        features = F.normalize(model(**inputs).last_hidden_state[:,0].float(), dim=1)
        logits = features[1:] @ features[0] / .05
        loss = F.cross_entropy(logits[None, :], torch.zeros(1, dtype=torch.long, device="cuda"))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
    path = ROOT / "data/raw/optimization_adapters" / f"bge-{args.condition}"
    model.save_pretrained(path)
    write(OUT / f"embedding-train-{args.condition}.json", {"condition": args.condition, "pairs": len(schedule),
          "schedule": [[sid, good, bad] for sid, _, good, bad in schedule], "loss": mean(losses),
          "runtime_seconds": time.perf_counter()-started, "peak_mib": torch.cuda.max_memory_allocated()/1024**2,
          "weights": path.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256((path/"adapter_model.safetensors").read_bytes()).hexdigest()})


if __name__ == "__main__":
    main()
