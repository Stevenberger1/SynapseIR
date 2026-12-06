"""Fine-tune the pretrained BGE cross-encoder on the matched Q1 schedule."""

import hashlib
import time
from statistics import mean

from .evidence_context import choose_context
from .milestone_models import scores_artifact
from .pilot import ROOT, load, write
from .qwen_dataset import PHASE
from .qwen_research import data_sources


def main():
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.nn.functional import softplus
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU for the encoder comparison")
    started = time.perf_counter()
    dataset, docs = data_sources()
    train = {case["id"]: case for case in dataset["train"]}
    reference = load(PHASE / "Q1-first.json")
    torch.manual_seed(reference["seed"])
    identifier, revision = load("configs/models.json")["bge-reranker"]
    tok = AutoTokenizer.from_pretrained(identifier, revision=revision)
    base = AutoModelForSequenceClassification.from_pretrained(identifier, revision=revision,
                                                               dtype=torch.bfloat16).cuda().eval()

    def score(model, query, candidates):
        passages = [choose_context(docs[d], query, diversified=True, budget=3600) for d in candidates]
        inputs = tok([query] * len(passages), passages, padding=True, truncation="only_second",
                     max_length=512, return_tensors="pt").to("cuda")
        return model(**inputs).logits.reshape(-1).float()

    @torch.inference_mode()
    def evaluate(model):
        then = time.perf_counter()
        cases = [case for split in dataset["evaluation"].values() for case in split]
        raw = [dict(zip(case["candidate_ids"], score(model, case["queries"][0], case["candidate_ids"]).tolist(),
                        strict=True)) for case in cases]
        mapping = dict(zip((case["id"] for case in cases), raw, strict=True))
        return {**scores_artifact(cases, raw),
                "groups": {group: scores_artifact(rows, [mapping[c["id"]] for c in rows])["summary"]
                           for group, rows in dataset["evaluation"].items()},
                "ranking_seconds": time.perf_counter() - then}

    before = evaluate(base)
    net = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["query", "value"]))
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    pairs = reference["train_pairs"]

    @torch.inference_mode()
    def margins(model):
        values = []
        for sid, variant, good, bad in pairs[:6]:
            pos, neg = score(model, train[sid]["queries"][variant], [good, bad])
            values.append((pos - neg).item())
        return torch.tensor(values)

    net.eval()
    initial = margins(net)
    torch.cuda.reset_peak_memory_stats()
    then = time.perf_counter()
    net.train()
    grad = 0
    losses = []
    for offset in range(0, len(pairs), 2):
        optimizer.zero_grad(set_to_none=True)
        losses_step = []
        for sid, variant, good, bad in pairs[offset:offset + 2]:
            pos, neg = score(net, train[sid]["queries"][variant], [good, bad])
            loss = softplus(neg - pos)
            (loss / 2).backward()
            losses_step.append(loss.item())
        grad = max(grad, torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item())
        optimizer.step()
        losses.append(mean(losses_step))
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - then
    peak = torch.cuda.max_memory_allocated() / 1024**2
    if grad <= 0:
        raise RuntimeError("No BGE adapter gradients")

    final = margins(net.eval())
    path = ROOT / "data/raw/bge_qwen_comparison"
    net.save_pretrained(path)
    restored = PeftModel.from_pretrained(net.unload(), path).eval()
    torch.testing.assert_close(margins(restored), final, atol=.02, rtol=.01)
    write(PHASE / "encoder_learning.json", {"model": identifier, "revision": revision,
          "gpu": torch.cuda.get_device_name(), "runtime_seconds": time.perf_counter() - started,
          "seed": reference["seed"], "train_pairs": len(pairs), "before": before, "after": evaluate(restored),
          "train_losses": losses, "train_seconds": train_seconds, "peak_training_mib": peak,
          "margin_before": initial.mean().item(), "margin_after": final.mean().item(), "max_gradient_norm": grad,
          "adapter": "data/raw/bge_qwen_comparison",
          "adapter_sha256": hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest()})


if __name__ == "__main__":
    main()
