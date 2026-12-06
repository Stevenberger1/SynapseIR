"""Verify pairwise training of the pinned real pretrained rankers with LoRA."""

import argparse
import math
import tempfile
import time

from .pilot import RUN, conversation, get_pilot, load, write
from .pretrained import RANK_INSTRUCTION, qwen_batch, yes_no_ids


def verify_pair_fit(final, adapter_gradient, head_gradient=None):
    margin = final[0] - final[1]
    if not math.isfinite(margin) or margin < 2.0:
        raise RuntimeError(f"Expected a final pair margin of at least 2.0, got {margin:.4f}")
    if not math.isfinite(adapter_gradient) or adapter_gradient <= 0:
        raise RuntimeError("Missing or nonfinite LoRA gradient")
    if head_gradient is not None and (not math.isfinite(head_gradient) or head_gradient <= 0):
        raise RuntimeError("Missing or nonfinite scoring-head weight gradient")


def main():
    import peft
    import torch
    import torch.nn.functional as F
    import transformers as tr

    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("deberta", "qwen-reranker"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--max-input", type=int, default=512)
    args = parser.parse_args()
    qwen = args.model == "qwen-reranker"
    steps = args.steps if args.steps is not None else (12 if qwen else 48)
    if not 1 <= steps <= 60 or not 128 <= args.max_input <= 1024 or torch.cuda.device_count() != 1:
        parser.error("Use 1–60 updates, 128–1024 input tokens, and one GPU")
    _, docs, scenarios, judgments = get_pilot()
    model_id, revision = load("configs/models.json")[args.model]
    torch.manual_seed(36)
    tokenizer = tr.AutoTokenizer.from_pretrained(model_id, revision=revision,
                                                  padding_side="left" if qwen else "right")
    cls = tr.AutoModelForCausalLM if qwen else tr.AutoModelForSequenceClassification
    base = cls.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16 if qwen else torch.float32,
                               **({} if qwen else {"num_labels": 1})).cuda()
    if not qwen:
        # The masked-LM checkpoint has no scoring head or context pooler.
        base.classifier.reset_parameters()
        base.pooler.dense.reset_parameters()
    targets = ["q_proj", "v_proj"] if qwen else ["query_proj", "value_proj"]
    model = peft.get_peft_model(base, peft.LoraConfig(
        r=8, lora_alpha=16, target_modules=targets,
        modules_to_save=None if qwen else ["classifier", "pooler"],
    ))
    scenario = next(s for s in scenarios if s["id"] == "forest-oob")
    sid = scenario["id"]
    ids = ["RandomForestClassifier", "RandomForestRegressor"]
    if not judgments[sid][ids[0]]["joint"] or judgments[sid][ids[1]]["joint"]:
        raise ValueError("Training smoke pair does not have the expected labels")
    query = conversation(scenario, "multi")
    full_texts = [docs[d]["title"] + "\n" + docs[d]["text"] for d in ids]
    # Keep the actual annotated evidence in view for the DeBERTa fit diagnostic.
    texts = full_texts if qwen else [
        docs[d]["title"] + "\n" + "\n".join(
            cell["evidence"]["text"] for cell in judgments[sid][d]["cells"].values()
        ) for d in ids
    ]
    if qwen:
        yes, no = yes_no_ids(tokenizer)
        inputs, truncated = qwen_batch(tokenizer, query, texts, args.max_input, RANK_INSTRUCTION)
    else:
        full_truncated = sum(len(x) > args.max_input for x in tokenizer([query] * len(texts), full_texts)["input_ids"])
        truncated = sum(len(x) > args.max_input for x in tokenizer([query] * len(texts), texts)["input_ids"])
        if truncated:
            raise ValueError("The DeBERTa evidence pair must fit without truncation")
        inputs = tokenizer([query] * len(texts), texts, padding=True, truncation="only_second",
                           max_length=args.max_input, return_tensors="pt")
    inputs = inputs.to("cuda")
    if inputs["input_ids"].shape[-1] > args.max_input:
        raise RuntimeError("Pair input exceeded the token budget")

    def scores(net):
        if qwen:
            logits = net(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1].float()
            return logits[:, yes] - logits[:, no]
        return net(**inputs).logits[:, 0].float()

    def loss(values):
        return F.softplus(values[1] - values[0])

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    adapters = [p for n, p in trainable if "lora_" in n]
    head_weights = [p for n, p in trainable if ".classifier." in n and n.endswith(".weight")]
    head_and_pooler = [p for n, p in trainable if "lora_" not in n]
    if not qwen and not head_weights:
        raise RuntimeError("The DeBERTa scoring head is not trainable")
    adapter_lr = 5e-4 if qwen else 2e-3
    head_lr = None if qwen else 1e-2
    groups = [{"params": adapters, "lr": adapter_lr}]
    if head_and_pooler:
        groups.append({"params": head_and_pooler, "lr": head_lr})
    optimizer = torch.optim.AdamW(groups)
    model.eval()
    with torch.no_grad():
        initial = scores(model).tolist()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    model.train()
    adapter_gradient, head_gradient = 0.0, 0.0
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        current = loss(scores(model))
        if not torch.isfinite(current):
            raise RuntimeError(f"Nonfinite loss at update {step + 1}")
        current.backward()
        gradients = [p.grad.detach().abs().amax() for p in adapters if p.grad is not None]
        if gradients:
            adapter_gradient = max(adapter_gradient, torch.stack(gradients).amax().item())
        if head_weights and head_weights[0].grad is not None:
            head_gradient = max(head_gradient, head_weights[0].grad.detach().abs().amax().item())
        optimizer.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    peak_allocated = torch.cuda.max_memory_allocated() / 1024**2
    peak_reserved = torch.cuda.max_memory_reserved() / 1024**2
    model.eval()
    with torch.no_grad():
        final_tensor = scores(model)
        final = final_tensor.tolist()
    verify_pair_fit(final, adapter_gradient, None if qwen else head_gradient)
    with tempfile.TemporaryDirectory(prefix="collectiveir-adapter-") as temp:
        model.save_pretrained(temp)
        base = model.unload()
        reloaded = peft.PeftModel.from_pretrained(base, temp).eval()
        with torch.no_grad():
            torch.testing.assert_close(scores(reloaded), final_tensor, rtol=.01, atol=.04)
    write(RUN / f"lora-{args.model}-fit.json", {
        "model": model_id, "revision": revision, "seed": 36, "scenario": sid, "pair": ids,
        "positive_then_negative": True, "updates": steps, "max_input": args.max_input,
        "truncated_inputs": truncated, "sequence_lengths": inputs["attention_mask"].sum(dim=1).tolist(),
        "pair_representation": "full-document" if qwen else "annotated source excerpts",
        "full_document_probe_truncated_inputs": truncated if qwen else full_truncated,
        "adapter_targets": targets, "trainable_parameters": sum(p.numel() for _, p in trainable),
        "adapter_learning_rate": adapter_lr, "head_learning_rate": head_lr,
        "max_abs_adapter_gradient": adapter_gradient,
        "max_abs_scoring_head_weight_gradient": None if qwen else head_gradient,
        "minimum_final_margin": 2.0,
        "initial_scores": initial, "final_scores": final, "adapter_reload_verified": True,
        "initial_loss": float(loss(torch.tensor(initial))), "final_loss": float(loss(torch.tensor(final))),
        "training_seconds": elapsed, "updates_per_second": steps / elapsed,
        "peak_allocated_mib": peak_allocated, "peak_reserved_mib": peak_reserved,
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "transformers": tr.__version__, "peft": peft.__version__,
    })


if __name__ == "__main__":
    main()
