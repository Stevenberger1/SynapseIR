"""Check pairwise training mechanics on tiny randomly initialized rankers."""

import argparse
import tempfile


def main():
    import torch
    import torch.nn.functional as F
    from transformers import (
        DebertaV2Config, DebertaV2ForSequenceClassification, Qwen3Config, Qwen3ForCausalLM,
    )
    from .pilot import write

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU to the process")
    torch.manual_seed(36)
    torch.set_num_threads(1)
    architectures = {
        "deberta": DebertaV2ForSequenceClassification(DebertaV2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, max_position_embeddings=64, num_labels=1, pad_token_id=0,
        )),
        "qwen": Qwen3ForCausalLM(Qwen3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            max_position_embeddings=64, pad_token_id=0,
        )),
    }
    results = {}
    for name, model in architectures.items():
        model = model.to(device)
        # Candidate order is positive then negative, both with the same query tokens.
        sequences = [[1, 7, 8, 2, 12, 13, 2], [1, 7, 8, 2, 14, 2]]
        pad = [0]
        padded = [sequences[0], pad + sequences[1] if name == "qwen" else sequences[1] + pad]
        inputs = torch.tensor(padded, device=device)
        mask = inputs.ne(0).long()

        def scores(net):
            if name == "qwen":
                logits = net(input_ids=inputs, attention_mask=mask, use_cache=False, logits_to_keep=1).logits
                return logits[:, -1, 5] - logits[:, -1, 6]
            return net(input_ids=inputs, attention_mask=mask).logits[:, 0]

        def loss(values):
            return F.softplus(values[1] - values[0])

        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        model.eval()
        with torch.no_grad():
            before = float(loss(scores(model)))
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for _ in range(25):
            optimizer.zero_grad()
            current = loss(scores(model))
            current.backward()
            if not any(
                p.grad is not None and torch.count_nonzero(p.grad).item() > 0 for p in model.parameters()
            ):
                raise RuntimeError(f"{name} did not receive gradients")
            optimizer.step()
        model.eval()
        with torch.no_grad():
            after_scores = scores(model)
            after = float(loss(after_scores))
            with tempfile.TemporaryDirectory(prefix="collectiveir-smoke-") as temp:
                model.save_pretrained(temp)
                reloaded = type(model).from_pretrained(temp).to(device).eval()
                torch.testing.assert_close(after_scores, scores(reloaded))
        if after >= before or after_scores[0] <= after_scores[1]:
            raise RuntimeError(f"{name} failed to learn the training pair")
        results[name] = {
            "initial_loss": before, "final_loss": after, "updates": 25,
            "positive_score_after": float(after_scores[0]), "negative_score_after": float(after_scores[1]),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None,
        }
        print(name, results[name], flush=True)
    write("experiments/pilot/training_smoke.json", {
        "device": str(device), "torch": str(torch.__version__), "seed": 36,
        "model_initialization": "random-tiny", "results": results,
    })


if __name__ == "__main__":
    main()
