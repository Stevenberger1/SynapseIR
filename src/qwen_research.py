"""Run the bounded Qwen pairwise adapter and inference comparisons."""

import argparse
import hashlib
import math
import random
import re
import time
from collections import Counter
from statistics import mean

from .context_experiment import qwen_visible_text
from .evidence_context import choose_context, observed_queries, visible_evidence
from .milestone import DATA, visible_passage
from .milestone_models import scores_artifact
from .pilot import ROOT, load, rrf, write
from .pretrained import RANK_INSTRUCTION, qwen_batch, yes_no_ids
from .qwen_dataset import DATASET, PHASE
from .qwen_mining import missing, select
from .within_domain import DOC_PATH


def representation(query, mode):
    topic, requests = observed_queries(query)
    if mode == "consolidated":
        return [" ".join([topic, *requests])]
    if mode == "single_speaker":
        return [re.sub(r"(?m)^[^:\n]+:", "Dana:", query)]
    if mode == "noisy":
        lines = query.splitlines()
        lines[1:1] = ["Dana: Can we move the progress meeting to Thursday?",
                      "Amir: I will update the calendar after this."]
        return ["\n".join(lines)]
    if mode == "decomposition":
        return [f"{topic}\n{request}" for request in requests]
    return [query]


def data_sources():
    data = load(DATASET / "judged_cases.json")
    docs = {d["id"]: d for d in [*load("data/processed/documents.json"), *load(DATA / "source_documents.json"),
                                *load(DOC_PATH), *load(DATASET / "source_documents.json")]}
    return data, docs


def nested_schedule(cases, total, seed):
    if not cases:
        raise ValueError("No eligible cases for Qwen training")
    rng = random.Random(seed)
    sequence, epoch = [], 0
    for _ in range(math.ceil(total / len(cases))):
        shuffled = list(cases)
        rng.shuffle(shuffled)
        for case in shuffled:
            sequence.append((case["id"], epoch % len(case["queries"]), epoch % 2))
        epoch += 1
    return sequence[:total]


def main():
    import torch
    import torch.nn.functional as F
    import transformers as tr

    arg = argparse.ArgumentParser()
    arg.add_argument("mode", choices=("mine", "train", "inference"))
    arg.add_argument("--arms", nargs="+", choices=("Q1", "Q2", "Q3", "Q4"), default=["Q1", "Q2", "Q3", "Q4"])
    arg.add_argument("--seed", type=int, default=42)
    arg.add_argument("--steps", type=int, default=42)
    arg.add_argument("--pairs-per-step", type=int, default=2)
    arg.add_argument("--size", type=int)
    arg.add_argument("--max-input", type=int, default=1024)
    arg.add_argument("--tag", default="first")
    arg.add_argument("--lr", type=float, default=1e-4)
    arg.add_argument("--rank", type=int, default=8)
    arg.add_argument("--combine", action="store_true", help="Also score the trained adapter on consolidated turns.")
    arg.add_argument("--presentations", nargs="+", choices=("multiparty", "consolidated", "single_speaker", "noisy", "decomposition"),
                     default=["multiparty", "consolidated", "single_speaker", "noisy", "decomposition"])
    args = arg.parse_args()
    if (not re.fullmatch("[a-z0-9-]+", args.tag) or not 1 <= args.steps <= 90
            or not 1 <= args.pairs_per_step <= 4 or not 256 <= args.max_input <= 1536
            or not 1 <= args.rank <= 32 or not 0 < args.lr <= .002 or args.size is not None and args.size < 1
            or torch.cuda.device_count() != 1):
        arg.error("Use one GPU and a bounded configuration")
    data, docs = data_sources()
    train = {s["id"]: s for s in data["train"]}
    dev = [s for group in data["evaluation"].values() for s in group]
    model_id, revision = load("configs/models.json")["qwen-reranker"]
    started = time.perf_counter()
    torch.manual_seed(args.seed)
    tokenizer = tr.AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    model = tr.AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16).cuda().eval()
    yes, no = yes_no_ids(tokenizer)
    cached_contexts = {}

    def context(query, d):
        key = (query, d)
        if key not in cached_contexts:
            cached_contexts[key] = choose_context(docs[d], query, diversified=True, budget=3600)
        return cached_contexts[key]

    def scores(net, inputs):
        logits = net(**inputs.to("cuda"), logits_to_keep=1, use_cache=False).logits[:, -1].float()
        return logits[:, yes] - logits[:, no]

    def predict(net, query, contexts):
        values = []
        with torch.inference_mode():
            for offset in range(0, len(contexts), 6):
                inputs, _ = qwen_batch(tokenizer, query, contexts[offset:offset + 6], args.max_input, RANK_INSTRUCTION)
                values.extend(scores(net, inputs).tolist())
        return values

    def evaluate(net, mode="multiparty"):
        start = time.perf_counter()
        raw = []
        requests = 0
        net.eval()
        for case in dev:
            query = case["queries"][0]
            ids = case["candidate_ids"]
            contexts = [context(query, d) for d in ids]
            forms = representation(query, mode)
            rankings = [dict(zip(ids, predict(net, form, contexts), strict=True)) for form in forms]
            requests += len(forms) * len(ids)
            raw.append(rrf(rankings) if len(rankings) > 1 else rankings[0])
        digest = {group: scores_artifact(cases, raw[sum(len(v) for v in list(data["evaluation"].values())[:i]):
                                                  sum(len(v) for v in list(data["evaluation"].values())[:i + 1])])
                  for i, (group, cases) in enumerate(data["evaluation"].items())}
        elapsed = time.perf_counter() - start
        return {**scores_artifact(dev, raw), "groups": {k: v["summary"] for k, v in digest.items()},
                "ranking_seconds": elapsed, "pairs_scored": requests, "pairs_per_second": requests / elapsed}

    def metadata():
        canonical_dataset = (ROOT / DATASET / "judged_cases.json").read_text(encoding="utf-8").encode("utf-8")
        return {"model": model_id, "revision": revision, "seed": args.seed, "max_input": args.max_input,
                "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                "dataset_sha256": hashlib.sha256(canonical_dataset).hexdigest(),
                "runtime_seconds": time.perf_counter() - started}

    if args.mode == "mine":
        chosen, exposure, sizes, row_scores = {}, defaultdict_counter(), Counter(), {}
        for case in train.values():
            q = case["queries"][0]
            values = dict(zip(case["candidate_ids"], predict(model, q, [context(q, d) for d in case["candidate_ids"]]), strict=True))
            sample = select(case, values)
            if sample is None:
                continue
            chosen[case["id"]] = sample
            row_scores[case["id"]] = values
            sizes["q2_q3_different_scenarios"] += sample["Q2"] != sample["Q3"]
            sizes["q2_q3_changed_slots"] += sum(a != b for a, b in zip(sample["Q2"], sample["Q3"], strict=True))
            sizes["model_mined_higher_than_positive"] += sample["diagnostics"]["model_false_positive"]
            sizes["greedy_differs_from_balanced"] += set(sample["diagnostics"]["greedy_seeded"]) != set(sample["Q3"])
            sizes["inverse_differs_from_balanced"] += set(sample["diagnostics"]["inverse_frequency"]) != set(sample["Q3"])
            for arm in exposure:
                for doc in sample[arm]:
                    exposure[arm].update(missing(case, doc))
        write(PHASE / f"mining-{args.tag}.json", {**metadata(), "selections": chosen, "candidate_scores": row_scores,
              "counts": sizes, "exposure": exposure, "eligible_scenarios": len(chosen)})
        retention = Counter()
        for split, cases in (("train", train.values()), ("development", dev)):
            for case in cases:
                q = case["queries"][0]
                for d, j in case["judgments"].items():
                    positive = "positive" if j["joint"] else "negative"
                    for layout, text in (("original", visible_passage(docs[d], q)), ("selected", context(q, d))):
                        prefix = f"{split}:{positive}:{layout}:"
                        v = visible_evidence(qwen_visible_text(tokenizer, q, text, args.max_input), j)
                        if v:
                            retention[prefix + "pairs_with_evidence"] += 1
                            retention[prefix + "all_visible"] += all(v.values())
                            retention[prefix + "individual_total"] += len(v)
                            retention[prefix + "individual_visible"] += sum(v.values())
        write(PHASE / f"evidence-{args.tag}.json", dict(retention))
        print(f"Mined {len(chosen)} training cases", flush=True)
        return

    if args.mode == "inference":
        for mode in args.presentations:
            result = evaluate(model, mode)
            write(PHASE / f"Q0-{mode}-{args.tag}.json", {**metadata(), **result})
            print(f"Q0 {mode}: {result['summary']['full_at_1']}", flush=True)
        return

    from peft import LoraConfig, PeftModel, get_peft_model

    mining = load(PHASE / "mining-first.json")
    chosen = mining["selections"]
    cohort = sorted(chosen)
    random.Random(42).shuffle(cohort)
    cohort = cohort[:args.size]
    schedule = nested_schedule([train[sid] for sid in cohort], args.steps * args.pairs_per_step, args.seed)
    if not cohort:
        arg.error("No eligible training cases")
    for arm in args.arms:
        torch.manual_seed(args.seed)
        adapted = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, target_modules=["q_proj", "v_proj"]))
        trainable = [p for p in adapted.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=args.lr)
        prepared = []
        for sid, variant, slot in schedule:
            case = train[sid]
            q = case["queries"][variant]
            pos = case["positive_ids"][(variant + slot) % len(case["positive_ids"])]
            neg = chosen[sid][arm][slot]
            prepared.append((sid, variant, pos, neg, q, [context(q, pos), context(q, neg)]))
        diagnostic = prepared[:6]

        def margins(net):
            return [p - n for *_, q, passages in diagnostic for p, n in [predict(net, q, passages)]]

        adapted.eval()
        before = margins(adapted)
        torch.cuda.reset_peak_memory_stats()
        update_start = time.perf_counter()
        losses, max_gradient = [], 0.0
        adapted.train()
        for i in range(0, len(prepared), args.pairs_per_step):
            batch = prepared[i:i + args.pairs_per_step]
            optimizer.zero_grad(set_to_none=True)
            # Accumulate pair gradients to retain the single-query reranker input contract.
            batch_loss = 0.0
            for *_, q, passages in batch:
                inputs, _ = qwen_batch(tokenizer, q, passages, args.max_input, RANK_INSTRUCTION)
                pos, neg = scores(adapted, inputs)
                loss = F.softplus(neg - pos)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite pair loss in {arm}")
                (loss / len(batch)).backward()
                batch_loss += loss.item() / len(batch)
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True).item()
            max_gradient = max(max_gradient, norm)
            optimizer.step()
            losses.append(batch_loss)
        torch.cuda.synchronize()
        secs = time.perf_counter() - update_start
        peak = torch.cuda.max_memory_allocated() / 1024**2
        if max_gradient <= 0:
            raise RuntimeError(f"Missing LoRA gradients in {arm}")
        adapted.eval()
        after = margins(adapted)
        path = ROOT / "data/raw/qwen_adapters" / args.tag / arm
        adapted.save_pretrained(path)
        unloaded = adapted.unload()
        reloaded = PeftModel.from_pretrained(unloaded, path).eval()
        torch.testing.assert_close(torch.tensor(margins(reloaded)), torch.tensor(after), atol=.075, rtol=.005)
        results = evaluate(reloaded)
        combined = args.combine or (arm in ("Q3", "Q4") and args.tag == "first")
        consolidated = evaluate(reloaded, "consolidated") if combined else None
        write(PHASE / f"{arm}-{args.tag}.json", {**metadata(), **results, "consolidated": consolidated,
              "train_cohort": cohort, "train_pairs": [list(p[:4]) for p in prepared], "updates": args.steps,
              "training_seconds": secs, "peak_training_mib": peak, "train_losses": losses,
              "training_margin_before": mean(before), "training_margin_after": mean(after),
              "max_gradient_norm": max_gradient, "learning_rate": args.lr, "lora_rank": args.rank,
              "adapter": str(path.relative_to(ROOT)).replace("\\", "/"), "adapter_reload_verified": True,
              "adapter_sha256": hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest()})
        print(f"{arm} {args.tag}: Full@1 {results['summary']['full_at_1']}, training margin {mean(before):.3f} -> {mean(after):.3f}", flush=True)
        model = reloaded.unload()
        del adapted, reloaded, optimizer, trainable
        torch.cuda.empty_cache()


def defaultdict_counter():
    return {arm: Counter() for arm in ("Q1", "Q2", "Q3", "Q4")}


if __name__ == "__main__":
    main()
