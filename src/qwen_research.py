"""Run the bounded Qwen pairwise adapter and inference comparisons."""

import argparse
import hashlib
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


def data_sources(dataset="first"):
    expanded = dataset in {"expanded", "diverse"}
    path = {"expanded": "data/raw/scaling_dataset.json", "diverse": "data/raw/optimization_dataset.json"}
    data = load(path.get(dataset, DATASET / "judged_cases.json"))
    docs = {d["id"]: d for d in [*load("data/processed/documents.json"), *load(DATA / "source_documents.json"),
                                *load(DOC_PATH), *load(DATASET / "source_documents.json")]}
    if expanded:
        docs.update({d["id"]: d for d in load("data/raw/scaling_source_documents.json")})
    if dataset == "diverse":
        docs.update({d["id"]: d for d in load("data/raw/optimization_source_documents.json")})
    return data, docs


def nested_schedule(cases, total, seed):
    if not cases:
        raise ValueError("No eligible cases for Qwen training")
    rng = random.Random(seed)
    if total < 1:
        raise ValueError("The pair budget must be positive")
    sequence = []
    while len(sequence) < total:
        plans = {}
        for case in cases:
            variants = list(range(len(case["queries"])))
            positives = list(range(len(case["positive_ids"])))
            slots = [0, 1]
            for indices in (variants, positives, slots):
                rng.shuffle(indices)
            plans[case["id"]] = [(
                case["id"], variants[i % len(variants)], slots[i % len(slots)], positives[i % len(positives)]
            ) for i in range(max(len(variants), len(positives), len(slots)))]
        for offset in range(max(map(len, plans.values()))):
            layer = [plan[offset] for plan in plans.values() if offset < len(plan)]
            rng.shuffle(layer)
            sequence.extend(layer)
    return sequence[:total]


def epoch_size(cases):
    return sum(max(2, len(case["positive_ids"]), len(case["queries"])) for case in cases)


def with_q5(mining, train, arm_names):
    """Derive Q5 from archived training scores without executing a different baseline."""
    selected = mining["selections"]
    if "Q5" not in arm_names:
        return selected
    result = {}
    for sid, sample in selected.items():
        if "Q5" in sample:
            result[sid] = sample
            continue
        choice = select(train[sid], mining["candidate_scores"][sid])
        if choice is None:
            raise ValueError(f"Archived case {sid} lacks two partial negatives")
        result[sid] = {**sample, "Q5": choice["Q5"], "diagnostics": choice["diagnostics"]}
    return result


def main():
    import torch
    import torch.nn.functional as F
    import transformers as tr

    arg = argparse.ArgumentParser()
    arg.add_argument("mode", choices=("mine", "train", "inference", "evidence"))
    arms = ("Q1", "Q2", "Q3", "Q4", "Q5")
    arg.add_argument("--arms", nargs="+", choices=arms, default=list(arms))
    arg.add_argument("--seed", type=int, default=42)
    budgets = arg.add_mutually_exclusive_group()
    budgets.add_argument("--steps", type=int)
    budgets.add_argument("--epochs", type=int)
    arg.add_argument("--pairs-per-step", type=int, default=2)
    arg.add_argument("--size", type=int)
    arg.add_argument("--max-input", type=int, default=1024)
    arg.add_argument("--context-layout", choices=("selected", "whole", "lexical"), default="selected")
    arg.add_argument("--tag", default="coverage")
    arg.add_argument("--mining-tag", default="first")
    arg.add_argument("--mining-query", choices=("multiparty", "consolidated"), default="multiparty")
    arg.add_argument("--dataset", choices=("first", "expanded"), default="first")
    arg.add_argument("--training-query", choices=("multiparty", "consolidated", "mixed"), default="multiparty")
    arg.add_argument("--skip-evidence", action="store_true")
    arg.add_argument("--lr", type=float, default=1e-4)
    arg.add_argument("--rank", type=int, default=8)
    arg.add_argument("--combine", action="store_true", help=argparse.SUPPRESS)
    arg.add_argument("--presentations", nargs="+", choices=("multiparty", "consolidated", "single_speaker", "noisy", "decomposition"),
                     default=["multiparty", "consolidated", "single_speaker", "noisy", "decomposition"])
    args = arg.parse_args()
    if (any(not re.fullmatch("[a-z0-9-]+", tag) for tag in (args.tag, args.mining_tag))
            or args.steps is not None and args.steps < 1 or args.epochs is not None and args.epochs < 1
            or not 1 <= args.pairs_per_step <= 4 or not 256 <= args.max_input <= 8192
            or not 1 <= args.rank <= 32 or not 0 < args.lr <= .002 or args.size is not None and args.size < 1
            or torch.cuda.device_count() != 1):
        arg.error("Use one GPU and a valid configuration")
    data, docs = data_sources(args.dataset)
    train = {s["id"]: s for s in data["train"]}
    dev = [s for group in data["evaluation"].values() for s in group]
    path = DATASET / "judged_cases.json" if args.dataset == "first" else "data/raw/scaling_dataset.json"
    dataset_text = (ROOT / path).read_text(encoding="utf-8")
    dataset_hash = hashlib.sha256(dataset_text.encode("utf-8")).hexdigest()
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
            doc = docs[d]
            if args.context_layout == "whole":
                cached_contexts[key] = doc["title"] + "\n" + doc["text"]
            elif args.context_layout == "lexical":
                cached_contexts[key] = choose_context(doc, query, budget=args.max_input * 3600 // 1024)
            else:
                cached_contexts[key] = choose_context(doc, query, diversified=True, budget=args.max_input * 3600 // 1024)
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
        return {"model": model_id, "revision": revision, "seed": args.seed, "max_input": args.max_input,
                "dataset": args.dataset, "context_layout": args.context_layout,
                "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                "dataset_sha256": dataset_hash,
                "runtime_seconds": time.perf_counter() - started}

    if args.mode == "mine":
        if (ROOT / PHASE / f"mining-{args.tag}.json").exists():
            arg.error("Choose a fresh output tag")
        chosen, exposure, sizes, row_scores = {}, defaultdict_counter(), Counter(), {}
        for case in train.values():
            observed = case["queries"][0]
            q, = representation(observed, args.mining_query)
            values = dict(zip(case["candidate_ids"], predict(model, q, [context(observed, d) for d in case["candidate_ids"]]), strict=True))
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
        write(PHASE / f"mining-{args.tag}.json", {**metadata(), "mining_query": args.mining_query,
              "selections": chosen, "candidate_scores": row_scores,
              "counts": sizes, "exposure": exposure, "eligible_scenarios": len(chosen)})
        if args.skip_evidence:
            return

    if args.mode in {"mine", "evidence"}:
        retention = Counter()
        for split, cases in (("train", train.values()), ("development", dev)):
            for case in cases:
                q = case["queries"][0]
                for d, j in case["judgments"].items():
                    positive = "positive" if j["joint"] else "negative"
                    for layout, text in (("original", visible_passage(docs[d], q)), (args.context_layout, context(q, d))):
                        prefix = f"{split}:{positive}:{layout}:"
                        v = visible_evidence(qwen_visible_text(tokenizer, q, text, args.max_input), j)
                        if v:
                            retention[prefix + "pairs_with_evidence"] += 1
                            retention[prefix + "all_visible"] += all(v.values())
                            retention[prefix + "individual_total"] += len(v)
                            retention[prefix + "individual_visible"] += sum(v.values())
        write(PHASE / f"evidence-{args.tag}.json", dict(retention))
        print(f"Audited evidence at {args.max_input} tokens", flush=True)
        return

    if args.mode == "inference":
        for mode in args.presentations:
            path = PHASE / f"Q0-{mode}-{args.tag}.json"
            if (ROOT / path).exists():
                print(f"Existing result {path}; use a fresh tag for a repeat.", flush=True)
                continue
            result = evaluate(model, mode)
            write(path, {**metadata(), **result})
            print(f"Q0 {mode}: {result['summary']['full_at_1']}", flush=True)
        return

    from peft import LoraConfig, PeftModel, get_peft_model

    mining = load(PHASE / f"mining-{args.mining_tag}.json")
    windows_hash = hashlib.sha256(dataset_text.replace("\n", "\r\n").encode("utf-8")).hexdigest()
    if mining["dataset_sha256"] not in {dataset_hash, windows_hash}:
        arg.error("Mining inputs differ from the training dataset")
    chosen = with_q5(mining, train, args.arms)
    original_ids = {case["id"] for case in load(DATASET / "judged_cases.json")["train"]}
    cohort, added = sorted(chosen.keys() & original_ids), sorted(chosen.keys() - original_ids)
    random.Random(42).shuffle(cohort)
    random.Random(42).shuffle(added)
    cohort.extend(added)
    cohort = cohort[:args.size]
    if not cohort:
        arg.error("No eligible training cases")
    cohort_cases = [train[sid] for sid in cohort]
    total = args.steps * args.pairs_per_step if args.steps else (args.epochs or 1) * epoch_size(cohort_cases)
    schedule = nested_schedule(cohort_cases, total, args.seed)
    if any((ROOT / PHASE / f"{arm}-{args.tag}.json").exists() for arm in args.arms):
        arg.error("Choose a fresh output tag")
    for arm in args.arms:
        torch.manual_seed(args.seed)
        adapted = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, target_modules=["q_proj", "v_proj"]))
        trainable = [p for p in adapted.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=args.lr)
        prepared = []
        styles = []
        for position, (sid, variant, slot, positive) in enumerate(schedule):
            case = train[sid]
            observed = case["queries"][variant]
            style = ("multiparty", "consolidated")[position % 2] if args.training_query == "mixed" else args.training_query
            q, = representation(observed, style)
            styles.append(style)
            pos = case["positive_ids"][positive]
            neg = chosen[sid][arm][slot]
            prepared.append((sid, variant, pos, neg, q, [context(observed, pos), context(observed, neg)]))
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
        consolidated = evaluate(reloaded, "consolidated")
        write(PHASE / f"{arm}-{args.tag}.json", {**metadata(), **results, "consolidated": consolidated,
              "train_cohort": cohort, "train_pairs": [list(p[:4]) for p in prepared], "updates": len(losses),
              "training_query": args.training_query, "mining_tag": args.mining_tag,
              "train_schedule": schedule, "train_query_styles": styles, "pairs_per_epoch": epoch_size(cohort_cases),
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
    return {arm: Counter() for arm in ("Q1", "Q2", "Q3", "Q4", "Q5")}


if __name__ == "__main__":
    main()
