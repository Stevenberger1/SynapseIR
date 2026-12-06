"""Run fixed-pool baselines and bounded controlled DeBERTa training."""

import argparse
import hashlib
import random
import time
from collections import Counter, defaultdict
from statistics import mean

from .milestone import DATA, OUT, visible_passage
from .pilot import BM25, ROOT, evaluate, load, order, write
from .pretrained import RANK_INSTRUCTION, qwen_batch, yes_no_ids

METRICS = ("full_at_1", "partial_accuracy", "ndcg_at_10", "coverage_at_1", "contradiction_at_1")


def scores_artifact(cases, scores):
    rows = []
    for case, values in zip(cases, scores, strict=True):
        if set(values) != set(case["candidate_ids"]):
            raise ValueError(f"Fixed pool mismatch for {case['id']}")
        ranking = order(values)
        rows.append({"scenario": case["id"], "ranking": ranking, "scores": values,
                     "metrics": evaluate(ranking, case["judgments"])})
    summary = {}
    summary["denominators"] = {}
    for metric in METRICS:
        values = [row["metrics"][metric] for row in rows if row["metrics"][metric] is not None]
        summary[metric] = mean(values) if values else None
        summary["denominators"][metric] = len(values)
    return {"summary": summary, "predictions": rows}


def schedule(cases, total, seed):
    rng = random.Random(seed)
    rows = []
    epoch = 0
    while len(rows) < total:
        shuffled = cases.copy()
        rng.shuffle(shuffled)
        for case in shuffled:
            rows.append({"scenario": case["id"], "variant": epoch % len(case["queries"]),
                         "positive": case["positive_ids"][epoch % len(case["positive_ids"])],
                         "negative_slot": epoch % len(case["negatives"]["N1"])})
        epoch += 1
    return rows[:total]


def main():
    import torch
    import torch.nn.functional as F
    import transformers as tr

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("deberta", "bge", "qwen-reranker", "qwen-4b"))
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--pairs-per-step", type=int, default=2)
    parser.add_argument("--limit-dev", type=int)
    parser.add_argument("--generate-dialogues", type=int, default=0)
    parser.add_argument("--verify-adapters", action="store_true", help="Reload and check the saved DeBERTa scores.")
    args = parser.parse_args()
    if not 1 <= args.steps <= 50 or not 1 <= args.pairs_per_step <= 4 or torch.cuda.device_count() != 1:
        parser.error("Use one GPU, 1–50 steps and 1–4 pairs per step")
    if not 0 <= args.generate_dialogues <= 5 or args.generate_dialogues and args.mode != "qwen-4b":
        parser.error("Generate up to five dialogues in qwen-4b mode")
    if args.verify_adapters and (args.mode != "deberta" or args.limit_dev is not None):
        parser.error("Adapter verification uses DeBERTa and all recorded development cases")
    bundle = load(DATA / "scenarios.json")
    seed = bundle["seed"]
    torch.manual_seed(seed)
    docs = {d["id"]: d for d in [*load("data/processed/documents.json"), *load(DATA / "source_documents.json")]}
    cases = bundle["development"]
    if args.limit_dev is not None:
        groups = defaultdict(list)
        for case in cases:
            groups[case["topic"]].append(case)
        cases = [group[i] for i in range(max(map(len, groups.values())))
                 for group in groups.values() if i < len(group)][:args.limit_dev]
    if not cases:
        parser.error("No development cases")
    candidates = [(s["queries"][0], visible_passage(docs[d], s["queries"][0]))
                  for s in cases for d in s["candidate_ids"]]
    model_id, revision = load("configs/models.json")[args.mode]
    tokenizer = tr.AutoTokenizer.from_pretrained(model_id, revision=revision,
        padding_side="left" if args.mode.startswith("qwen") else "right")
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    def pack(values):
        iterator = iter(values)
        return [dict(zip(s["candidate_ids"], (next(iterator) for _ in s["candidate_ids"]))) for s in cases]

    def encode_pairs(pairs):
        q, d = zip(*pairs)
        return tokenizer(list(q), list(d), truncation="only_second", max_length=512,
                         padding=True, return_tensors="pt").to("cuda")

    def evaluate_model(model):
        torch.cuda.synchronize()
        start = time.perf_counter()
        predictions = []
        model.eval()
        with torch.inference_mode():
            for offset in range(0, len(candidates), 8):
                batch = encode_pairs(candidates[offset:offset + 8])
                predictions.extend(model(**batch).logits[:, 0].float().tolist())
        torch.cuda.synchronize()
        return {**scores_artifact(cases, pack(predictions)), "inference_seconds": time.perf_counter() - start}

    if args.mode == "deberta":
        from peft import LoraConfig, PeftModel, get_peft_model

        if args.verify_adapters:
            saved = load(OUT / "deberta.json")
            checks = {}
            for name, condition in saved["conditions"].items():
                path = ROOT / condition["adapter"]
                digest = hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest()
                if digest != condition["adapter_sha256"]:
                    raise ValueError(f"Adapter hash mismatch for {name}")
                base = tr.AutoModelForSequenceClassification.from_pretrained(
                    model_id, revision=revision, num_labels=1, dtype=torch.float32,
                ).cuda()
                model = PeftModel.from_pretrained(base, path).eval()
                refreshed = evaluate_model(model)
                differences = [abs(a["scores"][d] - b["scores"][d])
                               for a, b in zip(condition["predictions"], refreshed["predictions"], strict=True)
                               for d in a["scores"]]
                worst = max(differences)
                if worst > 1e-4:
                    raise RuntimeError(f"Reloaded scores diverged for {name}: {worst}")
                checks[name] = {"sha256": digest, "max_absolute_score_difference": worst,
                                "scores_checked": len(differences)}
                del model, base
            write(OUT / "deberta_adapters.json", {"model": model_id, "revision": revision, "checks": checks})
            print("Reloaded all three adapters and reproduced development scores.")
            return

        train = {s["id"]: s for s in bundle["train"]}
        if not train:
            raise ValueError("No matched training cases")
        updates = schedule(list(train.values()), args.steps * args.pairs_per_step, seed)
        output = {"schedule": updates, "conditions": {}}
        for name in ("N1", "N2", "N3"):
            torch.manual_seed(seed)
            base = tr.AutoModelForSequenceClassification.from_pretrained(
                model_id, revision=revision, num_labels=1, dtype=torch.float32,
            ).cuda()
            base.classifier.reset_parameters()
            base.pooler.dense.reset_parameters()
            model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["query_proj", "value_proj"],
                                                   modules_to_save=["classifier", "pooler"]))
            before = evaluate_model(model)
            if "before" not in output:
                output["before"] = before
            elif any(abs(a["scores"][doc] - b["scores"][doc]) > 1e-5
                     for a, b in zip(output["before"]["predictions"], before["predictions"], strict=True)
                     for doc in a["scores"]):
                raise RuntimeError("The initial scoring function differed across conditions")
            adapters = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
            head = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
            optimizer = torch.optim.AdamW([{"params": adapters, "lr": 3e-4}, {"params": head, "lr": 1e-3}])
            seen = Counter()
            actual_pairs = []
            losses = []
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            step_start = time.perf_counter()
            model.train()
            for offset in range(0, len(updates), args.pairs_per_step):
                pairs = []
                for sample in updates[offset:offset + args.pairs_per_step]:
                    case = train[sample["scenario"]]
                    q = case["queries"][sample["variant"]]
                    pos = sample["positive"]
                    neg = case["negatives"][name][sample["negative_slot"]]
                    actual_pairs.append({"scenario": sample["scenario"], "variant": sample["variant"],
                                         "positive": pos, "negative": neg})
                    for doc in (pos, neg):
                        pairs.append((q, visible_passage(docs[doc], q)))
                    seen[sample["scenario"]] += 1
                optimizer.zero_grad(set_to_none=True)
                logits = model(**encode_pairs(pairs)).logits.float().reshape(-1, 2)
                loss = F.softplus(logits[:, 1] - logits[:, 0]).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"{name} produced nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_([*adapters, *head], 1.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.item())
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - step_start
            memory = torch.cuda.max_memory_allocated() / 1024**2
            result = evaluate_model(model)
            path = ROOT / "data/raw/milestone_adapters" / name
            model.save_pretrained(path)
            adapter_hash = hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest()
            output["conditions"][name] = {**result, "updates": len(losses), "pairs": actual_pairs,
                "unique_training_scenarios": len(seen), "losses": losses,
                "training_seconds": elapsed, "peak_training_mib": memory,
                "adapter": str(path.relative_to(ROOT)), "adapter_sha256": adapter_hash}
            print(f"Finished {name}: {result['summary']}", flush=True)
            del model, base, optimizer, adapters, head
            torch.cuda.empty_cache()
        output["learning_rates"] = {"lora": 3e-4, "head": 1e-3}
        for earlier, later in (("N1", "N2"), ("N2", "N3")):
            a, b = (output["conditions"][name]["pairs"] for name in (earlier, later))
            output[f"{earlier}_{later}_different_pairs"] = sum(x != y for x, y in zip(a, b, strict=True))
    else:
        loader = tr.AutoModel if args.mode == "bge" else tr.AutoModelForCausalLM
        model = loader.from_pretrained(model_id, revision=revision, dtype=torch.float16).cuda().eval()
        values, dialogues = [], []
        with torch.inference_mode():
            if args.mode == "bge":
                # Encode a fixed page index independent of the query and retain the best passage per page.
                doc_ids = cases[0]["candidate_ids"]
                if any(case["candidate_ids"] != doc_ids for case in cases):
                    raise ValueError("Dense fixed-pool index requires a common development candidate set")

                def embed(lines):
                    vectors = []
                    for offset in range(0, len(lines), 12):
                        batch = tokenizer(lines[offset:offset + 12], truncation=True,
                                          max_length=512, padding=True, return_tensors="pt").to("cuda")
                        vectors.append(F.normalize(model(**batch).last_hidden_state[:, 0].float(), dim=-1))
                    return torch.cat(vectors)

                sections = []
                for d in doc_ids:
                    text = docs[d]["text"]
                    sections.extend((d, docs[d]["title"] + "\n" + text[i:i + 1500])
                                    for i in range(0, len(text), 1500))
                passages = embed([text for _, text in sections])
                queries = embed(["Represent this sentence for searching relevant passages: " + s["queries"][0] for s in cases])
                for vector in queries @ passages.T:
                    scores = {}
                    for (d, _), score in zip(sections, vector.tolist()):
                        scores[d] = max(score, scores.get(d, -1.0))
                    values.extend(scores[d] for d in doc_ids)
            elif args.mode == "qwen-reranker":
                yes, no = yes_no_ids(tokenizer)
                for case in cases:
                    for offset in range(0, len(case["candidate_ids"]), 4):
                        q = case["queries"][0]
                        passage = [visible_passage(docs[d], q) for d in case["candidate_ids"][offset:offset + 4]]
                        inputs, _ = qwen_batch(tokenizer, q, passage, 1024, RANK_INSTRUCTION)
                        logits = model(**inputs.to("cuda"), logits_to_keep=1, use_cache=False).logits[:, -1].float()
                        values.extend((logits[:, yes] - logits[:, no]).tolist())
            else:
                from .language_model import DIALOGUE_TOKEN_LIMIT, answer_token_ids, dialogue_issues, make_dialogue_prompt

                groups = answer_token_ids(tokenizer)
                for case in cases[:args.generate_dialogues]:
                    needs = [bundle["requirements"][r] for r in case["requirements"]]
                    prompt = make_dialogue_prompt(case["topic"], needs)
                    inputs = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                        add_generation_prompt=True, enable_thinking=False, return_dict=True, return_tensors="pt").to("cuda")
                    generated = model.generate(**inputs, do_sample=False, max_new_tokens=DIALOGUE_TOKEN_LIMIT)
                    new_tokens = generated[0, inputs["input_ids"].shape[1]:].tolist()
                    raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                    titles = [docs[d]["title"] for d in case["positive_ids"]]
                    issues = dialogue_issues(raw, titles, " ".join([case["topic"], *needs]))
                    eos = model.generation_config.eos_token_id
                    if len(new_tokens) == DIALOGUE_TOKEN_LIMIT and new_tokens[-1] not in (eos if isinstance(eos, list) else [eos]):
                        issues.append("generation_hit_token_limit")
                    index = BM25({d: docs[d]["title"] + "\n" + docs[d]["text"] for d in case["candidate_ids"]})
                    dialogues.append({"scenario": case["id"], "prompt": prompt, "generated": raw, "tokens": len(new_tokens),
                        "issues": issues, "template_metrics": evaluate(case["ranking"], case["judgments"]),
                        "generated_metrics": evaluate(order(index.score(raw)), case["judgments"]) if not issues else None,
                        "semantic_validation": "pending"})
                for q, d in candidates:
                    msg = ("Does this documentation establish one solution satisfying every essential requirement? "
                           "Answer yes or no.\n\nDiscussion:\n" + q + "\n\nDocumentation:\n" + d)
                    inputs = tokenizer.apply_chat_template([{"role": "user", "content": msg}], tokenize=True,
                        add_generation_prompt=True, enable_thinking=False, return_dict=True, return_tensors="pt").to("cuda")
                    logit = model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1].float()
                    values.append((logit[groups["yes"]].logsumexp(0) - logit[groups["no"]].logsumexp(0)).item())
        output = scores_artifact(cases, pack(values))
        if dialogues:
            output["dialogues"] = dialogues
    metadata = {"model": model_id, "revision": revision, "seed": seed, "gpu": torch.cuda.get_device_name(),
                "torch": str(torch.__version__), "seconds_including_load": time.perf_counter() - started,
                "development_case_ids": [c["id"] for c in cases],
                "dataset_sha256": hashlib.sha256((ROOT / DATA / "scenarios.json").read_bytes()).hexdigest(),
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2}
    write(OUT / f"{args.mode}.json", {**metadata, **output})


if __name__ == "__main__":
    main()
