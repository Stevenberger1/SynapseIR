"""Controlled Qwen objective, instruction, and counterfactual diagnostics."""

import argparse
import hashlib
import random
import time
from collections import defaultdict
from functools import lru_cache
from statistics import mean

from .evidence_context import choose_context, observed_queries
from .milestone_models import scores_artifact
from .optimization_data import OUT
from .pilot import ROOT, load, order, write
from .pretrained import RANK_INSTRUCTION, qwen_batch, yes_no_ids
from .qwen_research import data_sources, representation

SCOPED = ("Return yes only if the document demonstrates every active essential requirement in a compatible "
          "technology, version, and configuration. Missing evidence or a contradiction is insufficient.")


def objective(F, logits, grades, method):
    positive = grades == 1
    if method == "point":
        return F.binary_cross_entropy_with_logits(logits, positive.float())
    if method == "list":
        return -F.log_softmax(logits, dim=0)[positive].mean()
    if method == "graded":
        target = grades / grades.sum()
        return -(target * F.log_softmax(logits, dim=0)).sum()
    difference = logits[~positive][None, :] - logits[positive][:, None]
    pair = F.softplus(difference).mean()
    if method == "joint":
        return .5 * (pair + F.binary_cross_entropy_with_logits(logits, positive.float()))
    return pair


def cohort(cases, budget, seed):
    groups = defaultdict(list)
    for row in sorted(cases, key=lambda c: c["id"]):
        groups[row["domain"]].append(row)
    rng = random.Random(seed)
    for rows in groups.values():
        rng.shuffle(rows)
    ordered = [rows[i] for i in range(max(map(len, groups.values())))
               for key, rows in sorted(groups.items()) if i < len(rows)]
    return ordered[:budget]


def group_ids(case, counter_negative=None):
    positives = sorted(case["positive_ids"])
    negatives = [d for d in order(case["baseline_scores"]) if d not in positives]
    if len(negatives) < 2:
        raise ValueError(f"Not enough judged negatives for {case['id']}")
    if counter_negative is not None and counter_negative not in negatives:
        raise ValueError(f"Counterfactual negative is missing or positive for {case['id']}")
    positive_set = positives[:2]
    near = [d for d in negatives if case["judgments"][d]["supported"] > 0]
    hard = counter_negative or (near or negatives)[0]
    alternatives = [d for d in negatives if d != hard]
    easy = alternatives[-1]
    return [*positive_set, hard, easy]


def grade(case, doc):
    j = case["judgments"][doc]
    if doc in case["positive_ids"]:
        return 1.
    if j["contradicted"] or j["supported"] == len(case["requirements"]):
        return 0.
    return .6 * j["supported"] / len(case["requirements"])


def main():
    import torch
    import torch.nn.functional as F
    import transformers as tr

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "baseline", "challenge", "annotation", "teacher"))
    parser.add_argument("--model", choices=("qwen-reranker", "qwen-reranker-4b"), default="qwen-reranker")
    parser.add_argument("--method", choices=("pair", "point", "list", "joint", "graded"), default="pair")
    parser.add_argument("--presentation", choices=("consolidated", "scoped", "aggregate", "noise"), default="consolidated")
    parser.add_argument("--dataset", choices=("first", "expanded", "diverse"), default="expanded")
    parser.add_argument("--supervision", choices=("ordinary", "flip", "matched"), default="ordinary")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--epochs", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--groups", type=int, default=36)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--teacher")
    args = parser.parse_args()
    if (torch.cuda.device_count() != 1 or args.groups < 1 or not 0 < args.lr <= .001
            or args.offset < 0 or (args.limit is not None and args.limit < 1)):
        parser.error("Expose one GPU and use a valid training budget")
    if ROOT not in (ROOT / OUT / (args.tag + ".json")).resolve().parents or not args.tag.replace("-", "").isalnum():
        parser.error("Use an alphanumeric output tag")
    if (ROOT / OUT / (args.tag + ".json")).exists():
        parser.error("Use a new output tag")
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    dataset, docs = data_sources(args.dataset)
    train = {case["id"]: case for case in dataset["train"]}
    dev = [case for rows in dataset["evaluation"].values() for case in rows]
    dev = dev[args.offset:][:args.limit]
    if not dev:
        parser.error("Empty evaluation range")
    flips = load("data/optimization/counterfactuals.json")
    model_id, revision = load("configs/models.json")[args.model]
    tok = tr.AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    model = tr.AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16).cuda().eval()
    yes, no = yes_no_ids(tok)
    batch = 2 if args.model.endswith("4b") else 6

    @lru_cache(maxsize=1024)
    def passage(observed, doc):
        return choose_context(docs[doc], observed, diversified=True, budget=3600)

    def score(net, query, passages, instruction=RANK_INSTRUCTION):
        result = []
        for start in range(0, len(passages), batch):
            inputs, _ = qwen_batch(tok, query, passages[start:start+batch], 1024, instruction)
            logits = net(**inputs.to("cuda"), logits_to_keep=1, use_cache=False).logits[:, -1].float()
            result.append(logits[:, yes] - logits[:, no])
        return torch.cat(result)

    @torch.inference_mode()
    def evaluate(net, mode="consolidated"):
        begin = time.perf_counter()
        net.eval()
        records = defaultdict(list)
        for case in dev:
            observed = case["queries"][0]
            docs_in = case["candidate_ids"]
            passages = [passage(observed, d) for d in docs_in]
            if mode == "aggregate":
                topic, requests = observed_queries(observed)
                values = torch.stack([score(net, f"{topic}\n{q}", passages, SCOPED) for q in requests])
                for name, v in {"mean": values.mean(0), "min": values.min(0).values,
                                "softmin": -torch.logsumexp(-values, dim=0) + torch.log(values.new_tensor(len(values)))}.items():
                    records[name].append(dict(zip(docs_in, v.tolist(), strict=True)))
            else:
                query, = representation(observed, mode if mode != "scoped" else "consolidated")
                values = score(net, query, passages, SCOPED if mode == "scoped" else RANK_INSTRUCTION)
                records[mode].append(dict(zip(docs_in, values.tolist(), strict=True)))
        return {name: {**scores_artifact(dev, rows), "scoring_seconds": time.perf_counter()-begin}
                for name, rows in records.items()}

    @torch.inference_mode()
    def counterfactual_eval(net):
        predictions = []
        for case in flips["development"]:
            a, b = case["reversing_docs"]
            gaps = []
            for query in case["queries"]:
                consolidated, = representation(query, "consolidated")
                scores = score(net, consolidated, [passage(query, d) for d in (a,b)]).tolist()
                gaps.append(scores[0]-scores[1])
            predictions.append({"case": case["id"], "gaps": gaps, "both_correct": gaps[0] > 0 and gaps[1] < 0})
        return {"reversals_correct": sum(r["both_correct"] for r in predictions), "cases": len(predictions),
                "predictions": predictions}

    metadata = {"configuration": vars(args), "model": [model_id, revision], "gpu": torch.cuda.get_device_name()}
    if args.mode == "annotation":
        profiles = load("experiments/qwen_milestone/nli_reference.json")["predictions"]
        known = [r for r in profiles if r["source_profile"] != "unknown"][:12]
        disputed = [r for r in profiles if r["source_profile"] == "unknown" and r["nli"] == "supported"][:12]
        examples = known + disputed
        results = []
        with torch.inference_mode():
            for row in examples:
                doc = row["document"]
                query = dataset["requirements"][row["requirement"]]
                value, = score(model, query, [passage(query, doc)],
                               "Judge if this document directly supports the requested capability in the stated scope. "
                               "Topical mentions, missing evidence and incompatible capabilities do not count.").tolist()
                results.append({**row, "supports_at_zero": value > 0, "logit_margin": value})
        write(f"{OUT}/{args.tag}.json", {**metadata, "predictions": results,
              "status": "Deterministic stratified binary ranker screen; unknown remains unresolved.",
              "runtime_seconds": time.perf_counter()-start, "peak_mib": torch.cuda.max_memory_allocated()/1024**2})
        return
    if args.mode == "challenge":
        docs.update({d["id"]: d for d in load("data/raw/optimization_sqlite_docs.json")})
        docs.update({d["id"]: d for d in load("data/raw/optimization_source_documents.json")})
        probes = load("data/optimization/generation_probes.json")
        docs.update(probes["artificial_documents"])
        docs.update(load("data/raw/optimization_wikipedia_docs.json"))
        suites = {"heldout_sqlite": load("data/optimization/sqlite_challenge.json")["cases"],
                  "wikipedia_challenge": load("data/optimization/wikipedia_challenge.json")["cases"],
                  "real_question_prototypes": probes["real_question_prototypes"],
                  "artificial_controls": probes["artificial_controls"]}
        rows = []
        with torch.inference_mode():
            for suite, case in [(label,row) for label, collection in suites.items() for row in collection]:
                observed, = case["queries"]
                q, = representation(observed, "consolidated")
                ids = case["candidate_ids"]
                outputs = score(model, q, [passage(observed, d) for d in ids],
                                SCOPED if args.presentation == "scoped" else RANK_INSTRUCTION)
                values = dict(zip(ids, outputs.tolist(), strict=True))
                ranked = order(values)
                rows.append({"case": case["id"], "suite": suite, "gold": case["positive_ids"], "ranking": ranked, "scores": values,
                             "correct_at_one": ranked[0] in case["positive_ids"],
                             "accepted_at_zero": values[ranked[0]] > 0})
        write(f"{OUT}/{args.tag}.json", {**metadata, "predictions": rows,
              "runtime_seconds": time.perf_counter()-start, "peak_mib": torch.cuda.max_memory_allocated()/1024**2})
        return
    if args.mode == "baseline":
        result = evaluate(model, "noisy" if args.presentation == "noise" else args.presentation)
        save = {**metadata, "development": result,
                "runtime_seconds": time.perf_counter()-start, "peak_mib": torch.cuda.max_memory_allocated()/1024**2}
        if args.presentation == "consolidated" and args.model == "qwen-reranker":
            save["counterfactual"] = counterfactual_eval(model)
        write(f"{OUT}/{args.tag}.json", save)
        return

    if args.mode == "train" and args.model != "qwen-reranker":
        parser.error("Train only the compact reranker")
    if args.supervision != "ordinary":
        pairs = [r for r in flips["train"] if all(sid in train for sid in r["source_cases"])]
        pairs = cohort(pairs, args.groups // 2, args.seed)
        groups = [(train[sid], observed if args.supervision == "flip" else train[sid]["queries"][0], other)
                  for pair in pairs for sid, observed, other in
                  zip(pair["source_cases"], pair["queries"], reversed(pair["reversing_docs"]), strict=True)]
    else:
        groups = [(row, row["queries"][0], None) for row in cohort(train.values(), args.groups, args.seed)]
    if not groups:
        parser.error("No eligible training groups")
    records = []
    for case, observed, opposite in groups:
        ids = group_ids(case, opposite)
        query, = representation(observed, "consolidated")
        records.append((case["id"], ids, query, [passage(observed, d) for d in ids], [grade(case, d) for d in ids]))

    if args.mode == "teacher":
        teaching = {}
        with torch.inference_mode():
            for sid, ids, query, contexts, grades in records:
                logits = score(model, query, contexts).tolist()
                valid = min(s for s,g in zip(logits, grades, strict=True) if g == 1) > max(
                    s for s,g in zip(logits, grades, strict=True) if g < 1)
                teaching[sid] = {"ids": ids, "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
                                 "scores": logits, "agrees_with_source_labels": valid}
        write(f"{OUT}/{args.tag}.json", {**metadata, "teaching": teaching, "runtime_seconds": time.perf_counter()-start,
              "peak_mib": torch.cuda.max_memory_allocated()/1024**2})
        return

    from peft import LoraConfig, get_peft_model
    targets = {}
    if args.teacher:
        teaching = load(f"{OUT}/{args.teacher}.json")["teaching"]
        for sid, ids, query, _, _ in records:
            row = teaching[sid]
            if row["ids"] != ids or row["query_sha256"] != hashlib.sha256(query.encode()).hexdigest():
                raise ValueError("Teacher and student exposure diverged")
            if row["agrees_with_source_labels"]:
                targets[sid] = row["scores"]
        if not targets:
            raise ValueError("Teacher screening excluded every group")
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    checkpoints = []
    rng = random.Random(args.seed)
    weights = ROOT / "data/raw/optimization_adapters" / args.tag
    for epoch in range(1, args.epochs+1):
        model.train()
        start_epoch = time.perf_counter()
        losses, gradient = [], 0
        schedule = rng.sample(records, len(records))
        for sid, _, query, contexts, grades in schedule:
            optimizer.zero_grad(set_to_none=True)
            logits = score(model, query, contexts)
            loss = objective(F, logits, logits.new_tensor(grades), args.method)
            if sid in targets:
                tau = 2.
                loss = loss + .25 * tau**2 * F.kl_div(F.log_softmax(logits/tau, dim=0),
                            F.softmax(logits.new_tensor(targets[sid])/tau, dim=0), reduction="sum")
            loss.backward()
            gradient = max(gradient, torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item())
            optimizer.step()
            losses.append(float(loss.detach()))
        if gradient <= 0:
            raise RuntimeError("No gradient reached the adapters")
        epoch_path = weights / str(epoch)
        model.save_pretrained(epoch_path)
        seconds = time.perf_counter()-start_epoch
        predictions = evaluate(model)
        flips_eval = counterfactual_eval(model)
        checkpoints.append({"epoch": epoch, "loss": mean(losses), "seconds": seconds,
              "gradient_norm": gradient, "development": predictions, "counterfactual": flips_eval,
              "weights": epoch_path.relative_to(ROOT).as_posix(),
              "sha256": hashlib.sha256((epoch_path/"adapter_model.safetensors").read_bytes()).hexdigest()})
        write(f"{OUT}/{args.tag}.json", {**metadata, "schedule": [r[:2] for r in records],
              "candidate_exposures_per_epoch": sum(len(row[1]) for row in records),
              "teacher_groups_used": len(targets),
              "checkpoints": checkpoints, "runtime_seconds": time.perf_counter()-start,
              "peak_mib": torch.cuda.max_memory_allocated()/1024**2})
        print(args.tag, epoch, predictions["consolidated"]["summary"]["full_at_1"], flush=True)


if __name__ == "__main__":
    main()
