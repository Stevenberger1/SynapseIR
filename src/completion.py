"""Plan and run bounded, exposure-audited SynapseIR comparisons."""

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from statistics import mean

from .accuracy_train import family_order, inputs
from .evidence_context import choose_context
from .learning import Group, group_loss, labeled_targets, load_model, relevance, schedule
from .pilot import ROOT, load, order, write
from .pretrained import RANK_INSTRUCTION, qwen_batch, yes_no_ids
from .qwen_research import representation

OUT = Path("experiments/completion")
DATA = Path("data/completion")
ADAPTERS = Path("data/raw/completion_adapters")
PROCIS_INSTRUCTION = "Given a conversation prefix, rank Wikipedia articles that jointly address the participants' information needs."


def verified_negative(case, doc):
    judgment = case["judgments"][doc]
    cells = judgment["cells"]
    return doc not in case["positive_ids"] and bool(judgment["contradicted"] or
        (cells and all(cell["label"] != "unknown" for cell in cells.values())))


def failed_requirements(case, doc):
    return frozenset(key for key, value in case["judgments"][doc]["cells"].items()
                     if value["label"] == "contradicted")


def negative_pairs(case, negatives):
    """Only compare equally sized negative sets near the lexical top."""
    eligible = [doc for doc in negatives if failed_requirements(case, doc)]
    if len(eligible) < 2:
        return None
    partial = sorted(eligible, key=lambda doc: (-case["judgments"][doc]["supported"], eligible.index(doc)))
    ordinary = tuple(partial[:2])
    allowed = []
    for a, b in combinations(partial[:6], 2):
        misses = failed_requirements(case, a), failed_requirements(case, b)
        if misses[0] - misses[1] and misses[1] - misses[0]:
            allowed.append((a, b))
    if not allowed:
        return None
    balanced = max(allowed, key=lambda pair: (len(set.union(*(set(failed_requirements(case, d)) for d in pair))),
                   sum(case["judgments"][d]["supported"] for d in pair), -sum(eligible.index(d) for d in pair)))
    return ordinary, balanced


def technical_assets():
    _, docs, _ = inputs(True)
    docs.update(load("data/raw/learning_expanded_documents.json"))
    path = DATA / "label_overrides.json"
    dataset = load("data/raw/learning_expanded_v1.json")
    if (ROOT / path).is_file():
        from scripts.audit_learning_labels import relabel
        decisions = {(r["document"], r["requirement"]): r for r in load(path)["decisions"]}
        for case in dataset["train"]:
            for doc, judgment in case["judgments"].items():
                for req, cell in judgment["cells"].items():
                    row = decisions.get((doc, req))
                    if row and cell["label"] == "unknown":
                        relabel(judgment, req, row["label"], row["source"], row["evidence"])
            case["positive_ids"] = [doc for doc in case["candidate_ids"] if case["judgments"][doc]["joint"]]
    return dataset, docs


def census(rows):
    tiers = Counter()
    sampling = Counter()
    for case in rows:
        negatives = [doc for doc in order(case["baseline_scores"]) if verified_negative(case, doc)]
        positives = case["positive_ids"]
        if not positives or not negatives:
            tiers["no_verified_pair"] += 1
        elif len(positives) + len(negatives) >= 3:
            tiers["verified_triples"] += 1
        else:
            tiers["verified_pairs_only"] += 1
        pair = negative_pairs(case, negatives)
        if pair:
            ordinary, balanced = pair
            sampling["independence_available"] += 1
            sampling["different_candidate_sets"] += set(ordinary) != set(balanced)
            sampling["changed_negative_slots"] += len(set(balanced) - set(ordinary))
    return {"tiers": dict(tiers), "sampling": dict(sampling)}


def make_group(case, ids, docs, observed=None):
    observed = observed or case["queries"][0]
    query, = representation(observed, "consolidated")
    return Group(case["id"], case.get("family") or case["topic"], query, tuple(ids),
                 tuple(choose_context(docs[doc], observed, diversified=True, budget=1600) for doc in ids),
                 *labeled_targets(case, ids))


def technical_rows(dataset, docs, seed, policy="verified"):
    triples, pairs = [], []
    mined = load("experiments/qwen_milestone/mining-expanded-mining.json")["candidate_scores"] if policy == "mined" else {}
    for case in family_order(dataset["train"], seed):
        ranked = order(case["baseline_scores"])
        good = [d for d in ranked if d in case["positive_ids"]]
        bad = [d for d in ranked if verified_negative(case, d)]
        if not good or not bad:
            continue
        pool = negative_pairs(case, bad)
        ids = [good[0], bad[0]]
        if policy in {"balanced", "partial"} and pool:
            ids = [good[0], *pool[policy == "balanced"]]
        else:
            alternate = bad[1] if len(bad) > 1 else good[1] if len(good) > 1 else None
            if alternate:
                ids.append(alternate)
        if len(bad) >= 2 and case["id"] in mined:
            scores = mined[case["id"]]
            reference = max((scores[d] for d in good if d in scores), default=float("inf"))
            selected = [d for d in order(scores) if d in bad and scores[d] > reference]
            if selected:
                first = selected[0]
                ids = [good[0], first, next(doc for doc in bad if doc != first)]
        group = make_group(case, ids, docs)
        if policy in {"hard", "balanced", "partial", "mined"}:
            # Preserve relative coverage among verified nonmatches without treating them as full positives.
            grades = tuple(1. if yes else .45 * case["judgments"][doc]["supported"] / len(case["requirements"])
                           for doc, yes in zip(group.ids, group.positives, strict=True))
            group = replace(group, grades=grades)
        (triples if len(ids) == 3 else pairs).append(group)
    return triples + pairs


def sampling_audit(dataset, docs, seed=42):
    cases = {case["id"]: case for case in dataset["train"]}
    arms = {policy: technical_rows(dataset, docs, seed, policy)[:100]
            for policy in ("hard", "partial", "balanced", "mined")}
    pairs = (("hard", "partial"), ("partial", "balanced"), ("hard", "mined"))
    report = {}
    for original, intervention in pairs:
        changed = []
        for a, b in zip(arms[original], arms[intervention], strict=True):
            if a.case != b.case or len(a.ids) != len(b.ids) or a.ids[0] != b.ids[0]:
                raise ValueError("The sampler arms changed group, budget or reference positive")
            before = {doc for doc, positive in zip(a.ids, a.positives, strict=True) if not positive}
            after = {doc for doc, positive in zip(b.ids, b.positives, strict=True) if not positive}
            case = cases[a.case]
            ranks = {doc: rank for rank, doc in enumerate(order(case["baseline_scores"]), 1)}
            for side, names in (("removed", before - after), ("added", after - before)):
                changed.extend({"case": a.case, "side": side, "document": doc, "lexical_rank": ranks[doc],
                                "supported_fraction": case["judgments"][doc]["supported"] / len(case["requirements"]),
                                "contradicted_requirements": sorted(failed_requirements(case, doc))} for doc in sorted(names))
        report[f"{original}-vs-{intervention}"] = {
            "cases": len(arms[original]), "changed_groups": len({row["case"] for row in changed}),
            "changed_negative_slots": sum(row["side"] == "added" for row in changed), "changes": changed,
            "difficulty": {side: {"mean_lexical_rank": mean(row["lexical_rank"] for row in changed if row["side"] == side),
                                 "mean_supported_fraction": mean(row["supported_fraction"] for row in changed if row["side"] == side)}
                           for side in sorted({row["side"] for row in changed})},
        }
    return report


def replace_data_groups(groups, args):
    if args.variant == "behavior":
        examples = load("data/raw/completion_behavior.json")
        for i, row in enumerate(examples):
            query, = representation(row["query"], "consolidated")
            groups[4 * i] = Group("behavior:" + row["id"], row["family"], query, tuple(row["ids"]),
                                  tuple(text[:1600] for text in row["texts"]), (True, False, False),
                                  (1., 0., 0.), (1., 1., 1.))
    elif args.variant == "downweighted":
        dataset, docs = technical_assets()
        cases = {case["id"]: case for case in dataset["train"]}
        for i, group in enumerate(groups):
            if len(group.ids) != 3 or group.positives[2]:
                continue
            row = cases[group.case]
            option = next((doc for doc in order(row["baseline_scores"])
                           if doc not in group.ids and doc not in row["positive_ids"]
                           and not verified_negative(row, doc)), None)
            if option is not None:
                groups[i] = make_group(row, (*group.ids[:2], option), docs)
    return groups


def chunk(groups, size=2):
    return [groups[i:i + size] for i in range(0, len(groups), size)]


def choose_reversal_groups(dataset, docs, seed, intervention):
    rng = random.Random(seed)
    by_id = {c["id"]: c for c in dataset["train"]}
    candidates = load("data/learning/verified_reversals.json")["pairs"]
    rng.shuffle(candidates)
    pairs, excluded, used_pools = [], set(), set()
    for pair in candidates:
        pool = tuple(pair["candidate_ids"])
        a, b = (by_id[sid] for sid in pair["source_cases"])
        if pool in used_pools or {a["id"], b["id"]} & excluded:
            continue
        p, q = pair["reversing_docs"]
        if p not in a["positive_ids"] or q not in b["positive_ids"] or not (verified_negative(a, q) and verified_negative(b, p)):
            continue
        extra = next((doc for doc in order(a["baseline_scores"]) if doc not in {p, q}
                      and verified_negative(a, doc) and verified_negative(b, doc)), None)
        if extra is None:
            continue
        ids = [p, q, extra]
        first = make_group(a, ids, docs, pair["queries"][0])
        if intervention:
            second = make_group(b, ids, docs, pair["queries"][1])
        else:
            lines = pair["queries"][0].splitlines()
            observed = a["queries"][1] if len(a["queries"]) > 1 else "\n".join([lines[0], *reversed(lines[1:])])
            second = make_group(a, ids, docs, observed)
        # Both arms consume the same documents. Only the second request and its verdict change.
        second = replace(second, case=pair["id"] + ":second", family=first.family)
        pairs.append([first, second])
        excluded.update((a["id"], b["id"]))
        used_pools.add(pool)
    if not pairs:
        raise ValueError("No fully verified counterfactual pairs")
    return pairs, excluded


def substitute_artificial(groups, docs, synthetic):
    """Replace one negative passage in each selected matched technical group."""
    results, changes = [], []
    for group in groups:
        if (not group.case.startswith("learning-api:") or len(group.ids) != 3 or group.positives[2]
                or len(changes) >= 32):
            results.append(group)
            continue
        option = group.case.rsplit(":", 1)[-1].split("+")[0]
        real = docs[group.ids[0]]["text"].splitlines()[0]
        if group.weights[2] != 1 or option not in real:
            results.append(group)
            continue
        phrase = f"The callable does not accept the {option} option."
        replaced = real.replace(f"{option}=", f"internal_{option}=", 1)
        if replaced == real:
            results.append(group)
            continue
        changes.append({"case": group.case, "source_document": group.ids[0], "substituted_negative": group.ids[2],
                        "changed_option": option, "original_signature": real, "modified_signature": replaced})
        if synthetic:
            passage = f"{docs[group.ids[0]]['title']}\n\n{replaced}\n\n{phrase}"
            group = replace(group, ids=(*group.ids[:2], "artificial:" + group.case),
                            texts=(*group.texts[:2], passage), grades=(*group.grades[:2], 0.))
        results.append(group)
    if not changes:
        raise ValueError("No synthetic replacements were scheduled")
    return results, changes


def experiment_plan(args):
    if args.source.startswith("procis-"):
        arm = args.source.removeprefix("procis-")
        rows = load("data/raw/completion_procis_arms.json")[arm]
        groups = [Group(r["id"], "ProCIS", r["query"], tuple(r["ids"]), tuple(r["texts"]),
                        (True, False), (1., 0.), (1., 1.)) for r in rows]
        random.Random(args.seed).shuffle(groups)
        return chunk(groups, 3)
    if args.source in {"followir", "mixed", "sequential"}:
        updates = schedule(args.seed, "mixed" if args.source == "sequential" else args.source, False, 100)
        if args.source == "sequential":
            updates.sort(key=lambda batch: batch[0].family != "FollowIR")
        return updates
    dataset, docs = technical_assets()
    cohort_seed = getattr(args, "cohort_seed", None)
    if cohort_seed is None:
        cohort_seed = args.seed
    groups = technical_rows(dataset, docs, cohort_seed, args.policy)
    if args.variant in {"ordinary-reversal", "verified-reversal"}:
        reversals, excluded = choose_reversal_groups(dataset, docs, cohort_seed, args.variant == "verified-reversal")
        count = args.groups or 100
        regular = [group for group in groups if group.case not in excluded and len(group.ids) == 3]
        updates = chunk(regular[:count - 2 * len(reversals)]) + reversals
        random.Random(args.seed).shuffle(updates)
        return updates
    if args.groups:
        if args.groups > len(groups):
            raise ValueError(f"Requested {args.groups} groups, but only {len(groups)} are eligible")
        groups = groups[:args.groups]
    if args.variant in {"real-only", "artificial"}:
        groups, changes = substitute_artificial(groups, docs, args.variant == "artificial")
        write(OUT / f"{args.tag}-substitutions.json", {"variant": args.variant, "planned_slots": changes})
    if args.variant in {"behavior", "downweighted"}:
        groups = replace_data_groups(groups, args)
    updates = chunk(groups)
    return updates * args.epochs


def exposure_counts(updates):
    groups = [group for batch in updates for group in batch]
    return {"update_count": len(updates), "groups": len(groups), "distinct_scenarios": len({g.case for g in groups}),
            "documents": len({d for g in groups for d in g.ids}), "exposures": sum(len(g.ids) for g in groups),
            "positives": sum(sum(g.positives) for g in groups),
            "verified_negatives": sum(sum(not pos and w == 1 for pos, w in zip(g.positives, g.weights, strict=True))
                                      for g in groups if g.family not in {"ProCIS", "FollowIR"}),
            "weak_external_negatives": sum(len(g.ids) - sum(g.positives) for g in groups
                                           if g.family in {"ProCIS", "FollowIR"}),
            "families": dict(Counter(g.family for g in groups))}


def procis_query(tokenizer, query, limit=250):
    if not limit:
        return query
    ids = tokenizer.encode(query, add_special_tokens=False)
    return query if len(ids) <= limit else tokenizer.decode(ids[-limit:], clean_up_tokenization_spaces=False)


def train(args):
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model

    path = OUT / f"{args.tag}-train.json"
    if (ROOT / path).exists() and not args.resume:
        raise ValueError("Choose an unused tag")
    prior = load(path) if args.resume else None
    if prior and prior["completed"]:
        raise ValueError("This schedule is complete")
    torch.manual_seed(args.seed)
    updates = experiment_plan(args)
    scheduled = [[{"case": g.case, "ids": list(g.ids), "family": g.family, "positives": list(g.positives),
                   "grades": list(g.grades), "weights": list(g.weights)} for g in batch] for batch in updates]
    input_digest = hashlib.sha256(json.dumps(
        [[(group.query, group.texts) for group in batch] for batch in updates], ensure_ascii=False
    ).encode()).hexdigest()
    if prior and (scheduled != prior["schedule"] or prior["config"]["model"] != args.model
                  or prior["config"].get("objective", "graded") != args.objective
                  or prior["config"]["seed"] != args.seed
                  or prior.get("input_sha256", input_digest) != input_digest):
        raise ValueError("The resumed data, model or objective differs from the original schedule")
    first_step = len(prior["steps"]) if prior else 0
    stop = min(len(updates), first_step + args.max_updates) if args.max_updates else len(updates)
    low_memory = args.model.endswith("4b") and torch.cuda.mem_get_info()[0] / 2**20 < 9200
    if prior:
        low_memory |= prior.get("low_memory_4b", False)
    checks = {len(updates), *[i for i in (25, 50, 100) if i <= len(updates)]}
    checks.add(stop)
    model, tokenizer, revision = load_model(args.model)
    tokens = yes_no_ids(tokenizer)
    encoded = {}
    procis = args.source.startswith("procis-")
    for g in (g for step in updates for g in step):
        if g.case not in encoded:
            query = procis_query(tokenizer, g.query) if procis else g.query
            encoded[g.case] = qwen_batch(tokenizer, query, list(g.texts), 640 if procis else 512,
                                         PROCIS_INSTRUCTION if procis else RANK_INSTRUCTION)
    if prior:
        saved = ROOT / prior["checkpoints"][-1]["adapter"]
        model = PeftModel.from_pretrained(model, saved, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-5)
    if prior:
        state = torch.load(saved / "optimizer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
    resumable = args.max_updates or (args.source == "technical" and not args.groups and args.model.endswith("4b"))
    records, checkpoints = (prior["steps"], prior["checkpoints"]) if prior else ([], [])
    start = time.perf_counter()
    for step, update in enumerate(updates[first_step:stop], first_step + 1):
        optimizer.zero_grad(set_to_none=True)
        model.train()
        exposures = sum(len(g.ids) for g in update)
        losses = []
        for group in update:
            batch, _ = encoded[group.case]
            inputs_on_gpu = batch.to("cuda")
            scale = len(group.ids) / exposures
            if low_memory and len(group.ids) > 2:
                with torch.no_grad():
                    reference = relevance(model, inputs_on_gpu, tokens)
                reference.requires_grad_(True)
                loss = group_loss(F, reference, group, args.objective) * scale
                gradient, = torch.autograd.grad(loss, reference)
                for lo in range(0, len(group.ids), 2):
                    selection = {key: value[lo:lo + 2] for key, value in inputs_on_gpu.items()}
                    relevance(model, selection, tokens).backward(gradient[lo:lo + 2].detach())
            else:
                logits = relevance(model, inputs_on_gpu, tokens)
                loss = group_loss(F, logits, group, args.objective) * scale
                loss.backward()
            losses.append(loss.item())
        grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item()
        optimizer.step()
        records.append({"step": step, "loss": sum(losses), "gradient_norm": grad})
        if step not in checks:
            continue
        target = ADAPTERS / args.tag / str(step)
        model.save_pretrained(ROOT / target, save_embedding_layers=False)
        digest = hashlib.sha256((ROOT / target / "adapter_model.safetensors").read_bytes()).hexdigest()
        if resumable:
            torch.save({"optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state()}, ROOT / target / "optimizer.pt")
        checkpoints.append({"step": step, "adapter": target.as_posix(), "sha256": digest,
                            "counts": exposure_counts(updates[:step])})
        manifest = {"revision": revision, "config": vars(args), "steps": records, "checkpoints": checkpoints,
                    "completed": step == len(updates), "planned_steps": len(updates),
                    "seconds": time.perf_counter() - start + (prior["seconds"] if prior else 0),
                    "peak_mib": max(torch.cuda.max_memory_allocated() / 2**20, prior["peak_mib"] if prior else 0),
                    "low_memory_4b": low_memory,
                    "token_truncations": sum(count for _, count in encoded.values()),
                    "schedule": scheduled, "input_sha256": input_digest}
        interim = path.with_suffix(".json.tmp")
        write(interim, manifest)
        (ROOT / interim).replace(ROOT / path)
        print(args.tag, step, len(updates), round(manifest["seconds"], 2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("audit", "train"))
    parser.add_argument("--model", choices=("qwen-reranker", "qwen-reranker-4b"), default="qwen-reranker")
    parser.add_argument("--source", choices=("technical", "followir", "mixed", "sequential",
                                            "procis-original", "procis-ordinary", "procis-collective"), default="technical")
    parser.add_argument("--policy", choices=("verified", "hard", "partial", "balanced", "mined"), default="verified")
    parser.add_argument("--objective", choices=("graded", "conventional"), default="graded")
    parser.add_argument("--variant", choices=("standard", "ordinary-reversal", "verified-reversal",
                                             "real-only", "artificial", "behavior", "downweighted"),
                        default="standard")
    parser.add_argument("--groups", type=int, default=0, help="Zero uses every eligible technical scenario")
    parser.add_argument("--epochs", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-updates", type=int, default=0)
    parser.add_argument("--cohort-seed", type=int, help="Fix technical training membership independently of the optimization seed")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tag", default="verified")
    args = parser.parse_args()
    if args.action == "audit":
        dataset, docs = technical_assets()
        report = census(dataset["train"])
        write(OUT / "eligibility.json", report)
        write(OUT / "sampling_interventions.json", sampling_audit(dataset, docs))
        print(report)
        return
    import torch
    if torch.cuda.device_count() != 1 or min(args.groups, args.max_updates) < 0 or not args.tag.replace("-", "").isalnum():
        parser.error("Expose one GPU and use a valid group limit and tag")
    if args.objective == "conventional" and args.variant == "downweighted":
        parser.error("Uncertainty weights require the graded objective")
    if args.source != "technical" and (args.groups or args.epochs != 1 or args.policy != "verified" or args.variant != "standard"):
        parser.error("External comparisons use the fixed 300-passage matched budget")
    if args.source != "technical" and args.cohort_seed is not None:
        parser.error("Cohort seeds apply to technical training")
    if args.variant != "standard" and (args.epochs != 1 or args.policy != "verified" or args.groups not in (0, 100)):
        parser.error("Variant comparisons use a single matched 100-group pass")
    train(args)


if __name__ == "__main__":
    main()
