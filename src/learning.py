"""Run complete matched Qwen training schedules with candidate-level exposure accounting."""

import argparse
import hashlib
import random
import time
from collections import Counter
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

from .accuracy_train import family_order, inputs
from .evidence_context import choose_context
from .pilot import ROOT, load, order, write
from .pretrained import RANK_INSTRUCTION, qwen_batch, yes_no_ids
from .qwen_research import representation

OUTPUT = Path("experiments/learning")
WEIGHTS = Path("data/raw/learning_adapters")


@dataclass(frozen=True)
class Group:
    case: str
    family: str
    query: str
    ids: tuple
    texts: tuple
    positives: tuple
    grades: tuple
    weights: tuple
    no_answer: bool = False


def labeled_targets(case, ids):
    positives, grades, weights = [], [], []
    for doc in ids:
        judgment = case["judgments"][doc]
        positive = doc in case["positive_ids"]
        contradicted = judgment["contradicted"] > 0
        uncertain = any(cell["label"] == "unknown" for cell in judgment["cells"].values())
        positives.append(positive)
        grade = .6 * judgment["supported"] / len(case["requirements"])
        grades.append(1. if positive else 0. if contradicted else grade)
        weights.append(.25 if uncertain and not positive and not contradicted else 1.)
    return tuple(positives), tuple(grades), tuple(weights)


def common_candidates(original, corrected, offset, correction_study=False):
    """Schedule the same passages for the original and corrected-label comparison."""
    positives = set(original["positive_ids"])
    if not positives:
        return None
    lexical = order(original["baseline_scores"])
    good = [doc for doc in lexical if doc in positives]
    if not good:
        return None
    positive = good[offset % len(good)]
    negative = [doc for doc in lexical if doc not in positives]
    evidence = corrected if correction_study else original
    known = next((doc for doc in negative if evidence["judgments"][doc]["contradicted"]
                  and doc not in corrected["positive_ids"]), None)
    if known is None:
        return None
    changed = [doc for doc in negative if original["judgments"][doc] != corrected["judgments"][doc] and doc != known]
    near = [doc for doc in negative if doc != known and original["judgments"][doc]["supported"]]
    alternatives = [doc for doc in lexical if doc not in {positive, known}]
    choices = changed or (good[1:] if offset % 5 == 0 and positive == good[0] else []) or near or alternatives
    return (positive, known, choices[0]) if choices else None


def schedule(seed, source, corrected_labels, groups, correction_study=False, with_no_answer=False):
    original, docs, _ = inputs(True)
    revised = load("data/raw/learning_expanded_v1.json")
    by_id = {row["id"]: row for row in revised["train"]}
    additions = [row for row in revised["train"] if row["generation"] == "independent_runtime_signature"]
    docs.update(load("data/raw/learning_expanded_documents.json"))
    rng = random.Random(seed)
    technical_count = {"technical": groups, "mixed": groups // 2, "followir": 0}[source]
    external_count = {"technical": 0, "mixed": 3 * groups // 4, "followir": 3 * groups // 2}[source]
    if source != "technical" and groups % 4:
        raise ValueError("Source comparisons require a group budget divisible by four")
    technical = []
    previous = family_order(original["train"], seed)
    previous.sort(key=lambda row: row["judgments"] == by_id[row["id"]]["judgments"])
    fresh = family_order(additions, seed)
    # Keep newly admitted families in the actual exposure schedule while preserving older
    # groups where source corrections can change targets.
    records = [row for pair in zip_longest(previous, fresh) for row in pair if row is not None]
    for record in records:
        if len(technical) == technical_count:
            break
        revised_case = by_id[record["id"]]
        candidates = common_candidates(record, revised_case, len(technical), correction_study)
        if candidates is None:
            continue
        case = revised_case if corrected_labels else record
        observed = case["queries"][0]
        query, = representation(observed, "consolidated")
        contexts = tuple(choose_context(docs[doc], observed, diversified=True, budget=1600) for doc in candidates)
        technical.append(Group(case["id"], case.get("family") or case["topic"], query, candidates, contexts,
                               *labeled_targets(case, candidates)))
    if len(technical) != technical_count:
        raise ValueError(f"Only {len(technical)} eligible technical groups (requested {technical_count})")
    if with_no_answer:
        no_answer_cases = load("data/learning/no_answer_training.json")["cases"]
        replacements = rng.sample(range(len(technical)), len(no_answer_cases))
        for index, row in zip(replacements, no_answer_cases, strict=True):
            query, = representation(row["query"], "consolidated")
            texts = tuple(choose_context(docs[doc], row["query"], diversified=True, budget=1600)
                          for doc in row["selected"])
            technical[index] = Group(row["id"], row["family"], query, tuple(row["selected"]), texts,
                                     (False, False, False), (0., 0., 0.), (1., 1., 1.), True)
        # Preserve the RNG state used to order the matched technical-only control.
        rng.seed(seed)
    external = []
    if external_count:
        for row in rng.sample(load("data/raw/accuracy_external.json"), external_count):
            ids = tuple("followir:" + hashlib.sha256(text.encode()).hexdigest()[:20] for text in row["texts"])
            query, = representation(row["query"], "consolidated")
            external.append(Group(row["id"], "FollowIR", query, ids, tuple(t[:1600] for t in row["texts"]),
                                  (True, False), (1., 0.), (1., 1.)))
    rng.shuffle(technical)
    rng.shuffle(external)
    # Two technical triples or three external pairs per update, for six scored documents.
    updates = [technical[i:i+2] for i in range(0, len(technical), 2)]
    updates.extend(external[i:i+3] for i in range(0, len(external), 3))
    final_short_update = updates.pop() if source == "technical" and groups % 2 else None
    rng.shuffle(updates)
    if any(sum(len(group.ids) for group in update) != 6 for update in updates):
        raise ValueError("Expected exactly six passages per optimizer update")
    if final_short_update:
        updates.append(final_short_update)
    if len({group.case for update in updates for group in update}) != technical_count + external_count:
        raise ValueError("One pass must use distinct scenario IDs")
    return updates


def load_model(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo, revision = load("configs/models.json")[name]
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=torch.bfloat16).cuda().eval()
    return model, tok, [repo, revision]


def relevance(model, batch, tokens):
    yes, no = tokens
    logits = model(**batch, logits_to_keep=1, use_cache=False).logits[:, -1].float()
    return logits[:, yes] - logits[:, no]


def group_loss(F, logits, group, method):
    grades = logits.new_tensor(group.grades)
    weights = logits.new_tensor(group.weights)
    if group.no_answer:
        return F.binary_cross_entropy_with_logits(logits, grades)
    if method == "conventional":
        positive = logits.new_tensor(group.positives).bool()
        # Unresolved candidates never serve as definitive pairwise negatives.
        negative = ~positive & (weights == 1.)
        return F.softplus(-(logits[positive, None] - logits[None, negative])).mean()
    targets = grades * weights
    return -((targets / targets.sum()) * F.log_softmax(logits + weights.log(), dim=0)).sum()


def train(args):
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model

    destination = OUTPUT / f"{args.tag}-train.json"
    if (ROOT / destination).exists():
        raise ValueError("Choose an unused run tag")
    torch.manual_seed(args.seed)
    updates = schedule(args.seed, args.source, args.corrected, args.groups, args.correction_study, args.with_no_answer)
    groups = [group for update in updates for group in update]
    model, tokenizer, checkpoint = load_model(args.model)
    tokens = yes_no_ids(tokenizer)
    tokens_by_case = {group.case: [qwen_batch(tokenizer, group.query, [text], 512, RANK_INSTRUCTION)[0]
                                   for text in group.texts] for group in groups}
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-5)
    records, checkpoints = [], []
    start = time.perf_counter()
    for step, update in enumerate(updates, 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        batch_exposures = sum(len(group.ids) for group in update)
        for group in update:
            batches = [batch.to("cuda") for batch in tokens_by_case[group.case]]
            with torch.no_grad():
                cached = torch.cat([relevance(model, batch, tokens) for batch in batches])
            cached.requires_grad_(True)
            loss = group_loss(F, cached, group, args.method) * (len(group.ids) / batch_exposures)
            partials, = torch.autograd.grad(loss, cached)
            for batch, partial in zip(batches, partials, strict=True):
                relevance(model, batch, tokens).backward(partial.detach().reshape(1))
            losses.append(loss.item())
        grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item()
        optimizer.step()
        records.append({"update": step, "loss": sum(losses), "pre_clip_gradient": grad})
        if step not in {len(updates)//2, len(updates)}:
            continue
        path = WEIGHTS / args.tag / str(step)
        model.save_pretrained(ROOT / path, save_embedding_layers=False)
        weights_file = ROOT / path / "adapter_model.safetensors"
        digest = hashlib.sha256(weights_file.read_bytes()).hexdigest()
        checkpoints.append({"update": step, "weights": path.as_posix(), "sha256": digest})
        write(destination, {"config": vars(args), "revision": checkpoint, "gpu": torch.cuda.get_device_name(),
                            "steps": records, "checkpoints": checkpoints, "planned_updates": len(updates),
                            "seconds": time.perf_counter() - start, "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
                            "scenarios": len(groups), "passage_exposures": sum(len(g.ids) for g in groups),
                            "unique_documents": len({doc for group in groups for doc in group.ids}),
                            "families": Counter(group.family for group in groups),
                            "schedule": [[{"case": g.case, "ids": g.ids, "positive": g.positives, "grades": g.grades,
                                           "weights": g.weights, "family": g.family, "no_answer": g.no_answer}
                                          for g in batch] for batch in updates]})
        print(args.tag, step, len(updates), round(time.perf_counter() - start, 2), flush=True)


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("qwen-reranker", "qwen-reranker-4b"), default="qwen-reranker")
    parser.add_argument("--method", choices=("conventional", "graded"), required=True)
    parser.add_argument("--source", choices=("technical", "followir", "mixed"), default="technical")
    parser.add_argument("--corrected", action="store_true")
    parser.add_argument("--correction-study", action="store_true")
    parser.add_argument("--with-no-answer", action="store_true")
    parser.add_argument("--groups", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not args.tag.replace("-", "").isalnum():
        parser.error("Expose one GPU and use a plain output tag")
    cap = 167 if args.source == "technical" else 116
    if not 4 <= args.groups <= cap:
        parser.error(f"Use a bounded full pass with a group budget from 4 to {cap}")
    if args.correction_study and (args.source != "technical" or args.method != "graded"):
        parser.error("The source-correction comparison uses the same graded objective in both arms")
    if args.with_no_answer and (args.source != "technical" or args.method != "graded" or args.groups < 12):
        parser.error("No-answer supervision replaces 12 groups in a technical graded schedule")
    train(args)


if __name__ == "__main__":
    main()
