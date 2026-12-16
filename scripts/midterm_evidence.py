"""Compute every number in the midterm evidence package from saved artifacts. No model is run."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from fractions import Fraction
from math import comb
from pathlib import Path
from statistics import mean, median

from scripts.open_review_coverage import NEGATIVE, POSITIVE, assessments, inventory, original_label
from scripts.summarize_completion import bootstrap
from src.accuracy_train import inputs
from src.completion import technical_assets
from src.evidence_context import normalized
from src.learning_evaluation import study_queries
from src.optimization_retrieval import corpus, page_key
from src.pilot import ROOT, load, order
from src.pretrained import QWEN_PREFIX, QWEN_SUFFIX, RANK_INSTRUCTION
from src.qwen_research import representation

OUT = ROOT / "reports/midterm_evidence/data"
PLAN_SHA = {"data/raw/learning_evaluation_plan.json": "dae43e137c08127ed4e2e3f42297db10857e70012d859a05cfa779ba199084cf",
            "data/raw/completion_evaluation.json": "6c5cc35c7d34cbb3ae97b277fb9c3ab8e0cf31cc436ab00baff030c746bad50a"}
C, L, F = "experiments/completion/", "experiments/learning/", "experiments/final_checks/"
EXAMPLE = "within-ml-06"
A, B, G = "A learning study", "B completion study", "C local RTX 4070 study"


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def table(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, keys, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def preds(path):
    run = load(path)
    return {r["id"]: r for r in run.get("predictions", run.get("fixed_predictions"))}


def compare(a, b, cases):
    """Paired first-rank comparison with the project's family bootstrap and an exact McNemar test."""
    families, wins, losses = defaultdict(list), 0, 0
    for k in cases:
        d = int(b[k]["known_full_at_1"]) - int(a[k]["known_full_at_1"])
        wins += d > 0
        losses += d < 0
        families[a[k]["family"]].append(d)
    lo, hi = bootstrap(families)
    n = wins + losses
    p = min(1., 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n) if n else 1.
    return {"wins": wins, "losses": losses, "ci_low_pp": round(100 * lo, 1), "ci_high_pp": round(100 * hi, 1), "mcnemar_p": round(p, 3)}


def flat(path, updates=None):
    return [g for b in load(path)["schedule"][:updates] for g in b]


# 1. Results -----------------------------------------------------------------------------------
# Protocol, label, size, prediction file stem, training file stem. Every trained row is read at 50 updates.
RUNS = [
    (A, "Pretrained", "0.6B", L + "pretrained-compact", None),
    (A, "Conventional pairwise LoRA", "0.6B", L + "conventional-compact", L + "conventional-compact"),
    (A, "Listwise LoRA, near-binary targets", "0.6B", L + "graded-compact", L + "graded-compact"),
    (A, "FollowIR only, seed 42", "0.6B", L + "followir-compact", L + "followir-compact"),
    (A, "FollowIR only, seed 7", "0.6B", L + "followir-seed7-compact", L + "followir-seed7-compact"),
    (A, "Mixed technical and FollowIR", "0.6B", L + "mixed-compact", L + "mixed-compact"),
    (A, "Pretrained", "4B", L + "pretrained-4b", None),
    (A, "Conventional pairwise LoRA", "4B", L + "conventional-4b", L + "conventional-4b"),
    (A, "Listwise LoRA, near-binary targets", "4B", L + "graded-4b", L + "graded-4b"),
    (B, "Pretrained", "0.6B", C + "fixed-pretrained-compact", None),
    (B, "Listwise, binary targets, hard negatives", "0.6B", C + "fixed-scale-compact-50", C + "scale-compact"),
    (B, "Listwise, coverage targets, same hard negatives", "0.6B", C + "fixed-hard-compact", C + "hard-compact"),
    (B, "Listwise, coverage targets, partial negatives, seed 42", "0.6B", C + "fixed-partial-compact", C + "partial-compact"),
    (B, "Listwise, coverage targets, partial negatives, seed 7", "0.6B", C + "fixed-partial-compact-seed7", C + "partial-compact-seed7"),
    (B, "Listwise, coverage targets, partial negatives, seed 13", "0.6B", C + "fixed-partial-compact-seed13", C + "partial-compact-seed13"),
    (B, "Listwise, coverage targets, requirement-balanced negatives", "0.6B", C + "fixed-balanced-compact", C + "balanced-compact"),
    (B, "FollowIR only, seed 13", "0.6B", C + "fixed-followir-compact-seed13", C + "followir-compact-seed13"),
    (B, "FollowIR then technical", "0.6B", C + "fixed-sequential-compact", C + "sequential-compact"),
    (B, "Reversal data, listwise binary", "0.6B", C + "fixed-reversal-compact", C + "reversal-compact"),
    (B, "Reversal data, conventional pairwise", "0.6B", C + "fixed-reversal-conventional-compact", C + "reversal-conventional-compact"),
    (B, "Pretrained", "4B", C + "fixed-pretrained-4b", None),
    (B, "Listwise, binary targets, hard negatives", "4B", C + "fixed-scale-4b-50", C + "scale-4b"),
    (B, "Ordinary 4B (reversal control), seed 42", "4B", C + "fixed-reversal-control-4b", C + "reversal-control-4b"),
    (B, "Reversal data, listwise binary", "4B", C + "fixed-reversal-4b", C + "reversal-4b"),
    (B, "Reversal data, conventional pairwise", "4B", C + "fixed-reversal-conventional-4b", C + "reversal-conventional-4b"),
    (B, "FollowIR only, seed 42", "4B", C + "fixed-followir-4b", C + "followir-4b"),
    (B, "Mixed technical and FollowIR", "4B", C + "fixed-mixed-4b", C + "mixed-4b"),
    (G, "Pretrained", "4B", F + "local-4070-pretrained-4b", None),
    (G, "Listwise, coverage targets, hard negatives", "4B", F + "local-4070-hard-4b", C + "local-4070-hard-4b"),
    (G, "Listwise, coverage targets, partial negatives", "4B", F + "local-4070-partial-4b", C + "local-4070-partial-4b"),
]
EVAL_OF = {train: ev for *_, ev, train in RUNS if train}
CONTRASTS = [
    ("A", "0.6B", "yes", "Objective: pairwise to listwise", L + "conventional-compact", L + "graded-compact"),
    ("A", "4B", "yes", "Objective: pairwise to listwise", L + "conventional-4b", L + "graded-4b"),
    ("B", "0.6B", "yes", "Targets: binary to coverage-graded, both listwise", C + "scale-compact", C + "hard-compact"),
    ("B", "0.6B", "yes", "Negative choice: hard to partial, both coverage-graded", C + "hard-compact", C + "partial-compact"),
    ("B", "0.6B", "yes", "Negative choice: partial to requirement-balanced", C + "partial-compact", C + "balanced-compact"),
    ("B", "0.6B", "yes", "Objective on reversal data: listwise binary to pairwise", C + "reversal-compact", C + "reversal-conventional-compact"),
    ("B", "4B", "yes", "Objective on reversal data: listwise binary to pairwise", C + "reversal-4b", C + "reversal-conventional-4b"),
    ("C", "4B", "yes", "Negative choice: hard to partial, both coverage-graded", C + "local-4070-hard-4b", C + "local-4070-partial-4b"),
    ("B to C", "4B", "no", "Targets binary to coverage, but hardware, software and scoring batch also differ", C + "scale-4b", C + "local-4070-hard-4b"),
    ("A to B", "0.6B", "no", "Two runs called graded: cases, candidates, labels and scorer all differ", L + "graded-compact", C + "scale-compact"),
]


def results(fixed):
    exp = [k for k, r in fixed.items() if r["split"] == "expanded" and r["answerable"]]
    leg = [k for k, r in fixed.items() if r["split"] == "legacy"]
    none = [k for k, r in fixed.items() if not r["answerable"]]
    hits = lambda p, ks: sum(p[k]["known_full_at_1"] for k in ks)
    base, rows, audit = {}, [], []
    for protocol, label, size, ev, tr in RUNS:
        p = preds(ev + "-eval.json")
        if any(set(p[k]["scores"]) != set(r["ids"]) for k, r in fixed.items()):
            raise ValueError(f"Candidate pools differ in {ev}")
        row = {"protocol": protocol, "model": size, "method": label, "expanded_full_at_1": hits(p, exp), "expanded_n": len(exp),
               "legacy_full_at_1": hits(p, leg), "legacy_n": len(leg),
               "no_answer_false_accepts": sum(p[k]["accepted"] for k in none), "no_answer_n": len(none)}
        if tr is None:
            base[protocol, size] = p
        else:
            groups, config = flat(tr + "-train.json", 50), load(tr + "-train.json")["config"]
            row |= {f"vs_pretrained_{k}": v for k, v in compare(base[protocol, size], p, exp).items()}
            row |= {"seed": config["seed"], "train_groups": len(groups), "updates": 50,
                    "passage_exposures": sum(len(g["ids"]) for g in groups),
                    "partial_credit_slots": sum(0 < v < 1 for g in groups for v in g["grades"]),
                    "objective": config.get("method") or config.get("objective", "graded"), "train_file": tr + "-train.json"}
        rows.append({**row, "eval_file": ev + "-eval.json"})
    table("fixed_pool_results", rows)
    for protocol, size, controlled, change, a, b in CONTRASTS:
        x, y = flat(a + "-train.json", 50), flat(b + "-train.json", 50)
        p, q = preds(EVAL_OF[a] + "-eval.json"), preds(EVAL_OF[b] + "-eval.json")
        same = [(g, h) for g, h in zip(x, y) if g["case"] == h["case"] and g["ids"] == h["ids"]]
        credit = lambda groups: sum(0 < v < 1 for g in groups for v in g["grades"])
        audit.append({"protocol": protocol, "model": size, "single_factor": controlled, "what_changed": change,
                      "control": Path(a).name, "intervention": Path(b).name,
                      "groups_same_case_and_order": sum(g["case"] == h["case"] for g, h in zip(x, y)),
                      "groups_identical_candidates": len(same), "groups": len(x),
                      "slots_with_different_target": sum(u != v for g, h in same for u, v in zip(g["grades"], h["grades"])),
                      "partial_credit_slots_control": credit(x), "partial_credit_slots_intervention": credit(y),
                      "shared_training_cases": len({g["case"] for g in x} & {g["case"] for g in y}),
                      "control_expanded": hits(p, exp), "intervention_expanded": hits(q, exp), "expanded_n": len(exp),
                      "control_legacy": hits(p, leg), "intervention_legacy": hits(q, leg), "legacy_n": len(leg),
                      **compare(p, q, exp), "eval_control": EVAL_OF[a] + "-eval.json", "eval_intervention": EVAL_OF[b] + "-eval.json"})
    table("supervision_reconciliation", audit)


# 2. EDA ---------------------------------------------------------------------------------------
NAMES = ("full", "verified partial", "verified nonmatch", "unresolved")


def category(case, doc):
    j = case["judgments"][doc]
    if doc in case["positive_ids"]:
        return "full"
    if not j["contradicted"] and any(c["label"] == "unknown" for c in j["cells"].values()):
        return "unresolved"
    return "verified partial" if j["supported"] else "verified nonmatch"


def quantiles(v):
    v = sorted(v)
    return {"n": len(v), "p10": v[round(.1 * (len(v) - 1))], "p50": median(v), "p90": v[round(.9 * (len(v) - 1))],
            "max": v[-1], "over_512": sum(x > 512 for x in v)}


def speakers(text):
    return len(set(re.findall(r"^([^:\n]{1,40}):", text, flags=re.M)))


def shingles(text, n=8):
    w = re.findall(r"\w+", text.casefold())
    return {tuple(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def digest(text):
    return hashlib.sha256(normalized(text).casefold().encode()).hexdigest()


def eda(tok, development, open_plan, dev_queries, dev_docs):
    dataset, docs = technical_assets()
    train = {c["id"]: c for c in dataset["train"]}
    saved = load(F + "presentation_eda.json")
    headline = flat(C + "partial-compact-train.json")
    sets = {"Whole dataset": [(c, d) for c in train.values() for d in c["candidate_ids"]]}
    for name, stem in (("Headline run, partial negatives", "partial-compact"), ("Hard-negative run", "hard-compact"),
                       ("Largest schedule, partial negatives", "scale-partial-compact")):
        sets[name] = [(train[g["case"]], d) for g in flat(C + stem + "-train.json") for d in g["ids"]]
    cats, hist, labels = [], [], []
    for name, pairs in sets.items():
        count = Counter(category(*p) for p in pairs)
        cats.append({"set": name, "cases": len({c["id"] for c, _ in pairs}), "candidates": len(pairs), **{n: count[n] for n in NAMES}})
        h = Counter((str(Fraction(c["judgments"][d]["supported"], len(c["requirements"]))), category(c, d)) for c, d in pairs)
        hist += [{"set": name, "supported_fraction": b, **{n: h[b, n] for n in NAMES}} for b in ("0", "1/4", "1/3", "1/2", "2/3", "3/4", "1")]
        cells = Counter(x["label"] for c, d in pairs for x in c["judgments"][d]["cells"].values())
        labels.append({"set": name, "cells": sum(cells.values()), **{k: cells[k] for k in ("supported", "contradicted", "unknown")}})
    old = saved["training"]["candidate_exposures_by_label"]
    # The rebuilt dataset has to reproduce the totals archived before this package existed.
    if ({k: labels[0][k] for k in saved["training"]["labels"]} != saved["training"]["labels"]
            or [cats[0][n] for n in NAMES] != [old[k] for k in ("full", "partial_with_contradiction", "contradiction_without_support", "unresolved")]):
        raise ValueError("The rebuilt training data disagrees with the archived EDA")
    table("eda_candidate_categories", cats)
    table("eda_coverage_distribution", hist)
    table("eda_requirement_labels", labels)
    used = [train[g["case"]] for g in headline]
    structure = [{"set": name, "cases": len(rows), "measure": what, "value": k, "count": v}
                 for name, rows in (("Whole training set", list(train.values())), ("Headline run", used), ("Open development", development))
                 for what, f in (("speakers", lambda c: speakers(c["queries"][0])), ("requirements", lambda c: len(c["requirements"])))
                 for k, v in sorted(Counter(map(f, rows)).items())]
    table("eda_structure", structure)
    domains = Counter(c["domain"] for c in used)
    table("eda_domains", [{"domain": k, "whole_dataset": v, "headline_run": domains[k]}
                          for k, v in Counter(c["domain"] for c in train.values()).most_common()])
    table("eda_open_families", [{"family": k, "cases": v} for k, v in Counter(c["family"] for c in development).most_common()])
    doc_ids = sorted({d for c in train.values() for d in c["candidate_ids"]})
    used_docs = sorted({d for g in headline for d in g["ids"]})
    texts = {"Training conversations": [c["queries"][0] for c in train.values()],
             "Open development conversations": [c["queries"][0] for c in development],
             "Training documents, all": [docs[d]["text"] for d in doc_ids],
             "Training documents, headline run": [docs[d]["text"] for d in used_docs],
             "Selected open passages": [t for r in open_plan for t in r["texts"][:20]]}
    lengths = {k: [len(e.ids) for e in tok.encode_batch(v, add_special_tokens=False)] for k, v in texts.items()}
    for new, prior in (("Training documents, all", "Unique training document IDs"), ("Selected open passages", "Top-20 selected passage exposures")):
        s = saved["token_lengths"][prior]
        if (max(lengths[new]), sum(x > 512 for x in lengths[new])) != (s["max"], s["above_512_raw_tokens"]):
            raise ValueError(f"Token lengths disagree with the archive: {new}")
    save("eda_token_lengths", lengths)
    table("eda_token_length_summary", [{"component": k, **quantiles(v)} for k, v in lengths.items()])

    grams = {d: shingles(docs[d]["text"]) for d in doc_ids}
    inverse = defaultdict(set)
    for d, v in grams.items():
        for x in v:
            inverse[x].add(d)
    near = []
    for d, text in dev_docs.items():
        v = shingles(text)
        hit = Counter(e for x in v for e in inverse.get(x, ()))
        if hit:
            e, n = min(hit.items(), key=lambda pair: (-pair[1], pair[0]))
            near.append({"development_doc": d, "training_doc": e, "share_of_development_text": round(n / len(v), 3),
                         "jaccard": round(n / len(v | grams[e]), 3)})
    table("eda_train_development_document_overlap", sorted(near, key=lambda r: -r["share_of_development_text"]))
    internal = []
    for a in doc_ids:
        for b, n in Counter(e for x in grams[a] for e in inverse[x] if e > a).items():
            j = n / len(grams[a] | grams[b])
            if j >= .8:
                internal.append({"a": a, "b": b, "jaccard": round(j, 3)})
    table("eda_training_near_duplicates", sorted(internal, key=lambda r: -r["jaccard"]))
    train_text = {digest(docs[d]["text"]) for d in doc_ids}
    queries = {digest(q) for c in train.values() for q in c["queries"]}
    save("eda_quality", {
        "training_cases": len(train), "distinct_candidate_pools": len({tuple(sorted(c["candidate_ids"])) for c in train.values()}),
        "cases_with_an_unresolved_candidate": sum(any(category(c, d) == "unresolved" for d in c["candidate_ids"]) for c in train.values()),
        "cases_without_a_full_match": sum(not c["positive_ids"] for c in train.values()),
        "unknown_cells_whole_dataset": [labels[0]["unknown"], labels[0]["cells"]],
        "unknown_cells_headline_run": [labels[1]["unknown"], labels[1]["cells"]],
        "eligibility_tiers": load(C + "eligibility.json")["tiers"],
        "repeated_training_conversations": len(train) - len({digest(c["queries"][0]) for c in train.values()}),
        "training_documents": len(doc_ids), "headline_run_distinct_documents": len(used_docs),
        "training_documents_repeating_another_text": len(doc_ids) - len(train_text),
        "training_document_pairs_with_jaccard_over_0.8": len(internal),
        "development_documents_checked": len(dev_docs),
        "development_documents_identical_to_training": sum(digest(t) in train_text for t in dev_docs.values()),
        "development_documents_half_covered_by_a_training_document": sum(r["share_of_development_text"] >= .5 for r in near),
        "development_conversations_checked": len(dev_queries),
        "development_conversations_identical_to_training": sum(digest(q) in queries for q in dev_queries)})


# 3 and 4. Requirement metrics and errors --------------------------------------------------------
def requirement_metrics(judged):
    rows = []
    for protocol, label, size, ev, _ in RUNS:
        p = preds(ev + "-eval.json")
        pairs = right = cases = beat = 0
        low, high = [], []
        for k, c in judged.items():
            score, good = p[k]["scores"], c["positive_ids"]
            part = [d for d in c["candidate_ids"] if category(c, d) == "verified partial"]
            if not good:
                continue
            if part:
                cases += 1
                beat += max(score[g] for g in good) > max(score[d] for d in part)
                pairs += len(good) * len(part)
                right += sum(score[g] > score[d] for g in good for d in part)
            cells = c["judgments"][p[k]["ranking"][0]]["cells"].values()
            low.append(mean(x["label"] == "supported" for x in cells))
            high.append(mean(x["label"] != "contradicted" for x in cells))
        rows.append({"protocol": protocol, "model": size, "method": label, "cases_full_above_every_partial": beat, "cases_n": cases,
                     "pairs_full_above_partial": right, "pairs_n": pairs, "pair_accuracy": round(right / pairs, 4),
                     "coverage_at_1_unknown_as_unmet": round(mean(low), 4), "coverage_at_1_unknown_as_met": round(mean(high), 4),
                     "coverage_cases": len(low), "eval_file": ev + "-eval.json"})
    table("requirement_metrics_judged_pools", rows)


METHODS = {"bm25": "BM25", "embedding": "Qwen Embedding 0.6B", "rrf": "Hybrid RRF", "bge": "RRF + BGE reranker",
           "prompted": "RRF + zero-shot Qwen3 0.6B", "pretrained-0.6b": "RRF + pretrained Qwen 0.6B",
           "graded-partial-0.6b": "RRF + coverage-graded Qwen 0.6B", "pretrained-4b": "RRF + pretrained Qwen 4B",
           "ordinary-4b": "RRF + ordinary LoRA Qwen 4B"}
OUTCOMES = ("Known reference first", "Valid alternative first", "Verified partial above known full", "Incompatible above known full",
            "Unresolved above known full", "Known reference not retrieved")


def open_metrics(development):
    ledger, top = inventory()
    provisional, human = assessments(ledger, top)
    if human:
        raise ValueError("Independent judgments now exist, so the provisional wording needs updating")
    base = load(F + "presentation_baselines.json")
    size = {c["id"]: len(c["requirements"]) for c in development}
    answer = [k for k, r in ledger.items() if r["positives"]]
    rank = {m: {k: base["case_ranks"][k][m]["first_known_reference_rank"] for k in answer} for m in METHODS}
    known = {m: {k: {"family": ledger[k]["family"], "known_full_at_1": r == 1} for k, r in v.items()} for m, v in rank.items()}
    rows, by_size, errors, detail = [], [], [], []
    for m, label in METHODS.items():
        verdict = {k: provisional.get(top[m][k]) or original_label(ledger, top[m][k]) for k in answer}
        state = {k: "full" if v in POSITIVE else "wrong" if v in NEGATIVE else "unresolved" for k, v in verdict.items()}

        def scores(ks):
            s = Counter(state[k] for k in ks)
            return {"known_full_at_1": sum(rank[m][k] == 1 for k in ks), "known_hit_at_5": sum((rank[m][k] or 99) <= 5 for k in ks),
                    "known_hit_at_20": sum(rank[m][k] is not None for k in ks), "source_checked_full_at_1": s["full"],
                    "unresolved_at_1": s["unresolved"], "source_checked_upper_bound": s["full"] + s["unresolved"]}
        row = {"method": label, "answerable": len(answer), **scores(answer)}
        if any(row[k] != base["methods"][m][k] for k in ("known_full_at_1", "known_hit_at_20")):
            raise ValueError(f"Open results disagree with the archive for {m}")
        if m != "rrf":
            row |= {f"vs_rrf_{a}": b for a, b in compare(known["rrf"], known[m], answer).items()}
        rows.append(row)
        for n in (2, 3):
            ks = [k for k in answer if size[k] == n]
            by_size.append({"method": label, "requirements": n, "cases": len(ks), **scores(ks)})
        tally = Counter()
        for k in answer:
            v, r = verdict[k], rank[m][k]
            kind = OUTCOMES[0 if r == 1 else 1 if state[k] == "full" else 5 if r is None
                            else 2 if v == "verified_partial" else 3 if v in NEGATIVE else 4]
            tally[kind] += 1
            detail.append({"method": label, "case": k, "family": ledger[k]["family"], "requirements": size[k], "outcome": kind,
                           "known_reference_rank": r, "first_document": top[m][k][1], "first_document_verdict": v})
        errors += [{"method": label, "outcome": o, "cases": tally[o], "answerable": len(answer)} for o in OUTCOMES]
    table("open_retrieval_results", rows)
    table("open_by_requirement_count", by_size)
    table("error_partition", errors)
    table("error_cases", detail)
    return detail


def no_answer():
    rows = []
    for size, name in (("0.6B", "compact"), ("4B", "4b")):
        for scope, stem in (("Fixed pool", "fixed"), ("Compatibility probe", "compatibility")):
            path = C + f"{stem}-pretrained-{name}-eval.json"
            p = list(preds(path).values())
            yes = [r for r in p if r["answerable"] and r["known_full_at_1"]]
            rows.append({"model": f"Pretrained Qwen {size}", "set": scope, "no_answer_cases": sum(not r["answerable"] for r in p),
                         "wrongly_accepted": sum(r["accepted"] for r in p if not r["answerable"]),
                         "answerable_cases": sum(r["answerable"] for r in p), "known_full_first": len(yes),
                         "known_full_first_and_accepted": sum(r["accepted"] for r in yes), "source": path})
        runs = [r["depths"]["20"] for path in sorted((ROOT / C).glob(f"open-pretrained-{name}-shard*-eval.json"))
                for r in load(path.relative_to(ROOT))["predictions"]]
        yes = [r for r in runs if r["answerable"] and r["known_full_at_1"]]
        rows.append({"model": f"Pretrained Qwen {size}", "set": "Open retrieval", "no_answer_cases": sum(not r["answerable"] for r in runs),
                     "wrongly_accepted": sum(r["accepted"] for r in runs if not r["answerable"]), "answerable_cases": sum(r["answerable"] for r in runs),
                     "known_full_first": len(yes), "known_full_first_and_accepted": sum(r["accepted"] for r in yes),
                     "source": C + f"open-pretrained-{name}-shard*-eval.json"})
    table("no_answer", rows)


def visibility(tok, development, open_plan, parents, detail):
    """Share of each recorded evidence section that survives passage selection and the 512-token cut."""
    encode = lambda t: tok.encode(t, add_special_tokens=False).ids
    room = 512 - len(encode(QWEN_PREFIX)) - len(encode(QWEN_SUFFIX))
    body = lambda row, text: encode(f"<Instruct>: {RANK_INSTRUCTION}\n<Query>: {row['query']}\n<Document>: {text}")
    words = lambda t: re.findall(r"\w+", t.casefold())
    sections = {r["id"]: r["text"] for rows in parents.values() for r in rows}
    plan = {r["id"]: r for r in open_plan}
    outcome = {d["case"]: d["outcome"] for d in detail if d["method"] == METHODS["pretrained-4b"]}
    rows, cut, absent = [], 0, 0
    for c in development:
        for ev in c.get("evidence", []) if c["requirements"] and c.get("scope") == "source_checked_open_reference" else []:
            row, url = plan[c["id"]], page_key(ev["url"])
            if url not in row["ids"][:20]:
                absent += 1
                continue
            ids = body(row, row["texts"][row["ids"].index(url)])
            cut += len(ids) > room
            seen = " ".join(words(tok.decode(ids[:room])))
            for need, sid in zip(c["requirements"], ev["sections"], strict=True):
                w = words(sections[sid])
                grams = [" ".join(w[i:i + 6]) for i in range(max(1, len(w) - 5))]
                rows.append({"case": c["id"], "requirement": need, "reference": url, "evidence_section": sid,
                             "share_of_evidence_visible": round(mean(g in seen for g in grams), 3), "outcome_pretrained_4b": outcome[c["id"]]})
    table("evidence_visibility", rows)
    worst = {}
    for r in rows:
        key = r["case"], r["reference"]
        worst[key] = min(worst.get(key, 1), r["share_of_evidence_visible"])
    share = [r["share_of_evidence_visible"] for r in rows]
    inputs_cut = [len(body(r, t)) > room for r in open_plan for t in r["texts"][:20]]
    summary = {"population": "Known references inside the top 20, corpus-authored answerable open cases, 512-token input",
               "references_checked": len(worst), "references_outside_top20": absent, "reference_inputs_truncated": cut,
               "requirement_evidence_pairs": len(rows), "pairs_under_20pct_visible": sum(s < .2 for s in share),
               "pairs_20_to_80pct_visible": sum(.2 <= s < .8 for s in share), "pairs_at_least_80pct_visible": sum(s >= .8 for s in share),
               "all_top20_inputs": len(inputs_cut), "all_top20_inputs_truncated": sum(inputs_cut),
               "archived_28_case_anchor_probe": load(C + "context_visibility.json")["metrics"]}
    for t in (.2, .5):
        hidden = [k for k, v in worst.items() if v < t]
        shown = [k for k in worst if k not in hidden]
        first = lambda ks: sum(outcome[k[0]] == OUTCOMES[0] for k in ks)
        summary[f"a_requirement_under_{int(t * 100)}pct_visible"] = {
            "references": len(hidden), "ranked_first_by_pretrained_4b": first(hidden),
            "other_references": len(shown), "others_ranked_first": first(shown)}
    # Consolidation removes speaker labels, three stock phrases and one filler line. Check nothing else goes missing.
    stock = r"^(?:We need this capability\.|For my part, this is essential\.|Please include this\.)\s*"
    lost = []
    for c in development:
        query = normalized(representation(c["queries"][0], "consolidated")[0])
        turns = [re.sub(stock, "", re.sub(r"^[^:\n]{1,40}:\s*", "", t)).strip() for t in c["queries"][0].splitlines() if t.strip()]
        if any(normalized(t) not in query for t in turns):
            lost.append(c["id"])
    summary["consolidation"] = {"conversations_checked": len(development), "with_request_text_dropped": lost}
    save("evidence_visibility_summary", summary)


# 5. Worked example --------------------------------------------------------------------------------
def example(case_id, development, open_plan, docs, parents):
    archive = load("data/qwen_milestone/judged_cases.json")
    case = next(c for c in archive["evaluation"]["within_scikit_learn"] if c["id"] == case_id)
    row = next(r for r in open_plan if r["id"] == case_id)
    target, = next(c for c in development if c["id"] == case_id)["reference_urls"]
    paths = {"bm25": "experiments/optimization/lexical.json", "dense": "experiments/accuracy/sections-qwen-embedding-top-two.json"}
    lists = {n: next(r for r in load(p)["predictions"] if r["scenario"] == case_id)["urls"] for n, p in paths.items()}
    pool, score = row["ids"][:20], {}
    for name, stem in (("pretrained_0.6b", "open-pretrained-compact"), ("coverage_graded_0.6b", "open-adapted-compact"),
                       ("pretrained_4b", "open-pretrained-4b"), ("ordinary_4b", "open-adapted-4b")):
        for path in sorted((ROOT / C).glob(stem + "-shard*-eval.json")):
            for p in load(path.relative_to(ROOT))["predictions"]:
                if p["id"] == case_id:
                    score[name] = {u: p["scores"][u] for u in pool}
                    paths[name] = path.relative_to(ROOT).as_posix()
    place = lambda seq, u: seq.index(u) + 1 if u in seq else None
    ranks = {n: order(s) for n, s in score.items()}
    judged = {page_key(docs[d]["url"]): d for d in case["candidate_ids"]}
    provisional, _ = assessments(*inventory())
    needs = {r: archive["requirements"][r] for r in case["requirements"]}
    table(f"example_{case_id}_candidates", [
        {"rrf_rank": i, "title": parents[u][0]["title"], "url": u, "bm25_rank": place(lists["bm25"], u), "dense_rank": place(lists["dense"], u),
         **{k: v for n in score for k, v in ((f"{n}_score", round(score[n][u], 4)), (f"{n}_rank", place(ranks[n], u)))},
         **{text: case["judgments"][judged[u]]["cells"][r]["label"] if u in judged else "not judged" for r, text in needs.items()},
         "source_audit": provisional.get((case_id, u))} for i, u in enumerate(pool, 1)])
    save(f"example_{case_id}", {
        "case": case_id, "origin": "Archived constructed development conversation. The speakers are not real people.",
        "conversation": case["queries"][0], "requirements": needs, "consolidated_query": row["query"], "known_full_reference": target,
        "reference_rank": {"bm25": place(lists["bm25"], target), "dense": place(lists["dense"], target), "rrf": place(row["ids"], target),
                           **{n: place(r, target) for n, r in ranks.items()}},
        "bm25_list_depth": len(lists["bm25"]), "bm25_top10": lists["bm25"][:10], "dense_top10": lists["dense"][:10], "rrf_top20": pool,
        "reranked": {n: [{"url": u, "score": score[n][u]} for u in r] for n, r in ranks.items()},
        "closed_pool_labels": {d: {needs[r]: x["label"] for r, x in case["judgments"][d]["cells"].items()} for d in case["candidate_ids"]},
        "evidence_for_reference": {needs[r]: x.get("evidence") for r, x in case["judgments"][case["positive_ids"][0]]["cells"].items()},
        "passage_shown_to_reranker": row["texts"][pool.index(target)], "sources": paths})


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, required=True, help="tokenizer.json of Qwen/Qwen3-0.6B")
    args = parser.parse_args()
    if hashlib.sha256(args.tokenizer.read_bytes()).hexdigest() != load(F + "presentation_eda.json")["tokenizer"]["sha256"]:
        raise ValueError("Use the archived tokenizer")
    tok = Tokenizer.from_file(str(args.tokenizer))
    for path, want in PLAN_SHA.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != want:
            raise ValueError(f"{path} is not the plan the saved predictions used")
    parents, hashes = corpus()
    if hashes != load(L + "retrieval.json")["corpus_sha256"]:
        raise ValueError("The search corpus differs from the archive")
    source, docs, prior = inputs(True)
    old, fresh = study_queries(source, docs, load("data/learning/development_open.json"))
    development = old + fresh
    fixed = {r["id"]: r for r in load("data/raw/learning_evaluation_plan.json")["fixed"]}
    open_plan = load("data/raw/completion_evaluation.json")["open"]
    closed = [c for _, c in prior]
    # Only these pools have a requirement label for every candidate.
    judged = {c["id"]: c for c in old + closed if c.get("judgments") and c["id"] in fixed}
    dev_docs = {d: docs[d]["text"] for c in judged.values() for d in c["candidate_ids"]}
    dev_docs |= {u: "\n\n".join(x["text"] for x in parents[u]) for c in fresh for u in map(page_key, c["positive_ids"])}
    queries = [c["queries"][0] for c in development + closed + load("data/accuracy/authored_challenge.json")["cases"]]
    results(fixed)
    eda(tok, development, open_plan, queries, dev_docs)
    requirement_metrics(judged)
    detail = open_metrics(development)
    no_answer()
    visibility(tok, development, open_plan, parents, detail)
    example(EXAMPLE, development, open_plan, docs, parents)
    save("judged_pools", {"cases": len(judged), "answerable": sum(bool(c["positive_ids"]) for c in judged.values()),
                          "by_family": Counter(fixed[k]["family"] for k in judged),
                          "candidates": Counter(category(c, d) for c in judged.values() for d in c["candidate_ids"])})


if __name__ == "__main__":
    main()
