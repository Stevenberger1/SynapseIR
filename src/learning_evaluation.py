"""Freeze shared retrieved and fixed candidate pools and compare reranker checkpoints."""

import argparse
import hashlib
import math
import time
from collections import Counter
from pathlib import Path
from statistics import mean

from .accuracy_sections import INDEX, aggregate
from .accuracy_train import inputs
from .evidence_context import choose_context
from .learning import OUTPUT, load_model, relevance
from .optimization_retrieval import corpus, encode, load_encoder, ranked
from .pilot import ROOT, load, order, rrf, write
from .pretrained import RANK_INSTRUCTION, qwen_batch, yes_no_ids
from .qwen_research import representation
from .scaling_retrieval import SectionBM25, page_key, version_alias

PLAN = Path("data/raw/learning_evaluation_plan.json")


def balanced_subset(cases, limit):
    families = {}
    for row in cases:
        families.setdefault(row["family"], []).append(row)
    output = []
    for index in range(max(map(len, families.values()), default=0)):
        for family in sorted(families):
            if index < len(families[family]):
                output.append(families[family][index])
                if len(output) == limit:
                    return output
    return output


def source_metadata(row, ids):
    states = {}
    for doc in ids:
        judgment = row.get("judgments", {}).get(doc)
        state = "positive" if doc in row["positive_ids"] else "unjudged"
        coverage = 1. if state == "positive" else None
        if judgment and row["requirements"]:
            coverage = judgment["supported"] / len(row["requirements"])
            if not judgment["joint"] and judgment["contradicted"]:
                state = "incompatible"
            elif not judgment["joint"] and not any(c["label"] == "unknown" for c in judgment["cells"].values()):
                state = "verified_partial"
        states[doc] = {"state": state, "coverage": coverage}
    return states


def study_queries(source, docs, payload):
    historical = []
    for family, rows in source["evaluation"].items():
        if family == "unseen_api_families":
            continue
        for case in rows:
            historical.append({**case, "family": family, "evaluation_set": "legacy",
                               "reference_urls": sorted({page_key(docs[d]["url"]) for d in case["positive_ids"]})})
    fresh = [{**case, "evaluation_set": "expanded", "reference_urls": case["positive_ids"]}
             for case in payload["cases"]]
    return historical, fresh


def retrieve():
    import numpy as np

    parents, hashes = corpus()
    source, docs, prior_dev = inputs(True)
    payload = load("data/learning/development_open.json")
    if hashes != payload["corpus_sha256"]:
        raise ValueError("The development source references target a different corpus")
    historical, fresh = study_queries(source, docs, payload)
    titles = [r[0]["title"] for r in parents.values()]
    universe = list(parents)
    owners = np.repeat(np.arange(len(parents)), [len(rows) for rows in parents.values()])
    texts = [r["title"] + "\n" + r["text"] for rows in parents.values() for r in rows]
    lexical = SectionBM25(dict(enumerate(texts)))
    queries = [representation(case["queries"][0], "consolidated")[0] for case in fresh]
    lexical_rankings = []
    for query in queries:
        scores = lexical.score(query)
        lexical_rankings.append(list(ranked(scores.values(), [universe[owners[i]] for i in scores], depth=100)))
    del lexical, texts
    name = "qwen-embedding"
    model, tokenizer = load_encoder(name)
    encoded = encode(model, tokenizer, name, queries, query=True, limit=192).numpy()
    shard_scores = []
    last = 0
    for manifest_path in sorted((INDEX / name).glob("*.json")):
        manifest = load(manifest_path)
        vectors_file = manifest_path.with_suffix(".npy")
        with vectors_file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if (manifest["first"] != last or manifest["sha256"] != digest
                or manifest["metadata"]["corpus_sha256"] != hashes
                or manifest["metadata"]["model"] != load("configs/models.json")[name]):
            raise ValueError("The reused section index is incomplete or stale")
        vector = np.load(vectors_file, allow_pickle=False).astype("float32")
        last = manifest["last"]
        shard_scores.append(encoded @ vector.T)
    if last != len(owners):
        raise ValueError("Expected a vector for every section")
    results = {}
    for case, vector, lex in zip(fresh, np.concatenate(shard_scores, axis=1), lexical_rankings, strict=True):
        parent_scores = dict(zip(parents, aggregate(vector, owners, len(parents), "top-two").tolist(), strict=True))
        dense = {url: parent_scores[url] for url in order(parent_scores)[:300]}
        blend = rrf([dense, {url: -rank for rank, url in enumerate(lex)}])
        results[case["id"]] = order(blend)[:50]
    prior = load("experiments/accuracy/sections-qwen-embedding-top-two-hybrid.json")
    if prior["metadata"]["corpus_sha256"] != hashes:
        raise ValueError("Legacy pools were produced on a different corpus")
    results.update({r["scenario"]: r["urls"][:50] for r in prior["predictions"]})
    catalog = {url: {"title": title, "text": "\n\n".join(r["text"] for r in parents[url])}
               for url, title in zip(parents, titles, strict=True)}
    archived = load("data/accuracy/authored_challenge.json")["cases"]
    docs.update({row["id"]: row for row in load("data/raw/accuracy_authored_documents.json")})
    closed = [dict(row, family=family, evaluation_set="expanded") for family, row in
              [*prior_dev, *(("pandas", case) for case in archived)]]
    fixed = []
    open_cases = [*balanced_subset(historical, 8), *balanced_subset(fresh, 8)]
    open_ids = {row["id"] for row in open_cases}
    for case in [*historical, *fresh, *closed]:
        observed = case["queries"][0]
        query, = representation(observed, "consolidated")
        sid = case["id"]
        from_corpus = "scope" in case
        if from_corpus:
            ids = list(dict.fromkeys([*results[sid][:8], *case["positive_ids"]]))
            candidates = catalog
        else:
            ids = case["candidate_ids"]
            candidates = docs
        rank_data = {"id": sid, "family": case["family"], "split": case["evaluation_set"],
                     "query": query, "answerable": bool(case["positive_ids"]),
                     "positives": case["positive_ids"], "states": source_metadata(case, ids)}
        fixed.append({**rank_data, "ids": ids,
                      "texts": [choose_context(candidates[d], observed, diversified=True, budget=1600) for d in ids]})
    opened = []
    retrieval = []
    for case in [*historical, *fresh]:
        sid = case["id"]
        urls = results[sid]
        assert len(set(urls)) == 50
        positives = set(case["reference_urls"])
        aliases = {version_alias(url) for url in positives}
        known_states = {page_key(docs[d]["url"]): meta for d, meta in
                        source_metadata(case, case["candidate_ids"]).items()} if case["evaluation_set"] == "legacy" else {}
        states = {}
        for url in urls:
            if url in positives:
                states[url] = {"state": "positive", "coverage": 1.}
            elif url in known_states:
                states[url] = known_states[url]
            elif version_alias(url) in aliases:
                states[url] = {"state": "version_alias", "coverage": None}
            else:
                states[url] = {"state": "unjudged", "coverage": None}
        retrieval.append({"id": sid, "family": case["family"], "split": case["evaluation_set"], "urls": urls,
                          "positives": sorted(positives), "state_by_url": {u: x["state"] for u, x in states.items()}})
        if sid in open_ids:
            observed = case["queries"][0]
            query, = representation(observed, "consolidated")
            opened.append({"id": sid, "family": case["family"], "split": case["evaluation_set"], "query": query,
                           "answerable": bool(positives), "ids": urls, "states": states, "positives": sorted(positives),
                           "texts": [choose_context(catalog[url], observed, diversified=True, budget=1600) for url in urls]})
    manifest = {"corpus_sha256": hashes, "development_sha256": payload["cases_sha256"],
                "fixed_cases": len(fixed), "expanded": sum(r["split"] == "expanded" for r in fixed),
                "open_case_ids": [r["id"] for r in opened]}
    write(PLAN, {**manifest, "fixed": fixed, "open": opened})
    write(OUTPUT / "retrieval.json", {**manifest, "predictions": retrieval})
    print("prepared", len(fixed), "fixed and", len(opened), "open cases", flush=True)


def evaluate_ranking(row, ids, raw):
    ranked_docs = order({doc: raw[doc] for doc in ids})
    good = set(row["positives"])
    first = ranked_docs[0]
    meta = row["states"][first]
    gain = sum(1 / math.log2(index + 2) for index, doc in enumerate(ranked_docs[:10]) if doc in good)
    ideal = sum(1 / math.log2(index + 2) for index in range(min(10, len(good & set(ids)))))
    return {"id": row["id"], "split": row["split"], "family": row["family"], "answerable": row["answerable"],
            "candidate_has_positive": bool(good & set(ids)), "known_full_at_1": first in good,
            "known_hit_at_5": bool(good & set(ranked_docs[:5])), "top_state": meta["state"],
            "coverage_at_1": meta["coverage"], "accepted": raw[first] > 0,
            "ndcg_at_10": gain / ideal if ideal else None, "ranking": ranked_docs}


def summary(rows):
    known_coverage = [row["coverage_at_1"] for row in rows if row["coverage_at_1"] is not None]
    ranked_dcg = [row["ndcg_at_10"] for row in rows if row["ndcg_at_10"] is not None]
    counts = Counter(row["top_state"] for row in rows)
    return {"cases": len(rows), "answerable": sum(row["answerable"] for row in rows),
            "candidate_has_positive": sum(row["candidate_has_positive"] for row in rows),
            "known_full_at_1": sum(row["known_full_at_1"] for row in rows), "known_hit_at_5": sum(row["known_hit_at_5"] for row in rows),
            "coverage_at_1_judged_mean": mean(known_coverage) if known_coverage else None, "coverage_at_1_judged_count": len(known_coverage),
            "no_answer": sum(not row["answerable"] for row in rows),
            "false_accept_no_answer": sum(row["accepted"] and not row["answerable"] for row in rows),
            "accepted_known_positive": sum(row["accepted"] and row["known_full_at_1"] for row in rows),
            "accepted_unjudged": sum(row["accepted"] and row["top_state"] in {"unjudged", "version_alias"} for row in rows),
            "known_incompatible_accepts": sum(row["accepted"] and row["top_state"] == "incompatible" for row in rows),
            "top_states": counts, "ndcg_at_10_retrievable": mean(ranked_dcg) if ranked_dcg else None}


def summarize(rows):
    return {scope: summary([row for row in rows if row["split"] == scope or row["family"] == scope])
            for scope in sorted({row["split"] for row in rows} | {row["family"] for row in rows})}


def score(args):
    import torch
    from peft import PeftModel

    start = time.perf_counter()
    path = OUTPUT / f"{args.tag}-eval.json"
    if (ROOT / path).exists() and not args.open_only:
        raise ValueError("Use a fresh evaluation tag")
    plan = load(PLAN)
    existing = load(path) if args.open_only else None
    if existing is not None:
        config = existing["config"]
        requested = str(args.adapter.as_posix()) if args.adapter else None
        if (existing["development_sha256"] != plan["development_sha256"]
                or existing["corpus_sha256"] != plan["corpus_sha256"]
                or config["model"] != args.model or config["adapter"] != requested
                or "open" in existing or config["intermediate"]):
            raise ValueError("Open evaluation requires the matching completed fixed run")
    model, tokenizer, revision = load_model(args.model)
    if args.adapter:
        model = PeftModel.from_pretrained(model, ROOT / args.adapter).eval()
    tokens = yes_no_ids(tokenizer)

    @torch.inference_mode()
    def measures(row):
        values = []
        for offset in range(0, len(row["ids"]), args.batch_size):
            tokens_batch, _ = qwen_batch(tokenizer, row["query"], row["texts"][offset:offset + args.batch_size],
                                         512, RANK_INSTRUCTION)
            values.extend(relevance(model, tokens_batch.to("cuda"), tokens).tolist())
        return dict(zip(row["ids"], values, strict=True))

    opened = {}
    if existing is None:
        fixed = []
        cases = balanced_subset(plan["fixed"], 28) if args.intermediate else plan["fixed"]
        for row in cases:
            values = measures(row)
            fixed.append({**evaluate_ranking(row, row["ids"], values), "scores": values})
        config = {**vars(args), "adapter": str(args.adapter.as_posix()) if args.adapter else None}
        manifest = {"config": config, "checkpoint": revision, "corpus_sha256": plan["corpus_sha256"],
                    "development_sha256": plan["development_sha256"], "fixed": summarize(fixed), "fixed_predictions": fixed,
                    "seconds": time.perf_counter() - start}
        # The fixed benchmark is preserved if a time-limited open evaluation reaches its bound.
        write(path, manifest)
    else:
        manifest = existing
    if not args.intermediate and not args.fixed_only:
        for row in plan["open"]:
            values = measures(row)
            opened[row["id"]] = {"scores": values, "depths": {str(depth): evaluate_ranking(row, row["ids"][:depth], values)
                                                              for depth in (20, 50)}}
        write(path, {**manifest, "open": {str(depth): summary([row["depths"][str(depth)] for row in opened.values()])
                                        for depth in (20, 50)}, "open_predictions": opened,
                     "open_batch_size": args.batch_size, "seconds": (manifest["seconds"] if args.open_only else 0)
                     + time.perf_counter() - start, "peak_mib": torch.cuda.max_memory_allocated() / 2**20})
    print(args.tag, len(manifest["fixed_predictions"]), len(opened), round(time.perf_counter()-start, 2), flush=True)


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("retrieve", "score"))
    parser.add_argument("--model", choices=("qwen-reranker", "qwen-reranker-4b"), default="qwen-reranker")
    parser.add_argument("--tag", default="pretrained-compact")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--intermediate", action="store_true")
    parser.add_argument("--fixed-only", action="store_true")
    parser.add_argument("--open-only", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or args.batch_size < 1:
        parser.error("Expose one GPU and use a positive batch size")
    if args.open_only and (args.intermediate or args.fixed_only):
        parser.error("Choose a single evaluation mode")
    if args.action == "retrieve":
        retrieve()
    else:
        score(args)


if __name__ == "__main__":
    main()
