"""Recover the frozen open comparison and score only its missing baselines."""
import argparse
import math
from pathlib import Path

from scripts.summarize_final_checks import PREVIOUS, paired, plan_hash
from src.accuracy_sections import INDEX, aggregate
from src.optimization_retrieval import SectionBM25, corpus, encode, load_encoder, ranked
from src.pilot import ROOT, load, order, rrf, write

RAW = Path("data/raw/wrap")
RESULT = Path("experiments/final_checks/presentation_baselines.json")


def prepare():
    cases = load("data/raw/completion_evaluation.json")["open"]
    write(RAW / "plan.json", {"fixed": [{**r, "ids": r["ids"][:20], "texts": r["texts"][:20]} for r in cases]})
    queries = {r["id"]: r["query"] for r in cases if r["split"] == "expanded"}
    write(RAW / "queries.json", queries)


def embed():
    import numpy as np

    queries = load(RAW / "queries.json")
    model, tokenizer = load_encoder("qwen-embedding")
    vectors = encode(model, tokenizer, "qwen-embedding", list(queries.values()), query=True, limit=192)
    np.save(ROOT / RAW / "query_vectors.npy", vectors.numpy(), allow_pickle=False)
    write(RAW / "query_vectors_meta.json", {"queries": plan_hash(RAW / "queries.json"),
                                          "revision": load("configs/models.json")["qwen-embedding"],
                                          "vectors": plan_hash(RAW / "query_vectors.npy")})


def prompted():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = load("configs/models.json")["qwen-generator"]
    tok = AutoTokenizer.from_pretrained(revision[0], revision=revision[1], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(revision[0], revision=revision[1], dtype=torch.bfloat16).cuda().eval()
    variants = {}
    for answer in ("yes", "no"):
        variants[answer] = sorted({ids[0] for spelling in (answer, answer.title(), answer.upper())
                                   for prefix in ("", " ") if len(ids := tok.encode(prefix + spelling, add_special_tokens=False)) == 1})
    question = ("Does the passage establish that one technical option can satisfy every requirement in the request "
                "together? Reply with Yes or No only. Treat unsupported capabilities as unestablished.")
    rows = load(RAW / "plan.json")["fixed"]
    entries = []
    for row in rows:
        for doc, passage in zip(row["ids"], row["texts"], strict=True):
            body = f"{question}\nRequest:\n{row['query']}\nPassage:\n"
            def chat(text):
                return tok.apply_chat_template([{"role": "user", "content": text}], enable_thinking=False,
                                               tokenize=False, add_generation_prompt=True)
            overhead = len(tok.encode(chat(body), add_special_tokens=False))
            doc_ids = tok.encode(passage, add_special_tokens=False)[:max(0, 512 - overhead)]
            ids = tok.encode(chat(body + tok.decode(doc_ids)), add_special_tokens=False)
            while len(ids) > 512 and doc_ids:
                doc_ids = doc_ids[:max(0, len(doc_ids) - (len(ids) - 512))]
                ids = tok.encode(chat(body + tok.decode(doc_ids)), add_special_tokens=False)
            if len(ids) > 512:
                raise ValueError("The request exceeds the prompted baseline budget")
            entries.append((row["id"], doc, {"input_ids": ids}))
    entries.sort(key=lambda row: len(row[2]["input_ids"]))
    predictions = {r["id"]: {} for r in rows}
    with torch.inference_mode():
        for offset in range(0, len(entries), 12):
            batch = entries[offset:offset + 12]
            encoded = tok.pad([item[2] for item in batch], return_tensors="pt").to("cuda")
            logits = model(**encoded, logits_to_keep=1, use_cache=False).logits[:, -1].float()
            scores = logits[:, variants["yes"]].logsumexp(1) - logits[:, variants["no"]].logsumexp(1)
            for (case, doc, _), score in zip(batch, scores.tolist(), strict=True):
                predictions[case][doc] = score
    write(RAW / "prompted.json", {"config": {"context": 512, "prompt": question, "yes_no_ids": variants},
                                 "revision": revision, "plan_sha256": plan_hash(RAW / "plan.json"),
                                 "predictions": [{"id": case, "scores": scores} for case, scores in predictions.items()]})


def retrieval():
    import numpy as np

    parents, hashes = corpus()
    ledger = load("experiments/learning/retrieval.json")
    if ledger["corpus_sha256"] != hashes:
        raise ValueError("The archived corpus differs from the open benchmark")
    meta = load(RAW / "query_vectors_meta.json")
    name = "qwen-embedding"
    if (meta["queries"] != plan_hash(RAW / "queries.json") or meta["vectors"] != plan_hash(RAW / "query_vectors.npy")
            or meta["revision"] != load("configs/models.json")[name]):
        raise ValueError("Unexpected query embedding inputs")
    query = np.load(ROOT / RAW / "query_vectors.npy", allow_pickle=False)
    queries = load(RAW / "queries.json")
    universe = list(parents)
    owners = np.repeat(np.arange(len(parents)), [len(rows) for rows in parents.values()])
    lexical = SectionBM25(dict(enumerate(row["title"] + "\n" + row["text"]
                                       for group in parents.values() for row in group)))
    paths = sorted((INDEX / name).glob("*.json"))
    sections = []
    last = 0
    for path in paths:
        m = load(path)
        vector = path.with_suffix(".npy")
        if (m["first"] != last or m["sha256"] != plan_hash(vector)
                or m["metadata"]["corpus_sha256"] != hashes or m["metadata"]["model"] != meta["revision"]):
            raise ValueError(f"Unexpected section index {path}")
        sections.append(query @ np.load(vector, allow_pickle=False).astype("float32").T)
        last = m["last"]
    if last != len(owners):
        raise ValueError("Incomplete section index")
    legacy_dense = load("experiments/accuracy/sections-qwen-embedding-top-two.json")
    if legacy_dense["metadata"]["corpus_sha256"] != hashes:
        raise ValueError("Legacy dense ranks have a different corpus")
    lex = {r["scenario"]: r["urls"][:20] for r in load("experiments/optimization/lexical.json")["predictions"]}
    dense = {r["scenario"]: r["urls"][:20] for r in legacy_dense["predictions"]}
    fused = {r["id"]: r["urls"][:20] for r in ledger["predictions"]}
    mismatch = []
    for (case, sentence), vector in zip(queries.items(), np.concatenate(sections, axis=1), strict=True):
        scores = lexical.score(sentence)
        lexical_rank = list(ranked(scores.values(), [universe[owners[i]] for i in scores], depth=100))
        dense_scores = dict(zip(universe, aggregate(vector, owners, len(universe), "top-two").tolist(), strict=True))
        dense_rank = order(dense_scores)[:300]
        recreated = order(rrf([{url: dense_scores[url] for url in dense_rank},
                               {url: -i for i, url in enumerate(lexical_rank)}]))[:20]
        if recreated != fused[case]:
            mismatch.append(case)
        lex[case], dense[case] = lexical_rank[:20], dense_rank[:20]
    write(RAW / "retrieval.json", {"bm25": {k: lex[k] for k in fused}, "embedding": {k: dense[k] for k in fused},
                                  "rrf": fused, "recreated_top20_order_mismatches": mismatch})


def report():
    cases = {r["id"]: r for r in load(RAW / "plan.json")["fixed"]}
    ledger = {r["id"]: r for r in load("experiments/learning/retrieval.json")["predictions"]}
    retrievers = load(RAW / "retrieval.json")
    result = {"scope": "Frozen open development, answerable cases, known references",
              "pool_sha256": plan_hash("data/raw/completion_evaluation.json"),
              "recreated_top20_order_mismatches": retrievers["recreated_top20_order_mismatches"], "methods": {}}
    rankings = {name: retrievers[name] for name in ("bm25", "embedding", "rrf")}
    evidence = {}
    for name, file in (("bge", RAW / "presentation-bge-eval.json"), ("prompted", RAW / "prompted.json")):
        path = ROOT / file
        if not path.is_file():
            raise FileNotFoundError(f"Missing verified worker output: {path}")
        run = load(file)
        if run["plan_sha256"] != plan_hash(RAW / "plan.json"):
            raise ValueError("Mismatched reranking plan")
        for r in run["predictions"]:
            if set(r["scores"]) != set(cases[r["id"]]["ids"]) or not all(map(math.isfinite, r["scores"].values())):
                raise ValueError("Mismatched reranking candidates")
        rankings[name] = {r["id"]: order(r["scores"]) for r in run["predictions"]}
        evidence[name] = {"revision": run["revision"], "config": {k: v for k, v in run["config"].items()
                                                                  if k in {"context", "model", "prompt", "yes_no_ids"}}}
    for label, prefix in (("pretrained-0.6b", "open-pretrained-compact"), ("graded-partial-0.6b", "open-adapted-compact"),
                          ("pretrained-4b", "open-pretrained-4b"), ("ordinary-4b", "open-adapted-4b")):
        ranking = {}
        for file in sorted((ROOT / PREVIOUS).glob(prefix + "-shard*-eval.json")):
            run = load(file)
            if run["plan_sha256"] != result["pool_sha256"]:
                raise ValueError("Archived Qwen used a different evaluation plan")
            for row in run["predictions"]:
                if row["id"] in ranking:
                    raise ValueError("Duplicate archived Qwen prediction")
                ranking[row["id"]] = row["depths"]["20"]["ranking"]
        rankings[label] = ranking
        if any(set(rank) != set(cases[k]["ids"]) for k, rank in rankings[label].items()):
            raise ValueError("Archived Qwen used different candidates")
    eligible = {k: row for k, row in ledger.items() if row["positives"]}
    known = {}
    for name, ranks in rankings.items():
        if ranks.keys() != cases.keys():
            raise ValueError(f"Incomplete rankings for {name}")
        known[name] = {k: {"family": row["family"], "known_full_at_1": ranks[k][0] in row["positives"]}
                       for k, row in eligible.items()}
        result["methods"][name] = {"answerable": len(eligible), "known_hit_at_20": sum(
            bool(set(ranks[k][:20]) & set(row["positives"])) for k, row in eligible.items()),
            "known_full_at_1": sum(row["known_full_at_1"] for row in known[name].values())}
    for name in rankings:
        if name != "rrf":
            result["methods"][name]["paired_vs_rrf"] = paired(known["rrf"], known[name])
    result["extra_rerankers"] = evidence
    result["case_ranks"] = {
        k: {name: {"first": ranks[k][0],
                   "first_known_reference_rank": next(
                       (i for i, url in enumerate(ranks[k][:20], 1) if url in row["positives"]), None)}
            for name, ranks in rankings.items()} for k, row in ledger.items()}
    write(RESULT, result)


def demo(case):
    """Replay an archived development case on a clean checkout."""
    result = load(RESULT)
    if case not in result["case_ranks"]:
        raise ValueError(f"Unknown development case: {case}")
    conversations = {row["id"]: row["queries"][0]
                     for row in load("data/learning/development_open.json")["cases"]}
    conversations.update({row["case"]: row["conversation"]
                          for batch in load("data/completion/blind_open_completion.json")["batches"] for row in batch})
    print(f"Archived development replay: {case}\n")
    if case in conversations:
        print(conversations[case], "\n")
    for name in ("bm25", "embedding", "rrf", "pretrained-4b", "ordinary-4b"):
        row = result["case_ranks"][case][name]
        hit = row["first_known_reference_rank"]
        print(f"{name:>15}  exact reference rank: {hit or 'outside top 20'}\n{' ' * 17}{row['first']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "embed", "prompted", "retrieval", "report", "demo"))
    parser.add_argument("--case", default="remote-context")
    args = parser.parse_args()
    if args.stage == "demo":
        demo(args.case)
        return
    {"prepare": prepare, "embed": embed, "prompted": prompted, "retrieval": retrieval, "report": report}[args.stage]()


if __name__ == "__main__":
    main()
