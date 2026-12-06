"""Build reusable independent dense indexes and compare open retrieval."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

from .evidence_context import choose_context
from .pilot import ROOT, load, order, rrf, write
from .pretrained import EMBED_INSTRUCTION, RANK_INSTRUCTION, qwen_batch, yes_no_ids
from .qwen_research import data_sources, representation
from .scaling_retrieval import SectionBM25, make_result, metrics, page_key, version_alias

OUT = Path("experiments/optimization")
INDEX = ROOT / "data/raw/optimization_indexes"
INPUTS = ("broad_devbase_sections.jsonl", "official_supplement_sections.jsonl")


def corpus():
    parents = defaultdict(list)
    hashes = {}
    for source in INPUTS:
        path = ROOT / "data/raw" / source
        with path.open("rb") as stream:
            hashes[source] = hashlib.file_digest(stream, "sha256").hexdigest()
        with path.open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                parents[page_key(row["url"])].append(row)
    return dict(sorted(parents.items())), hashes


def views(rows, layout):
    if layout == "sections":
        return [r["title"] + "\n" + r["text"] for r in rows]
    head = rows[0]["title"] + "\n" + rows[0]["text"]
    if len(rows) == 1:
        return [head]
    # A second query-independent view spreads short excerpts across the rest of the parent.
    step = max(1, (len(rows) - 1) // 4)
    body = "\n".join(row["text"][:140] for row in rows[1::step][:4])
    return [head, rows[0]["title"] + "\n" + body]


def load_encoder(name):
    import torch
    import transformers as tr
    model_id, revision = load("configs/models.json")[name]
    tokenizer = tr.AutoTokenizer.from_pretrained(model_id, revision=revision,
                                                   padding_side="left" if name == "qwen-embedding" else "right")
    model = tr.AutoModel.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16).cuda().eval()
    return model, tokenizer


def encode(model, tokenizer, name, texts, *, query=False, limit=192, batch=48):
    import torch
    from torch.nn.functional import normalize
    if query:
        prefix = (f"Instruct: {EMBED_INSTRUCTION}\nQuery: " if name == "qwen-embedding"
                  else "Represent this sentence for searching relevant passages: ")
        texts = [prefix + item for item in texts]
    vectors = []
    with torch.inference_mode():
        for offset in range(0, len(texts), batch):
            inputs = tokenizer(texts[offset:offset+batch], truncation=True, max_length=limit, padding=True,
                               return_tensors="pt").to("cuda")
            features = model(**inputs).last_hidden_state
            vectors.append(normalize(features[:, -1 if name == "qwen-embedding" else 0].float(), dim=1).cpu())
    return torch.cat(vectors)


def ranked(scores, parent_ids, depth=100):
    result = {}
    for score, url in zip(scores, parent_ids, strict=True):
        result[url] = max(result.get(url, -float("inf")), float(score))
    return {url: result[url] for url in order(result)[:depth]}


def record(name, results, **meta):
    groups = sorted({r["group"] for r in results})
    write(OUT / f"{name}.json", {"summary": metrics(results),
          "groups": {group: metrics([r for r in results if r["group"] == group]) for group in groups},
          "predictions": results, **meta})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("dense", "lexical", "rerank"))
    parser.add_argument("--model", choices=("bge", "qwen-embedding"), default="bge")
    parser.add_argument("--layout", choices=("parents", "sections"), default="parents")
    parser.add_argument("--read-index", action="store_true")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--tag", default="")
    parser.add_argument("--pool", default="qwen-embedding-hybrid")
    parser.add_argument("--rerank-depth", type=int, default=10, choices=(10, 20))
    args = parser.parse_args()
    if bool(args.adapter) != bool(args.tag) or (args.tag and not args.tag.replace("-", "").isalnum()):
        parser.error("Use a new alphanumeric tag for the adapted index")
    start = time.perf_counter()
    if args.mode != "lexical":
        import numpy as np
        import torch
    if args.mode != "lexical" and torch.cuda.device_count() != 1:
        parser.error("Expose one GPU")
    dataset, docs = data_sources()
    cases = [(split, row) for split, rows in dataset["evaluation"].items() for row in rows]
    parents, fingerprints = corpus()
    universe = set(parents)
    alias = {version_alias(u) for u in universe}
    queries = [representation(row["queries"][0], "consolidated")[0] for _, row in cases]
    index_data = {"corpus_sha256": fingerprints, "parents": len(parents),
                  "sections": sum(map(len, parents.values())), "layout": args.layout}
    output = defaultdict(list)
    if args.mode == "lexical":
        owners = [url for url, items in parents.items() for _ in items]
        texts = [r["title"] + "\n" + r["text"] for items in parents.values() for r in items]
        index = SectionBM25(dict(enumerate(texts)))
        for (group, case), q in zip(cases, queries, strict=True):
            values = index.score(q)
            selection = ranked(values.values(), [owners[i] for i in values])
            output["lexical"].append(make_result(case, docs, list(selection), universe, group, alias))
    elif args.mode == "dense":
        model, tokenizer = load_encoder(args.model)
        adapter_suffix = f"-{args.tag}" if args.tag else ""
        suffix = (f"-{args.layout}" if args.layout != "parents" else "") + adapter_suffix
        base = INDEX / f"{args.model}-{args.layout}{adapter_suffix}"
        metadata = {**index_data, "model": load("configs/models.json")[args.model], "max_input": 192}
        if args.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, ROOT / args.adapter).eval()
            metadata["adapter_sha256"] = hashlib.sha256((ROOT / args.adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
        encode_start = time.perf_counter()
        if args.read_index:
            stored = load(base.with_suffix(".json"))
            if stored["metadata"] != metadata:
                raise ValueError("Index provenance no longer matches the corpus")
            matrix = torch.from_numpy(np.load(base.with_suffix(".npy"), allow_pickle=False))
            owners = stored["owners"]
            if len(matrix) != len(owners) or set(owners) != universe:
                raise ValueError("Incomplete parent coverage in the stored index")
        else:
            owners, texts = [], []
            for url, rows in parents.items():
                chunks = views(rows, args.layout)
                texts.extend(chunks)
                owners.extend([url] * len(chunks))
            matrix = encode(model, tokenizer, args.model, texts)
            INDEX.mkdir(parents=True, exist_ok=True)
            np.save(base.with_suffix(".npy"), matrix.numpy().astype("float16"), allow_pickle=False)
            write(base.with_suffix(".json"), {"metadata": metadata, "owners": owners})
            matrix = matrix.half()
        # Keep the index resident in host memory. A single exact matrix product scores every view.
        clauses = [representation(c["queries"][0], "decomposition") for _, c in cases]
        vector = encode(model, tokenizer, args.model, [*queries, *(q for lst in clauses for q in lst)], query=True)
        scores = (vector.numpy() @ matrix.float().numpy().T).tolist()
        lexical = {r["scenario"]: r["urls"] for r in load(OUT / "lexical.json")["predictions"]}
        offset = len(cases)
        for i, (group, case) in enumerate(cases):
            direct = ranked(scores[i], owners, 300)
            per_req = [ranked(row, owners, 300) for row in scores[offset:offset+len(clauses[i])]]
            offset += len(clauses[i])
            hybrid = order(rrf([direct, {url: -j for j, url in enumerate(lexical[case["id"]])}]))[:100]
            for method, urls in (("", list(direct)[:100]), ("-hybrid", hybrid),
                                 ("-requirements", order(rrf([direct, *per_req]))[:100])):
                output[args.model + method + suffix].append(make_result(case, docs, urls, universe, group, alias))
        index_data.update(metadata, views=len(owners), encode_and_search_seconds=time.perf_counter()-encode_start)
    else:
        import transformers as tr
        model_id, revision = load("configs/models.json")["qwen-reranker"]
        tok = tr.AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
        model = tr.AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16).cuda().eval()
        yes, no = yes_no_ids(tok)
        pools = {r["scenario"]: r["urls"][:args.rerank_depth] for r in load(OUT / f"{args.pool}.json")["predictions"]}
        for (group, case), q in zip(cases, queries, strict=True):
            scores = {}
            urls = pools[case["id"]]
            for offset in range(0, len(urls), 6):
                batch = urls[offset:offset+6]
                text = [choose_context({"title": parents[u][0]["title"],
                                       "text": "\n\n".join(r["text"] for r in parents[u])},
                                       case["queries"][0], diversified=True, budget=3000) for u in batch]
                inp, _ = qwen_batch(tok, q, text, 1024, RANK_INSTRUCTION)
                with torch.inference_mode():
                    logits = model(**inp.to("cuda"), logits_to_keep=1, use_cache=False).logits[:, -1].float()
                scores.update(zip(batch, (logits[:, yes] - logits[:, no]).tolist(), strict=True))
            row = make_result(case, docs, order(scores), universe, group, alias)
            row["scores"] = scores
            output[f"open-rerank-{args.pool}-{args.rerank_depth}"].append(row)
    for name, results in output.items():
        record(name, results, **index_data, runtime_seconds=time.perf_counter()-start,
               peak_mib=torch.cuda.max_memory_allocated()/1024**2 if args.mode != "lexical" else None)


if __name__ == "__main__":
    main()
