"""Independent exact dense retrieval with one indexed vector per corpus section."""

import argparse
import hashlib
import time
from collections import defaultdict
from pathlib import Path

from .optimization_retrieval import corpus, encode, load_encoder
from .pilot import ROOT, load, order, rrf, write
from .qwen_research import data_sources, representation
from .scaling_retrieval import make_result, metrics, version_alias

OUT = Path("experiments/accuracy")
INDEX = ROOT / "data/raw/accuracy_section_indexes"
CHUNK = 6600
TOKEN_LIMIT = 96


def aggregate(similarity, owners, size, method):
    """Reduce section scores to parent scores without using a lexical shortlist."""
    import numpy as np
    best = np.full(size, -np.inf, dtype=np.float32)
    np.maximum.at(best, owners, similarity)
    if method == "max":
        return best
    # Average the two highest section scores for each parent with two or more sections.
    section_order = np.argsort(-similarity, kind="stable")
    seen = np.zeros(size, dtype=np.int8)
    second = best.copy()
    for i in section_order:
        doc = owners[i]
        if seen[doc] == 1:
            second[doc] = similarity[i]
        if seen[doc] < 2:
            seen[doc] += 1
    return (best + second) / 2


def main():
    import numpy as np
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("build", "search"))
    parser.add_argument("--model", choices=("bge", "qwen-embedding"), required=True)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose one GPU")
    start = time.perf_counter()
    parents, fingerprints = corpus()
    urls = list(parents)
    all_sections = [(i, row) for i, rows in enumerate(parents.values()) for row in rows]
    owners = np.asarray([i for i, _ in all_sections])
    shard_count = (len(all_sections) + CHUNK - 1) // CHUNK
    metadata = {"corpus_sha256": fingerprints, "sections": len(all_sections), "parents": len(parents),
                "model": load("configs/models.json")[args.model], "limit": TOKEN_LIMIT, "shard_size": CHUNK}
    index = INDEX / args.model
    if args.mode == "build":
        if not 0 <= args.shard < shard_count:
            parser.error("Shard outside corpus")
        first, last = args.shard * CHUNK, min(len(all_sections), (args.shard+1) * CHUNK)
        target = index / f"{args.shard:02}.npy"
        model, tokenizer = load_encoder(args.model)
        texts = [row["title"] + "\n" + row["text"] for _, row in all_sections[first:last]]
        vectors = encode(model, tokenizer, args.model, texts, limit=TOKEN_LIMIT, batch=64)
        index.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".partial")
        with tmp.open("wb") as file:
            np.save(file, vectors.numpy().astype("float16"), allow_pickle=False)
        tmp.replace(target)
        with target.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        write(target.with_suffix(".json"), {"metadata": metadata, "first": first, "last": last, "sha256": digest,
                "seconds": time.perf_counter()-start, "peak_mib": torch.cuda.max_memory_allocated() / 1024**2})
        print(args.model, args.shard, first, last, flush=True)
        return

    shards = []
    for i in range(shard_count):
        path = index / f"{i:02}.npy"
        manifest = load(path.with_suffix(".json"))
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if (manifest["metadata"] != metadata or manifest["sha256"] != digest
                or manifest["first"] != i * CHUNK or manifest["last"] != min(len(all_sections),(i+1)*CHUNK)):
            raise ValueError(f"Stale, incomplete or corrupt index shard at {path}")
        shards.append(manifest)
    dataset, docs = data_sources()
    cases = [(group, row) for group, rows in dataset["evaluation"].items() for row in rows]
    universe, aliases = set(urls), {version_alias(url) for url in urls}
    lexical = {r["scenario"]: r["urls"] for r in load("experiments/optimization/lexical.json")["predictions"]}
    model, tok = load_encoder(args.model)
    query = encode(model, tok, args.model, [representation(c["queries"][0], "consolidated")[0] for _,c in cases],
                   query=True, limit=192).numpy()
    predict = np.concatenate([query @ np.load(index / f"{i:02}.npy", allow_pickle=False).astype("float32").T
                              for i in range(shard_count)], axis=1)
    if predict.shape[1] != len(owners):
        raise ValueError("Dense corpus coverage is incomplete")
    rows = defaultdict(list)
    for (group, case), values in zip(cases,predict,strict=True):
        for method in ("max", "top-two"):
            scores = dict(zip(urls, aggregate(values,owners,len(urls),method).tolist(), strict=True))
            dense = {url:scores[url] for url in order(scores)[:300]}
            hybrid = rrf([dense, {u:-j for j,u in enumerate(lexical[case["id"]])}])
            for label, rank in ((method, order(dense)), (method+"-hybrid",order(hybrid))):
                rows[label].append(make_result(case, docs, rank[:100], universe, group, aliases))
    for label, records in rows.items():
        write(OUT/f"sections-{args.model}-{label}.json", {"summary": metrics(records), "predictions": records,
              "metadata": metadata, "shards": shards, "search_seconds": time.perf_counter()-start})


if __name__ == "__main__":
    main()
