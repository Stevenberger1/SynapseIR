"""Build a bounded, versioned three-domain index sample from local pinned Parquet."""

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from src.pilot import load, write

DOMAINS = {"scikit_learn": "ml", "postgresql": "vector", "kubernetes": "kubernetes"}


def main():
    import pyarrow.parquet as pq

    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=Path)
    cli.add_argument("--per-domain", type=int, default=180)
    args = cli.parse_args()
    revision = load("configs/sources.json")["devbase"]
    pages = defaultdict(dict)
    sources = {}
    seen_splits = defaultdict(set)
    for split in ("train", "test"):
        batches = pq.ParquetFile(args.directory / f"{split}.parquet").iter_batches(
            columns=["url", "source", "content", "chunk_id", "last_updated"],
        )
        for batch in batches:
            for row in batch.to_pylist():
                if row["source"] not in DOMAINS or not row["url"] or not row["content"]:
                    continue
                url = row["url"]
                path = urlsplit(url).path
                if not path.startswith(("/stable/", "/1.", "/docs/")):
                    continue
                pages[url].setdefault(row["chunk_id"], row["content"])
                sources[url] = row
                seen_splits[url].add(split)
    counts, docs, hashes = Counter(), [], set()
    for url in sorted(pages, key=lambda key: hashlib.sha256(f"36:{key}".encode()).digest()):
        row = sources[url]
        domain = DOMAINS[row["source"]]
        if counts[domain] >= args.per_domain:
            continue
        chunks = pages[url]
        ids = sorted(chunks)
        if ids[0] != 0 or ids[-1] + 1 != len(ids):
            continue
        text = "".join(chunks[i] for i in ids).strip()
        normalized = " ".join(text.casefold().split())
        digest = hashlib.sha256(normalized.encode()).hexdigest()
        if len(normalized.split()) < 70 or digest in hashes:
            continue
        hashes.add(digest)
        path = urlsplit(url).path.rstrip("/")
        version = re.search(r"/(?:docs/)?(\d+(?:\.\d+)*)(?:/|$)", path)
        docs.append({"id": f"devbase-{hashlib.sha256(url.encode()).hexdigest()[:20]}", "domain": domain,
                     "title": path.rsplit("/", 1)[-1].removesuffix(".html").replace("-", " "),
                     "url": url, "source": row["source"], "revision": revision,
                     "version": version[1] if version else None, "crawl_timestamp": row["last_updated"],
                     "chunk_ids": ids, "upstream_splits": sorted(seen_splits[url]),
                     "normalized_sha256": digest, "text": text})
        counts[domain] += 1
    write("data/raw/devbase_milestone.json", docs)
    manifest = [{k: v for k, v in doc.items() if k != "text"} for doc in docs]
    write("data/milestone/devbase_manifest.json", {"documents": manifest, "counts": counts,
          "revision": revision, "upstream_terms_review_required_before_redistribution": True})
    print(f"Built {len(docs)} URL-grouped, deduplicated Dev Knowledge Base records.")


if __name__ == "__main__":
    main()
