"""Reconstruct and sample a deduplicated multi-technology section index."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from src.context_experiment import NEXT
from src.evidence_context import coherent_passages, normalized
from src.pilot import ROOT, load, write

FILTERS = {
    "scikit_learn": ("scikit-learn.org", ("/stable/", "/1.")),
    "postgresql": ("postgresql.org", ("/docs/",)),
    "redis": ("redis.io", ("/docs/",)),
    "qdrant": ("qdrant.tech", ("/documentation/", "/docs/")),
    "kubernetes": ("kubernetes.io", ("/docs/",)),
    "transformers": ("huggingface.co", ("/docs/transformers/",)),
}


def digest(text):
    return hashlib.sha256(normalized(text).casefold().encode()).hexdigest()


def eligible(source, url):
    if source not in FILTERS or not url:
        return False
    domain, prefixes = FILTERS[source]
    parts = urlsplit(url)
    host = parts.hostname or ""
    return (host == domain or host.endswith("." + domain)) and not parts.query and parts.path.startswith(prefixes)


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--max-sections", type=int, default=12000)
    args = parser.parse_args()
    if args.max_sections < 1:
        parser.error("Use a positive index limit")
    revision = load("configs/sources.json")["devbase"]
    files, pages, sources = {}, defaultdict(dict), {}
    conflicts = set()
    for split in ("train", "test"):
        path = args.directory / f"{split}.parquet"
        parquet = pq.ParquetFile(path)
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        files[split] = {"rows": parquet.metadata.num_rows, "bytes": path.stat().st_size, "sha256": checksum}
        for batch in parquet.iter_batches(columns=["source", "url", "chunk_id", "content", "last_updated"]):
            for row in batch.to_pylist():
                source, url = row["source"], row["url"]
                if not eligible(source, url) or not row["content"]:
                    continue
                slot = pages[url].setdefault(row["chunk_id"], row["content"])
                if slot != row["content"]:
                    conflicts.add(url)
                sources.setdefault(url, (source, row["last_updated"]))
    counts, sections_by_source = defaultdict(Counter), defaultdict(list)
    visited_pages, visited_sections = set(), set()
    for url in sorted(pages, key=digest):
        source, timestamp = sources[url]
        stat = counts[source]
        stat["eligible_urls"] += 1
        numbers = sorted(pages[url])
        if url in conflicts or numbers != list(range(len(numbers))):
            stat["skipped_conflicting_or_gapped"] += 1
            continue
        text = "".join(pages[url][i] for i in numbers).strip()
        if len(text.split()) < 70:
            stat["skipped_short_pages"] += 1
            continue
        key = digest(text)
        if key in visited_pages:
            stat["duplicate_pages"] += 1
            continue
        visited_pages.add(key)
        stat["unique_pages"] += 1
        title = urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1].removesuffix(".html").replace("-", " ")
        for n, section in enumerate(coherent_passages(text, limit=1100)):
            if len(section.split()) < 45:
                continue
            fingerprint = digest(section)
            if fingerprint in visited_sections:
                stat["duplicate_sections"] += 1
                continue
            visited_sections.add(fingerprint)
            sections_by_source[source].append({"id": f"{key[:16]}:{n}", "source": source, "url": url,
                "title": title or source, "crawl_timestamp": timestamp, "source_revision": revision,
                "parent_sha256": key, "normalized_section_sha256": fingerprint, "text": section})
            stat["available_sections"] += 1
    selected = []
    groups = list(sections_by_source.values())
    for i in range(max(map(len, groups), default=0)):
        for group in groups:
            if i < len(group):
                selected.append(group[i])
                if len(selected) == args.max_sections:
                    break
        if len(selected) == args.max_sections:
            break
    output = ROOT / "data/raw/next_devbase_sections.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write(NEXT / "devbase_expansion.json", {"dataset_revision": revision, "parquet": files, "by_source": counts,
          "indexed_sections": len(selected), "indexed_by_source": Counter(r["source"] for r in selected),
          "indexed_parents": len({r["url"] for r in selected}), "sections_file_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
          "method": "Reopened the complete Parquet files, reunited contiguous chunk IDs, removed exact duplicates and selected bounded sections round-robin.",
          "license": "Upstream terms apply to document text; raw reconstructed text remains outside Git."})
    print(f"Indexed {len(selected)} sections from {len(groups)} source collections.")


if __name__ == "__main__":
    main()
