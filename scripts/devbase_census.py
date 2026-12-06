"""Index a pinned local Dev Knowledge Base snapshot without uploading source text."""

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from .audit import CONFIG, TECH, write


def main():
    import pyarrow.parquet as pq

    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=Path, help="Directory containing train.parquet and test.parquet")
    args = cli.parse_args()
    hashes, urls, sources, technology = Counter(), defaultdict(lambda: defaultdict(set)), Counter(), {}
    lengths = Counter()
    patterns = {**TECH, "random forest": r"random[_ -]?forest(?:classifier|regressor)?"}
    names = {f"t{i}": name for i, name in enumerate(patterns)}
    probes = re.compile(
        "|".join(rf"\b(?P<{group}>{patterns[name]})\b" for group, name in names.items()), re.I,
    )
    hints = {name: (name,) for name in patterns}
    hints.update({"random forest": ("random",), "scikit-learn": ("scikit", "sklearn"),
                  "postgresql": ("postgres",)})
    checks = [(name, re.compile(rf"\b(?:{pattern})\b", re.I), hints[name]) for name, pattern in patterns.items()]
    technology = {name: {"content_rows": 0, "attributed_rows": 0, "attributed_urls": set()} for name in patterns}
    fields = ["source", "url", "content", "chunk_id"]
    records = Counter()
    fragments = defaultdict(dict)
    invalid_text = 0
    for split in ("train", "test"):
        source_file = args.directory / f"{split}.parquet"
        for batch in pq.ParquetFile(source_file).iter_batches(columns=fields):
            for row in batch.to_pylist():
                source, url, raw, chunk = (row[k] for k in fields)
                content = raw or ""
                records[split] += 1
                if raw is None:
                    invalid_text += 1
                lengths[len(content)] += 1
                normalized = " ".join(content.casefold().split())
                hashes[hashlib.blake2b(normalized.encode(), digest_size=16).digest()] += 1
                urls[url][split].add(chunk)
                sources[source] += 1
                for name, probe, prefixes in checks:
                    if any(prefix in normalized for prefix in prefixes) and probe.search(content):
                        technology[name]["content_rows"] += 1
                location = urlsplit(url)
                attribution = {names[match.lastgroup] for match in probes.finditer(f"{source} {location.netloc}")}
                if re.search(patterns["random forest"], location.path, re.I):
                    attribution.add("random forest")
                for name in attribution:
                    technology[name]["attributed_rows"] += 1
                    technology[name]["attributed_urls"].add(url)
                if "randomforestclassifier" in url.casefold() or source in {"lightgbm", "xgboost", "ollama", "vllm"}:
                    if len(fragments[source]) < 12 or url in fragments[source]:
                        snippets = fragments[source].setdefault(url, {})
                        snippets.setdefault(chunk, content)
    for value in technology.values():
        sample = sorted(value["attributed_urls"])
        value["attributed_urls"] = len(sample)
        value["example_urls"] = sample[:3]
    repeated = gaps = 0
    for splits in urls.values():
        ids = set().union(*splits.values())
        if len(ids) > 1:
            repeated += 1
            gaps += max(ids) - min(ids) + 1 > len(ids)

    examples = []
    for source, pages in sorted(fragments.items()):
        url, snippets = max(pages.items(), key=lambda pair: (len(pair[1]), pair[0]))
        ids = sorted(snippets)
        tokens = []
        overlaps = []
        raw_stitch = ""
        internal_word_joins = 0
        for idx in ids:
            piece = snippets[idx]
            text = piece.split()
            prefix = tokens[-100:]
            overlap = max((n for n in range(1, min(len(text), len(prefix)) + 1)
                           if prefix[-n:] == text[:n]), default=0)
            if tokens:
                overlaps.append(overlap)
            tokens.extend(text[overlap:])
            if raw_stitch and piece:
                internal_word_joins += raw_stitch[-1].isalnum() and piece[0].isalnum()
            raw_stitch += piece
        examples.append({"source": source, "url": url, "unique_chunks": len(ids),
                         "index_range": [ids[0], ids[-1]], "adjacent_word_overlaps": overlaps,
                         "word_stitch_length": len(" ".join(tokens)), "raw_stitch_length": len(raw_stitch),
                         "alphanumeric_boundary_joins": internal_word_joins,
                         "first_raw_join_excerpt":
                         (snippets[ids[0]][-70:] + snippets[ids[1]][:70]) if len(ids) > 1 else None})
    write("devbase_census.json", {
        "revision": CONFIG["devbase"], "counts": records, "invalid_text": invalid_text,
        "unique_urls": len(urls), "cross_split_urls": sum(len(by_split) > 1 for by_split in urls.values()),
        "urls_with_multiple_chunk_ids": repeated, "multi_chunk_urls_with_gaps": gaps,
        "duplicate_excess_rows": sum(count - 1 for count in hashes.values()),
        "sources": sources, "length_histogram": lengths, "technology": technology,
        "reconstruction_probes": examples,
    })


if __name__ == "__main__":
    main()
