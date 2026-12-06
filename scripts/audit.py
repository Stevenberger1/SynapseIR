"""Run bounded, reproducible upstream dataset inspections."""

import hashlib
import io
from itertools import islice
import json
import random
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/sources.json").read_text())
SERVER = "https://datasets-server.huggingface.co/"
DEVBASE = "nuhmanpk/dev-knowledge-base"
FRESHSTACK = "freshstack/queries-oct-2024"
TOPICS = ("angular", "godot", "langchain", "laravel", "yolo")
TECH = {
    "random forest": r"random[_ -]?forest", "scikit-learn": r"scikit[_ -]?learn|sklearn",
    "xgboost": r"xgboost", "lightgbm": r"lightgbm", "postgresql": r"postgres(?:ql)?",
    "pgvector": r"pgvector", "redis": r"redis", "qdrant": r"qdrant",
    "transformers": r"transformers", "ollama": r"ollama", "vllm": r"vllm",
}


def fetch(url):
    with urlopen(url, timeout=30) as response:
        return response.read()


def viewer(endpoint, **params):
    return json.loads(fetch(SERVER + endpoint + "?" + urlencode(params)))


def write(name, data):
    output = ROOT / "experiments/audit" / name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def fingerprints(text):
    tokens = re.findall(r"\w+", text.casefold())
    return set(zip(tokens, tokens[1:], tokens[2:]))


def devbase():
    size = viewer("size", dataset=DEVBASE)["size"]
    rng = random.Random(20261206)
    windows = [
        (row["split"], offset)
        for row in size["splits"]
        for offset in rng.sample(range(0, row["num_rows"] - 29, 30), 10)
    ]

    def window(job):
        split, offset = job
        result = viewer("rows", dataset=DEVBASE, config="default", split=split, offset=offset, length=30)
        return [{"split": split, "row": row["row_idx"], **row["row"]} for row in result["rows"]]

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [row for result in pool.map(window, windows) for row in result]
    assert len(rows) == 30 * len(windows)
    by_url = defaultdict(list)
    hashes = Counter()
    for row in rows:
        by_url[row["url"]].append(row)
        hashes[hashlib.sha256(" ".join(row["content"].casefold().split()).encode()).hexdigest()] += 1
    near_pairs = 0
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["source"]].append(fingerprints(row["content"]))
    for source in grouped.values():
        for i, first in enumerate(source):
            if len(first) < 10:
                continue
            near_pairs += sum(
                bool(first != second and len(second) >= 10 and len(first & second) / len(first | second) >= .85)
                for second in source[i + 1:]
            )
    tech = {}
    examples = []
    for name, pattern in TECH.items():
        rx = re.compile(r"\b(?:" + pattern + r")\b", re.I)
        matches = [row for row in rows if rx.search(row["content"])]
        source_rows = [
            row for row in rows
            if rx.search(row["source"]) or rx.search(urlsplit(row["url"]).netloc)
        ]
        tech[name] = {"content_matches": len(matches), "source_or_host_matches": len(source_rows)}
        options = source_rows or matches
        if options:
            row = options[0]
            examples.append({"technology": name, "attributed": bool(source_rows), **row})
    lengths = sorted(len(row["content"]) for row in rows)
    repeat_urls = [group for group in by_url.values() if len(group) > 1]
    gap_urls = sum(
        max(ids) - min(ids) + 1 > len(ids)
        for group in repeat_urls
        if (ids := {row["chunk_id"] for row in group})
    )
    write("devbase.json", {
        "revision": CONFIG["devbase"], "viewer_config": "default", "dataset_size": size["splits"],
        "sample_windows": windows, "sample_rows": len(rows), "unique_urls": len(by_url),
        "columns": list(rows[0]), "same_url_groups": len(repeat_urls), "same_url_groups_with_index_gaps": gap_urls,
        "urls_in_both_sampled_splits": sum(len({r["split"] for r in group}) > 1 for group in repeat_urls),
        "exact_duplicate_excess_rows": sum(n - 1 for n in hashes.values()),
        "near_duplicate_pairs_same_source": near_pairs,
        "chars_min_median_p95_max": [lengths[0], statistics.median(lengths), lengths[int(.95 * len(lengths)) - 1], lengths[-1]],
        "under_100_chars": sum(n < 100 for n in lengths),
        "code_like_proxy_rows": sum(bool(re.search(r"\b(?:const|SELECT|import|function|public|def)\b|[{};]{2,}", r["content"])) for r in rows),
        "timestamps_min_max": [min(r["last_updated"] for r in rows), max(r["last_updated"] for r in rows)],
        "sources": Counter(r["source"] for r in rows), "categories": Counter(r["category"] for r in rows),
        "technology": tech,
        "examples": [{**r, "content": r["content"][:160]} for r in examples],
    })


def freshstack():
    import pyarrow.parquet as pq

    def topic_stats(topic):
        url = f"https://huggingface.co/datasets/{FRESHSTACK}/resolve/{CONFIG['freshstack_queries']}/{topic}/test-00000-of-00001.parquet"
        rows = pq.read_table(io.BytesIO(fetch(url))).to_pylist()
        intervals = Counter()
        single_document_complete = one_missing = explicit_nonrelevant = 0
        for row in rows:
            qrels = [set(n["relevant_corpus_ids"]) for n in row["nuggets"]]
            if not qrels:
                continue
            support = Counter(doc for docs in qrels for doc in docs)
            best = max(support.values(), default=0)
            intervals[f"{best}/{len(qrels)}"] += 1
            single_document_complete += best == len(qrels)
            one_missing += len(qrels) > 1 and (len(qrels) - 1) in support.values()
            explicit_nonrelevant += any(
                doc in nugget["non_relevant_corpus_ids"]
                for doc in support for nugget in row["nuggets"]
            )
        first = rows[0]
        return topic, {
            "queries": len(rows), "nuggets": sum(len(r["nuggets"]) for r in rows),
            "queries_with_single_complete_document": single_document_complete,
            "queries_with_one_missing_candidate": one_missing,
            "queries_with_supported_doc_also_judged_nonrelevant_for_some_nugget": explicit_nonrelevant,
            "best_document_coverage": intervals, "query_fields": list(first),
            "example": {"query_id": first["query_id"], "title": first["query_title"],
                        "labels": [{k: v[:2] for k, v in n.items() if k.endswith("_ids")}
                                   for n in first["nuggets"]]},
        }

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = dict(pool.map(topic_stats, TOPICS))
    corpus = viewer("first-rows", dataset="freshstack/corpus-oct-2024", config="godot", split="train")
    first = corpus["rows"][0]["row"]
    write("freshstack.json", {
        "query_revision": CONFIG["freshstack_queries"], "corpus_revision": CONFIG["freshstack_corpus"],
        "topics": results, "corpus_fields": list(first),
        "corpus_example": {k: (v[:160] if isinstance(v, str) else v) for k, v in first.items()},
    })


class RangeArchive(io.RawIOBase):
    """Seekable read-only range interface that refuses full archive downloads."""

    def __init__(self, url, size, budget=24 * 1024**2, block_size=128 * 1024):
        self.url, self.size, self.budget = url, size, budget
        self.block_size = block_size
        self.position = self.transferred = 0
        self.blocks = {}

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        if self.position < 0:
            raise ValueError("negative position")
        return self.position

    def read(self, length=-1):
        block_size = self.block_size
        end = self.size if length < 0 else min(self.position + length, self.size)
        output = bytearray()
        while self.position < end:
            start = self.position // block_size * block_size
            stop = min(start + block_size, self.size)
            if start not in self.blocks:
                if self.transferred + stop - start > self.budget:
                    raise ValueError("archive request exceeds byte budget")
                request = Request(self.url + f"?block={start}", headers={"Range": f"bytes={start}-{stop - 1}"})
                with urlopen(request, timeout=20) as response:
                    expected = f"bytes {start}-{stop - 1}/{self.size}"
                    if response.status != 206 or response.headers["Content-Range"] != expected:
                        raise ValueError("archive server ignored the requested byte range")
                    self.blocks[start] = response.read(stop - start)
                self.transferred += stop - start
            count = min(end, stop) - self.position
            offset = self.position - start
            block = self.blocks[start]
            if len(block) != stop - start:
                raise ValueError("short archive block")
            output.extend(block[offset:offset + count])
            self.position += count
        return bytes(output)


def procis():
    archive = RangeArchive("https://archive.org/download/procis/procis.zip", 5374422886)
    with zipfile.ZipFile(archive) as zipped:
        files = {entry.filename: entry.file_size for entry in zipped.infolist()}
        examples = {}
        for name in files:
            if not name.endswith(".jsonl") or "__MACOSX/" in name:
                continue
            with zipped.open(name) as stream:
                limit = 20 if Path(name).stem == "test" else 3
                rows = [json.loads(line) for line in islice((line for line in stream if line.strip()), limit)]
            if not rows:
                continue
            examples[name] = {
                "fields": list(rows[0]),
                "row": {k: str(v)[:150] for k, v in rows[0].items()},
                "rows_sampled": len(rows),
            }
            if Path(name).stem == "test" and isinstance(rows[0].get("turns"), list):
                examples[name]["turn_counts"] = [len(row["turns"]) for row in rows]
    write("procis.json", {"archive_bytes_transferred": archive.transferred, "files": files, "examples": examples})


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["devbase", "freshstack", "procis"])
    args = parser.parse_args()
    {"devbase": devbase, "freshstack": freshstack, "procis": procis}[args.dataset]()
