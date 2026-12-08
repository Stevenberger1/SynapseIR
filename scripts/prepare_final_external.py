"""Reserve external technical examples and build a natural ProCIS comparison."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
from urllib.request import urlopen

from scripts.audit import CONFIG, FRESHSTACK, RangeArchive, fetch
from scripts.procis_milestone import ARCHIVE_URL, normalized_title
from src.learning_evaluation import evaluate_ranking, summary
from src.pilot import BM25, ROOT, load, order, write
from src.procis import prefix_before_turn

RAW = Path("data/raw")
OUT = Path("experiments/final_checks")
TOPICS = ("godot", "laravel", "yolo")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def score_baseline(rows):
    return summary([evaluate_ranking(row, row["ids"], BM25(dict(zip(row["ids"], row["texts"], strict=True))).score(row["query"]))
                    for row in rows])


def wikipedia(titles):
    import requests

    documents = {}
    names = sorted(titles)
    with requests.Session() as session:
        session.headers["User-Agent"] = "SynapseIR research evaluation/1.0"
        for start in range(0, len(names), 20):
            response = session.get("https://en.wikipedia.org/w/api.php", params={
                "action": "query", "format": "json", "formatversion": 2, "redirects": 1,
                "titles": "|".join(names[start:start + 20]), "prop": "extracts|revisions",
                "exintro": 1, "explaintext": 1, "exlimit": "max", "rvprop": "ids",
            }, timeout=20)
            response.raise_for_status()
            result = response.json()["query"]
            aliases = {normalized_title(row["from"]): normalized_title(row["to"])
                       for key in ("normalized", "redirects") for row in result.get(key, [])}
            actual = {normalized_title(row["title"]): row for row in result["pages"]
                      if row.get("extract") and row.get("revisions")}
            for title in names[start:start + 20]:
                key = title
                while key in aliases and aliases[key] != key:
                    key = aliases[key]
                if key in actual:
                    row = actual[key]
                    documents[title] = {"title": row["title"], "text": row["extract"],
                                        "revision": row["revisions"][0]["revid"]}
    return documents


def natural():
    archive = RangeArchive(ARCHIVE_URL, 5374422886, budget=6 * 1024**2, block_size=1024**2)
    with zipfile.ZipFile(archive) as zipped, zipped.open("test.jsonl") as stream:
        records = [json.loads(line) for line in stream]
    earlier = {r["id"] for r in load(RAW / "procis_expanded_evaluation.json")["ordinary_prefixes"]}
    earlier.update(r["id"] for r in load(RAW / "procis_qwen_evaluation.json")["ordinary_prefixes"])
    training = {doc for arm in load(RAW / "completion_procis_arms.json").values() for row in arm for doc in row["ids"]}
    lexical = BM25({doc: text[:2200] for doc, text in load(RAW / "procis_milestone.json")["wikipedia"].items()
                    if doc not in training})
    offers = []
    for rec in sorted(records, key=lambda r: digest(r["post"]["id"])):
        ident = rec["post"]["id"]
        if ident in earlier:
            continue
        for index, turn in enumerate(rec["thread"], 1):
            prefix = prefix_before_turn(rec, index)
            speakers = {turn["speaker"] for turn in prefix} - {"[deleted]", "[removed]", None}
            grades = {normalized_title(x["wiki"]): x["score"] for x in turn.get("annotations", [])}
            grades = {doc: grade for doc, grade in grades.items() if doc not in training}
            pool = ({normalized_title(x["wiki"]) for x in rec["annotations"]} - training) | grades.keys()
            if len(speakers) < 2 or 2 not in grades.values():
                continue
            names = {}
            queries = []
            for item in prefix:
                who = names.setdefault(item["speaker"], len(names) + 1)
                queries.append(f"Speaker {who}: {item['text']}")
            official = set(grades) | set(sorted(pool - grades.keys(), key=digest)[:max(0, 6 - len(grades))])
            hard = [doc for doc in order(lexical.score("\n".join(queries))) if doc not in pool][:3]
            ids = sorted(official.union(hard))
            offers.append((ident, index, ids, grades, queries, len(speakers)))
            break
        if len(offers) == 20:
            break
    if not offers:
        raise ValueError("No qualifying untouched model-evaluation prefixes")
    articles = wikipedia({doc for _, _, ids, *_ in offers for doc in ids})
    full, opener, ids_manifest = [], [], []
    for ident, index, ids, grades, queries, speakers in offers:
        ids = [doc for doc in ids if doc in articles]
        positives = [doc for doc in ids if grades.get(doc) == 2]
        if len(ids) < 4 or not positives:
            continue
        revisions = {doc: articles[doc]["revision"] for doc in ids}
        row = {"id": f"{ident}-{index}", "family": ident, "split": "procis_natural", "ids": ids,
               "query": "\n".join(queries), "positives": positives, "answerable": True,
               "published_qrels": {doc: grades[doc] for doc in ids if doc in grades},
               "texts": [f"{articles[d]['title']}\n\n{articles[d]['text'][:2200]}" for d in ids],
               "states": {doc: {"state": "positive" if doc in positives else "unjudged", "coverage": None} for doc in ids}}
        full.append(row)
        opener.append({**row, "query": queries[0]})
        ids_manifest.append({"id": row["id"], "turns": len(queries), "speakers": speakers, "article_revisions": revisions})
        if len(full) == 16:
            break
    if not full:
        raise ValueError("No qualified prefix retained all required article evidence")
    for mode, rows in (("natural", full), ("opener", opener)):
        write(RAW / f"final_procis_{mode}.json", {"procis": rows})
    write(RAW / "final_procis_blind_review.json", {"cases": [
        {"id": row["id"], "conversation": row["query"],
         "sources": [f"https://en.wikipedia.org/w/index.php?oldid={revision}" for _, revision in
                     sorted(item["article_revisions"].items())]}
        for row, item in zip(full, ids_manifest, strict=True)]})
    write(OUT / "procis_natural.json", {"source": ARCHIVE_URL, "split": "test", "cases": ids_manifest,
            "protocol": "Known target-turn grade 2, conversation-annotated documents and up to three lexical hard distractors, live Wikipedia leads with revision IDs. Other documents can be relevant. Whole-conversation joint satisfaction is unmeasured.",
            "input_sha256": {mode: hashlib.sha256((ROOT / RAW / f"final_procis_{mode}.json").read_bytes()).hexdigest()
                             for mode in ("natural", "opener")},
            "bm25_full": score_baseline(full), "bm25_opener": score_baseline(opener)})


def fresh(materialize):
    import pyarrow.parquet as pq

    selected = []
    for topic in TOPICS:
        base = f"https://huggingface.co/datasets/{FRESHSTACK}/resolve/{CONFIG['freshstack_queries']}"
        rows = pq.read_table(io.BytesIO(fetch(f"{base}/{topic}/test-00000-of-00001.parquet"))).to_pylist()
        eligible = []
        for row in rows:
            nuggets = row["nuggets"]
            if len(nuggets) < 2:
                continue
            supporting = [set(n["relevant_corpus_ids"]) for n in nuggets]
            disproving = [set(n["non_relevant_corpus_ids"]) for n in nuggets]
            conflicts = set.union(*(yes & no for yes, no in zip(supporting, disproving, strict=True)))
            positives = set.intersection(*supporting) - set.union(*disproving)
            partials = (set.union(*supporting) & set.union(*disproving)) - positives - conflicts
            negatives = set.intersection(*disproving) - set.union(*supporting)
            if positives and partials:
                ident = f"{topic}:{row['query_id']}"
                ids = sorted(doc for group, count in ((positives, 2), (partials, 3), (negatives, 2))
                             for doc in sorted(group, key=lambda key: digest(ident + key))[:count])
                eligible.append({"id": ident, "family": topic, "split": topic, "query": row["query_title"] + "\n" + row["query_text"],
                                 "answerable": True, "ids": ids, "positives": sorted(positives.intersection(ids)),
                                 "states": {d: {"state": "positive" if d in positives else "verified_partial" if d in partials else "judged_nonrelevant",
                                                "coverage": sum(d in group for group in supporting) / len(nuggets)} for d in ids}})
        selected.extend(sorted(eligible, key=lambda row: digest(row["id"]))[:12])
    if {row["family"] for row in selected} != set(TOPICS):
        raise ValueError("FreshStack reservation lost a topic")
    public = [{k: row[k] for k in ("id", "family", "ids", "positives")} for row in selected]
    manifest = {"source": f"https://huggingface.co/datasets/{FRESHSTACK}", "query_revision": CONFIG["freshstack_queries"],
                "corpus_revision": CONFIG["freshstack_corpus"], "cases": public,
                "protocol": "Deterministic fixed-pool diagnostic. Each selected query has a full nugget match and a partially supporting document explicitly judged nonrelevant to another nugget. Nugget assessments are publisher-provided model labels."}
    if materialize:
        if not (ROOT / OUT / "freshstack_reservation.json").is_file() or load(OUT / "freshstack_reservation.json") != manifest:
            raise ValueError("FreshStack materialization must match the reserved manifest")
        for topic in TOPICS:
            url = f"https://huggingface.co/datasets/freshstack/corpus-oct-2024/resolve/{CONFIG['freshstack_corpus']}/{topic}/train-00000-of-00001.parquet"
            rows = [row for row in selected if row["family"] == topic]
            wanted = {doc for row in rows for doc in row["ids"]}
            max_bytes = 48 * 1024**2
            with urlopen(url, timeout=40) as response:
                payload = response.read(max_bytes + 1)
            if len(payload) > max_bytes:
                raise ValueError(f"Pinned {topic} parquet exceeded the download budget")
            chunks = pq.read_table(io.BytesIO(payload), columns=["_id", "text"], filters=[("_id", "in", sorted(wanted))])
            corpus = {row["_id"]: row["text"] for row in chunks.to_pylist()}
            if corpus.keys() != wanted:
                raise ValueError(f"Missing pinned chunks in {topic}")
            for row in rows:
                row["texts"] = [corpus[key][:6000] for key in row["ids"]]
        output = RAW / "final_freshstack.json"
        write(output, {"fixed": selected})
        write(OUT / "freshstack_bm25.json", {"metrics": score_baseline(selected),
                                             "input_sha256": hashlib.sha256((ROOT / output).read_bytes()).hexdigest()})
    else:
        write(OUT / "freshstack_reservation.json", manifest)
    print(f"FreshStack reserved {len(selected)} queries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=("natural", "reserve-fresh", "materialize-fresh"))
    args = parser.parse_args()
    natural() if args.study == "natural" else fresh(args.study == "materialize-fresh")
