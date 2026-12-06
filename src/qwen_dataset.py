"""Create an auditable technical dataset for the first Qwen adapter comparison."""

import hashlib
import html
import itertools
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.build_corpus import fetch
from .milestone import DATA, template
from .pilot import BM25, annotation, load, order, write
from .within_domain import CASES_PATH, DOC_PATH

PHASE = Path("experiments/qwen_milestone")
DATASET = Path("data/qwen_milestone")
PG_REV = "d7ec59a63d745ba74fba0e280bbf85dc6d1caa3e"
REDIS_REV = "1044224477fceacc5af56a636b0a7495d19e533c"
REDIS_COMMANDS = ("xread", "xreadgroup", "xrange", "xpending", "xautoclaim", "xack", "xadd", "xrevrange")


def postgres():
    path = "doc/src/sgml/indices.sgml"
    raw = fetch(f"https://raw.githubusercontent.com/postgres/postgres/{PG_REV}/{path}")
    for match in re.finditer(r'<sect2\s+id="(indexes-types?-[^"]+)"[^>]*>(.*?)</sect2>', raw, re.S):
        anchor, body = match.groups()
        title = re.search(r"<title>(.+?)</title>", body, re.S)[1]
        body = re.sub(r"<!--.*?-->|<indexterm.*?</indexterm>", "", body, flags=re.S)
        paragraphs = re.findall(r"<(?:para|programlisting)>(.*?)</(?:para|programlisting)>", body, flags=re.S)
        text = "\n\n".join(" ".join(html.unescape(re.sub("<[^>]+>", "", p)).split()) for p in paragraphs)
        yield {"id": f"pg17-{anchor.rsplit('-', 1)[-1]}", "title": title, "domain": "postgresql",
               "family": "postgresql-17-index-types", "revision": PG_REV, "version": "17.0",
               "url": f"https://www.postgresql.org/docs/17/indexes-types.html#{anchor.upper()}",
               "source_url": f"https://github.com/postgres/postgres/blob/{PG_REV}/{path}", "text": text}


def redis(command):
    path = f"commands/{command}.md"
    base = "https://raw.githubusercontent.com/redis/redis-doc"
    text = fetch(f"{base}/{REDIS_REV}/{path}").strip()
    return {"id": f"redis-{command}", "title": command.upper(), "domain": "redis", "family": "redis-streams",
            "revision": REDIS_REV, "version": "pinned redis-doc snapshot",
            "url": f"https://redis.io/docs/latest/commands/{command}/",
            "source_url": f"https://github.com/redis/redis-doc/blob/{REDIS_REV}/{path}", "text": text}


def acquire():
    with ThreadPoolExecutor(max_workers=6) as pool:
        documents = [*postgres(), *pool.map(redis, REDIS_COMMANDS)]
    for doc in documents:
        doc["sha256"] = hashlib.sha256(doc["text"].encode()).hexdigest()
    write(DATASET / "source_documents.json", documents)


def strengths(judgments):
    full = [d for d, j in judgments.items() if j["joint"]]
    masks = Counter(tuple(r for r, cell in j["cells"].items() if cell["label"] != "supported")
                    for j in judgments.values() if not j["joint"] and j["supported"])
    return full, masks


def build():
    original = load(DATA / "scenarios.json")
    new_docs = load(DATASET / "source_documents.json")
    prof = load("configs/qwen_profiles.json")
    descriptions = {**load(CASES_PATH)["requirements"], **original["requirements"], **prof["requirements"]}
    train = [dict(row, generation="positive_document_first") for row in original["train"]]
    evaluations = {"unseen_kubernetes": original["development"], "within_scikit_learn": load(CASES_PATH)["cases"]}
    docs_list = [*load("data/processed/documents.json"), *load(DATA / "source_documents.json"), *load(DOC_PATH), *new_docs]
    docs = {d["id"]: d for d in docs_list}
    by_domain = {domain: [d for d in new_docs if d["domain"] == domain] for domain in prof["topics"]}
    indexes = {domain: BM25({d["id"]: d["title"] + "\n" + d["text"] for d in candidates})
               for domain, candidates in by_domain.items()}
    for req, claims in prof["coverage"].items():
        for doc in claims:
            annotation([req], docs[doc], prof["coverage"])
    examined, rejected = Counter(), Counter()
    used = set()

    def admit(domain, keys, method, topic):
        keys = tuple(sorted(keys))
        if (domain, keys) in used:
            return
        examined[method] += 1
        judgments = {d["id"]: {**annotation(keys, d, prof["coverage"]), "same_domain": True}
                     for d in by_domain[domain]}
        positive, masks = strengths(judgments)
        if not positive or sum(masks.values()) < 2:
            rejected[method] += 1
            return
        if method == "candidate_set_first" and len(masks) < 2:
            rejected[method] += 1
            return
        used.add((domain, keys))
        sid = f"{domain}-" + hashlib.sha256("|".join(keys).encode()).hexdigest()[:10]
        queries = [template(topic, keys, descriptions, f"{sid}:{i}", bool(i)) for i in range(2)]
        scores = indexes[domain].score(queries[0])
        train.append({"id": sid, "domain": domain, "topic": topic, "requirements": list(keys),
                      "generation": method, "positive_ids": sorted(positive), "candidate_ids": list(judgments),
                      "judgments": judgments, "queries": queries, "baseline_scores": scores})

    for task in prof["task_first"]:
        admit(task["domain"], task["requirements"], "task_first", task["topic"])
    for domain, topic in prof["topics"].items():
        vocabulary = sorted(k for k, labels in prof["coverage"].items() if any(d["id"] in labels for d in by_domain[domain]))
        for size in (2, 3):
            for keys in itertools.combinations(vocabulary, size):
                admit(domain, keys, "candidate_set_first", topic)

    train_ids = {d for case in train for d in case["candidate_ids"]}
    eval_ids = {d for cases in evaluations.values() for case in cases for d in case["candidate_ids"]}
    if train_ids & eval_ids or {docs[d]["sha256"] for d in train_ids} & {docs[d]["sha256"] for d in eval_ids}:
        raise ValueError("Training and evaluation documents overlap")
    proposal_data = load("data/next_milestone/scenario_proposals.json")
    proposals = proposal_data["cases"]
    review = []
    capabilities = {}
    for s in train:
        for d, j in s["judgments"].items():
            for req, cell in j["cells"].items():
                capabilities.setdefault((d, req), cell)
        review.append({"id": s["id"], "dialogue": s["queries"][0], "requirements": s["requirements"],
                       "candidate_ids": sorted(s["candidate_ids"])})
    write(DATASET / "review_packet.json", {"documents": {d: docs[d]["source_url"] if "source_url" in docs[d] else docs[d]["url"]
          for d in sorted(train_ids)}, "requirements": descriptions, "cases": review, "status": "awaiting blind review"})
    write(DATASET / "judged_cases.json", {"seed": 42, "train": train, "evaluation": evaluations,
          "requirements": descriptions, "final_test": [], "label_status": "source-backed provisional judgments"})
    quality = Counter()
    for s in train:
        full, masks = strengths(s["judgments"])
        mode = s["generation"]
        quality[f"{mode}:scenarios"] += 1
        quality[f"{mode}:multimatch"] += len(full) > 1
        quality[f"{mode}:two_failure_patterns"] += len(masks) > 1
        quality[f"{mode}:partial_documents"] += sum(masks.values())
    write(PHASE / "dataset_audit.json", {"training_scenarios": len(train), "generation": quality,
          "new_generation_examined": examined, "new_generation_rejected": rejected,
          "development": {k: len(v) for k, v in evaluations.items()}, "capability_cells": len(capabilities),
          "training_candidate_documents": len(train_ids), "training_domains": Counter(c["domain"] for c in train),
          "proposals_audited": len(proposals), "proposal_unique_requirement_sets": len({
              (s["source"], s["topic"], tuple(sorted(s["requirements"]))) for s in proposals}),
          "proposals_without_labels": sum(s["status"] == "unjudged candidate discovery" for s in proposals),
          "proposal_sources": proposal_data["count_by_source"],
          "proposal_shortlists_under_six": sum(len(s["candidate_refs"]) < 6 for s in proposals),
          "human_validated": 0})
    print(f"Built {len(train)} training cases and {sum(map(len, evaluations.values()))} development cases.")


if __name__ == "__main__":
    import sys

    if "--acquire" in sys.argv:
        acquire()
    build()
