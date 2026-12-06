"""Validate independently adjudicated test records before producing a split freeze."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

from src.evidence_context import normalized
from src.milestone import DATA
from src.pilot import load
from src.within_domain import DOC_PATH


def source_key(url):
    parsed = urlsplit(url)
    return (parsed.hostname or "").removeprefix("www."), parsed.path.rstrip("/")


def require_case(case, seen_doc_keys, seen_text, seen_queries):
    reviewers = case["reviewers"]
    if len(set(reviewers)) < 2 or case["author"] in reviewers or not case["adjudicator"].strip():
        raise ValueError("Use an independent author, two distinct reviewers and a named adjudicator")
    query = normalized(case["conversation"]).casefold()
    if not query or query in seen_queries:
        raise ValueError("Empty or repeated conversation")
    requirements = set(case["requirements"])
    judgements = case["judgments"]
    if not 2 <= len(requirements) <= 5 or len(case["requirements"]) != len(requirements) or len(judgements) < 2:
        raise ValueError("Use two to five distinct requirements and multiple judged candidates")
    seen_candidates = set()
    for row in judgements:
        key = source_key(row["source_url"])
        family = source_key(row["source_family_url"])
        if not row["source_family_url"].startswith("https://") or not row["source_url"].startswith("https://"):
            raise ValueError("Use HTTPS provenance for document and source family")
        text = row["text"]
        if key in seen_doc_keys or family in seen_doc_keys or normalized(text).casefold() in seen_text:
            raise ValueError("A development or training source appears in the final candidates")
        if key in seen_candidates:
            raise ValueError("Duplicate candidate in the same case")
        if set(row["requirements"]) != requirements or not isinstance(row["joint"], bool):
            raise ValueError("Adjudicate every requirement and the joint outcome")
        skipped = False
        scopes = []
        for value in row["requirements"].values():
            label, evidence = value["label"], value.get("evidence")
            if label not in {"supported", "contradicted", "unknown"}:
                raise ValueError(f"Invalid judgment: {label}")
            if label != "unknown" and (not evidence or normalized(evidence) not in normalized(text)):
                raise ValueError("Supported/contradicted labels require a verbatim source anchor")
            skipped |= label != "supported"
            if label == "supported" and value.get("scopes"):
                scopes.append(set(value["scopes"]))
        if row["joint"] and (skipped or (scopes and not set.intersection(*scopes))):
            raise ValueError("Joint satisfaction conflicts with the per-requirement labels or scopes")
        seen_candidates.add(key)
    seen_queries.add(query)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("adjudicated_json", type=Path)
    parser.add_argument("output_manifest", type=Path)
    args = parser.parse_args()
    raw = args.adjudicated_json.read_bytes()
    payload = json.loads(raw)
    cases = payload["cases"]
    if not cases or not payload["annotated_source_families_reviewed"]:
        parser.error("Provide a nonempty independently adjudicated set and confirm source-family review")
    old = [*load("data/processed/documents.json"), *load(DATA / "source_documents.json"), *load(DOC_PATH)]
    docs = {source_key(row[k]) for row in old for k in ("url", "source_url") if k in row}
    text = {normalized(row["text"]).casefold() for row in old}
    dataset = load(DATA / "scenarios.json")
    queries = {normalized(q).casefold() for row in [*dataset["train"], *dataset["development"],
               *load("data/next_milestone/within_domain_cases.json")["cases"]] for q in row["queries"]}
    ids = set()
    for case in cases:
        if not case["id"] or case["id"] in ids:
            raise ValueError("Empty or duplicate case identifier")
        require_case(case, docs, text, queries)
        ids.add(case["id"])
    with args.output_manifest.open("x", encoding="utf-8") as result:
        json.dump({"status": "frozen", "case_ids": sorted(ids), "independent_cases": len(ids),
                   "source_file_sha256": hashlib.sha256(raw).hexdigest()}, result, indent=2)
        result.write("\n")


if __name__ == "__main__":
    main()
