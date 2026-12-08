"""Validate independently adjudicated test records before producing a split freeze."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

from src.evidence_context import normalized
from src.pilot import ROOT, load
from src.qwen_research import data_sources


def source_key(url):
    parsed = urlsplit(url)
    host = (parsed.hostname or "").removeprefix("www.")
    if host.endswith(".docs.kubernetes.io"):
        host = "kubernetes.io"
    return host, parsed.path.rstrip("/")


def require_case(case, seen_doc_keys, seen_text, seen_queries):
    reviewers = case["reviewers"]
    author = case["author"].strip().casefold()
    if (not isinstance(reviewers, list)
            or not all(isinstance(reviewer, str) and reviewer.strip() for reviewer in reviewers)
            or len({reviewer.strip().casefold() for reviewer in reviewers}) < 2
            or not author or author in {reviewer.strip().casefold() for reviewer in reviewers}
            or not case["adjudicator"].strip()):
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
        if (not row["source_family_url"].startswith("https://") or not row["source_url"].startswith("https://")
                or not key[0] or not family[0]):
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
            if label != "unknown" and (not evidence or not normalized(evidence) or normalized(evidence) not in normalized(text)):
                raise ValueError("Supported/contradicted labels require a verbatim source anchor")
            skipped |= label != "supported"
            if label == "supported" and value.get("scopes"):
                scopes.append(set(value["scopes"]))
        if row["joint"] and (skipped or (scopes and not set.intersection(*scopes))):
            raise ValueError("Joint satisfaction conflicts with the per-requirement labels or scopes")
        seen_candidates.add(key)
    if not any(row["joint"] for row in judgements) and not case.get("no_answer_reason", "").strip():
        raise ValueError("No-answer cases require an adjudicated explanation for the candidate universe")
    seen_queries.add(query)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("adjudicated_json", type=Path)
    parser.add_argument("output_manifest", type=Path)
    args = parser.parse_args()
    raw = args.adjudicated_json.read_bytes()
    payload = json.loads(raw)
    cases = payload["cases"]
    if not cases or payload["annotated_source_families_reviewed"] is not True:
        parser.error("Provide a nonempty independently adjudicated set and confirm source-family review")
    available = (("diverse", "data/raw/optimization_dataset.json"), ("expanded", "data/raw/scaling_dataset.json"))
    cohort = next((tag for tag, path in available if (ROOT / path).is_file()), "first")
    dataset, source_documents = data_sources(cohort)
    old = list(source_documents.values())
    text = {normalized(row["text"]).casefold() for row in old}
    if (ROOT / "experiments/scaling/training_expansion.json").is_file():
        old.extend(load("experiments/scaling/training_expansion.json")["documents"])
    if (ROOT / "experiments/scaling/official_source_manifest.json").is_file():
        old.extend(load("experiments/scaling/official_source_manifest.json")["sources"])
    if (ROOT / "experiments/optimization/expansion.json").is_file():
        old.extend(load("experiments/optimization/expansion.json")["sources"])
    for manifest, key in (("experiments/accuracy/technical_audit.json", "sources"),
                          ("experiments/accuracy/numerical_expansion.json", "documents")):
        if (ROOT / manifest).is_file():
            old.extend(load(manifest)[key])
    if (ROOT / "data/optimization/sqlite_challenge.json").is_file():
        old.append({"url": "https://www.sqlite.org/json1.html"})
    if (ROOT / "experiments/learning/expansion.json").is_file():
        old.extend(load("experiments/learning/expansion.json")["sources"])
    docs = {source_key(row[k]) for row in old for k in ("url", "source_url") if k in row}
    cohorts = [*dataset["train"], *(row for rows in dataset["evaluation"].values() for row in rows)]
    queries = {normalized(q).casefold() for row in cohorts for q in row["queries"]}
    for packet in ("data/scaling/blind_api_review.json", "data/scaling/blind_task_first_development.json",
                   "data/accuracy/blind_api_review.json", "data/accuracy/blind_numerical_review.json",
                   "data/accuracy/blind_authored_review.json", "data/learning/blind_training_expansion.json"):
        if (ROOT / packet).is_file():
            for row in load(packet)["cases"]:
                queries.add(normalized(row["conversation"]).casefold())
                docs.update(source_key(url) for url in row.get("candidate_urls", []))
    for packet in ("data/optimization/sqlite_challenge.json", "data/optimization/wikipedia_challenge.json",
                   "data/optimization/blind_expanded_review.json", "data/optimization/blind_counterfactual_review.json"):
        if (ROOT / packet).is_file():
            queries.update(normalized(q).casefold() for row in load(packet)["cases"] for q in row["queries"])
    if (ROOT / "data/learning/development_open.json").is_file():
        for row in load("data/learning/development_open.json")["cases"]:
            queries.update(normalized(q).casefold() for q in row["queries"])
            docs.update(source_key(url) for url in row["positive_ids"])
            if row.get("reference"):
                docs.add(source_key(row["reference"]))
    if (ROOT / "data/completion/diagnostic_protocol.json").is_file():
        for row in load("data/completion/diagnostic_protocol.json")["cases"]:
            docs.update(source_key(url) for url in row["sources"])
            for key in ("original", "reversal", "paraphrase", "no_answer"):
                if row[key]:
                    speaker = "Jo" if key == "no_answer" else "Noa"
                    queries.add(normalized(f"Dana: {row['background']}\n{speaker}: {row[key]}").casefold())
    open_predictions = ROOT / "experiments/learning/retrieval.json"
    if open_predictions.is_file():
        for row in load(open_predictions)["predictions"]:
            docs.update(source_key(url) for url in row["urls"][:50])
    task_first = ROOT / "data/completion/task_first_non_python.json"
    if task_first.is_file():
        for row in load(task_first)["cases"]:
            docs.update(source_key(candidate["url"]) for candidate in row["candidates"])
            queries.add(normalized("\n".join(row["turns"])).casefold())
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
