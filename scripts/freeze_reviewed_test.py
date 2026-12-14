"""Validate independently adjudicated test records before producing a split freeze."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from src.accuracy_train import inputs
from src.evidence_context import normalized
from src.pilot import ROOT, load
from scripts.research_review import heldout_items
from scripts.score_independent_test import blind_plan


def source_key(url):
    parsed = urlsplit(url)
    host = (parsed.hostname or "").removeprefix("www.")
    if host.endswith(".docs.kubernetes.io"):
        host = "kubernetes.io"
    path = parsed.path.rstrip("/")
    if host == "github.com":
        path = re.sub(r"^(/[^/]+/[^/]+)/(?:blob|tree)/[^/]+", r"\1", path)
    if host == "docs.python.org":
        path = re.sub(r"^/(?:\d+\.\d+|\d+)(?=/)", "/major-version", path)
    if host == "scikit-learn.org":
        path = re.sub(r"^/(?:stable|dev|\d+(?:\.\d+)+)(?=/)", "/release", path)
    return host, path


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
        if family[1] and any(host == family[0] and path.startswith(family[1] + "/")
                             for host, path in seen_doc_keys):
            raise ValueError("A held-out family contains development or training documents")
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
    from scripts.research_review import LABELS, digest
    from scripts.validation_registration import checked_registry, registration_hash

    parser = argparse.ArgumentParser()
    parser.add_argument("adjudicated_json", type=Path)
    parser.add_argument("output_manifest", type=Path)
    args = parser.parse_args()
    raw = args.adjudicated_json.read_bytes()
    payload = json.loads(raw)
    cases = payload["cases"]
    if not cases or payload["annotated_source_families_reviewed"] is not True:
        parser.error("Provide a nonempty independently adjudicated set and confirm source-family review")
    checked_registry()
    # Recheck collection provenance even when a coordinator prepared the JSON outside the browser.
    list(heldout_items({"source_family_reviewed": True, "cases": [
        {**case, "candidates": case["judgments"]} for case in cases]}))
    if not any(sum(row["joint"] for row in case["judgments"]) > 1 for case in cases):
        parser.error("Include adjudicated cases with multiple jointly valid alternative documents")
    for case in cases:
        if any(row.get("verdict") not in LABELS or not row.get("adjudication", "").strip()
               or row["joint"] != (row["verdict"] == "fully_satisfies") for row in case["judgments"]):
            parser.error("Each held-out candidate needs a recorded adjudication consistent with its joint verdict")
        if not any(row["joint"] for row in case["judgments"]) and any(
            row.get("verdict") in {"ambiguous_scope", "insufficient_evidence"} for row in case["judgments"]
        ):
            parser.error("Resolve ambiguous or insufficient candidates before freezing a no-answer case")
    try:
        dataset, source_documents, _ = inputs(True)
        old = [*source_documents.values(), *load("data/raw/accuracy_authored_documents.json")]
    except FileNotFoundError as exc:
        parser.error(f"The complete archived training and development inventory is needed for a disjoint freeze: {exc.filename}")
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
    text = {normalized(row["text"]).casefold() for row in old if row.get("text")}
    docs = {source_key(row[k]) for row in old for k in ("url", "source_url", "source_family_url") if row.get(k)}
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
    recent_baselines = ROOT / "experiments/final_checks/presentation_baselines.json"
    if recent_baselines.is_file():
        for arms in load(recent_baselines)["case_ranks"].values():
            docs.update(source_key(run["first"]) for run in arms.values())
    technical_audit = ROOT / "experiments/final_checks/technical_completion_audit.json"
    if technical_audit.is_file():
        for demo in load(technical_audit)["demo_smokes_biu_rtx_3080"].values():
            queries.add(normalized(demo["conversation"]).casefold())
            docs.update(source_key(url) for url in demo["inspected_candidate_urls"])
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
    blind = blind_plan(sorted(cases, key=lambda case: case["id"]))
    plan_hash = hashlib.sha256((json.dumps(blind, ensure_ascii=False, indent=2) + "\n").encode()).hexdigest()
    with args.output_manifest.open("x", encoding="utf-8") as result:
        json.dump({"status": "frozen", "case_ids": sorted(ids), "independent_cases": len(ids),
                   "source_file_sha256": hashlib.sha256(raw).hexdigest(),
                   "registration_sha256": registration_hash(), "blind_plan_sha256": plan_hash,
                   "excluded_source_keys": len(docs), "excluded_source_keys_sha256": digest(sorted(docs))}, result, indent=2)
        result.write("\n")


if __name__ == "__main__":
    main()
