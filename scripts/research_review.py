"""Build offline blind review handoffs and validate returned decisions."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from src.evidence_context import normalized
from src.optimization_retrieval import corpus, page_key
from src.pilot import ROOT, load

PRIVATE = ROOT / "data/raw/validation"
LABELS = ("fully_satisfies", "verified_partial", "incompatible", "insufficient_evidence", "ambiguous_scope")
CELLS = ("supported", "contradicted", "unknown", "ambiguous")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def save(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2, ensure_ascii=False)
        out.write("\n")


def archive_match(archive, url):
    rows = archive[page_key(url)]
    exact = [row for row in rows if row["url"] == url]
    return (exact or rows)[0]


def speaker_turns(conversation):
    return [(speaker.strip(), words.strip()) for speaker, words in re.findall(
        r"^([^:\n]{1,40}):\s*(.+?)(?=\n[^:\n]{1,40}:|\Z)", conversation, re.M | re.S)]


def open_items():
    archive, _ = corpus()
    requirements = {r["id"]: r["requirements"] for r in load("data/learning/development_open.json")["cases"]}
    plan = load("data/raw/final_augmented_blind_review.json")
    for batch in plan["batches"]:
        for case in batch:
            clauses = requirements.get(case["case"]) or [
                words for _, words in speaker_turns(case["conversation"])[1:]
            ]
            if len(clauses) < 2:
                clauses = [words for _, words in speaker_turns(case["conversation"])]
            if not clauses:
                raise ValueError(f"Missing requirements for {case['case']}")
            for source in case["sources"]:
                yield archived_item(archive, case["case"], case["conversation"], clauses, source["url"],
                                    source["archived_selected_passage"])


def archived_item(archive, case, conversation, requirements, url, passage):
    row = archive_match(archive, url)
    snapshot_fields = ("url", "source_revision", "parent_sha256", "revision", "version")
    document = "\n\n".join(part["text"] for part in archive[page_key(url)]
                           if all(part.get(field) == row.get(field) for field in snapshot_fields))
    return {"case": case, "conversation": conversation, "requirements": requirements,
            "url": url, "passage": passage, "document": document,
            "provenance": {
                "version": row.get("version") or None, "source_revision": row.get("revision"),
                "archive_revision": row.get("source_revision"), "capture_time": row.get("crawl_timestamp"),
                "archived_url": row["url"] if row["url"] != url else None,
                "passage_sha256": hashlib.sha256(passage.encode()).hexdigest(),
            }}


def heldout_items(intake):
    if intake.get("source_family_reviewed") is not True or not intake["cases"]:
        raise ValueError("Supply genuine cases and confirm the independent source-family inventory review")
    seen = set()
    if not any(len(case["candidates"]) >= 3 for case in intake["cases"]):
        raise ValueError("Include cases with multiple candidate alternatives")
    for case in intake["cases"]:
        turns = speaker_turns(case["conversation"])
        if (not case["id"].strip() or case["id"] in seen or not case["author"].strip()
                or case["real_conversation_and_permission_confirmed"] is not True
                or len({speaker.casefold() for speaker, _ in turns}) < 2):
            raise ValueError("Each case needs a unique ID, an independent author and a permitted real multiparty conversation")
        seen.add(case["id"])
        if not 2 <= len(case["requirements"]) <= 5 or len(case["candidates"]) < 2:
            raise ValueError("Provide two to five requirements and at least two candidates")
        for source in case["candidates"]:
            if not source["version"].strip():
                raise ValueError("Give each candidate a source version, revision or archived snapshot identifier")
            yield {"case": case["id"], "conversation": case["conversation"], "requirements": case["requirements"],
                   "url": source["source_url"], "passage": source["text"],
                   "provenance": {"version": source["version"],
                                  "passage_sha256": hashlib.sha256(source["text"].encode()).hexdigest()}}


def html(path, payload):
    template = (ROOT / "review/index.html").read_text(encoding="utf-8")
    script = (ROOT / "review/review.js").read_text(encoding="utf-8")
    css = (ROOT / "review/review.css").read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")
    with path.open("x", encoding="utf-8") as out:
        out.write(template.replace("/*STYLE*/", css).replace("/*APP*/", script).replace("/*DATA*/", data))


def build(folder, scope, intake_path=None):
    intake = load(intake_path) if intake_path else None
    if scope == "open-supplement":
        from scripts.open_review_coverage import supplementary_items
        source = supplementary_items()
    else:
        source = open_items() if scope == "open" else heldout_items(intake)
    items = {}
    mapping = {}
    documents = {}
    for row in source:
        item = {k: row[k] for k in ("conversation", "requirements", "url", "passage", "provenance")}
        url = urlsplit(item["url"])
        if url.scheme != "https" or not url.hostname or not normalized(item["passage"]):
            raise ValueError("Expected an HTTPS source and nonempty archived passage")
        if any(not isinstance(req, str) or not req.strip() for req in item["requirements"]):
            raise ValueError("Use nonempty individual requirements")
        key = digest([scope, row["case"], item["url"]])[:16]
        if key in items:
            raise ValueError("Duplicate case-document pair")
        if row.get("document"):
            doc_hash = hashlib.sha256(row["document"].encode()).hexdigest()
            item["provenance"]["document_sha256"] = doc_hash
            documents[doc_hash] = row["document"]
        items[key] = {"id": key, **item}
        mapping[key] = {"case": row["case"], "source_url": row["url"]}
    if scope == "open" and len(items) != 87:
        raise ValueError("The original open packet must contain the 87 expected pairs")
    folder.mkdir(parents=True, exist_ok=True)
    ordered = [items[key] for key in sorted(items)]
    packet = digest(ordered)
    save(folder / "coordinator.json", {"scope": scope, "packet": packet, "items": ordered, "documents": documents,
                                       "mapping": mapping, "intake": intake})
    meta = {"packet": packet, "strict_evidence": scope == "heldout", "documents": documents}
    html(folder / "reviewer-a.html", {**meta, "role": "A", "items": ordered})
    alternate = sorted(ordered, key=lambda item: digest(["B", item["id"]]))
    html(folder / "reviewer-b.html", {**meta, "role": "B", "items": alternate})
    print(f"Prepared {len(items)} blind items in {folder}")


def person(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Enter a reviewer or adjudicator ID")
    return value.strip().casefold()


def validate_vote(vote, item, *, strict_evidence=False):
    marks = vote["requirements"]
    if (vote["label"] not in LABELS or not vote["evidence"].strip()
            or len(marks) != len(item["requirements"])):
        raise ValueError(f"Incomplete verdict for {item['id']}")
    states = []
    for mark in marks:
        label = mark["label"]
        if (label not in CELLS or (label in {"supported", "contradicted"} and not mark["evidence"].strip())
                or not isinstance(mark.get("scope", ""), str)):
            raise ValueError(f"Missing requirement evidence for {item['id']}")
        if (strict_evidence and label in {"supported", "contradicted"}
                and normalized(mark["evidence"]) not in normalized(item["passage"])):
            raise ValueError(f"Use a verbatim held-out source span for {item['id']}")
        states.append(label)
    if ((vote["label"] == "fully_satisfies" and any(state != "supported" for state in states))
            or (vote["label"] == "incompatible" and "contradicted" not in states
                and any(state != "supported" for state in states))
            or (vote["label"] == "ambiguous_scope" and "ambiguous" not in states)
            or (vote["label"] == "verified_partial" and ("supported" not in states or "contradicted" in states
                or "ambiguous" in states or all(state == "supported" for state in states)))):
        raise ValueError(f"Overall verdict and requirement verdicts conflict for {item['id']}")


def read_votes(data, record, role, items):
    if data["packet"] != record["packet"] or data["role"] != role:
        raise ValueError("Review return does not match its assigned packet")
    person(data["reviewer"])
    votes = {}
    for vote in data["votes"]:
        item = items.get(vote["id"])
        if item is None or vote["id"] in votes:
            raise ValueError("Unexpected or duplicate review item")
        validate_vote(vote, item, strict_evidence=record["scope"] == "heldout")
        votes[vote["id"]] = vote
    if votes.keys() != items.keys():
        raise ValueError(f"Expected {len(items)} completed decisions for reviewer {role}")
    return votes


def agreement(a, b, labels):
    pairs = list(zip(a, b, strict=True))
    matrix = {left: dict.fromkeys(labels, 0) for left in labels}
    for left, right in pairs:
        matrix[left][right] += 1
    count = len(pairs)
    agrees = sum(left == right for left, right in pairs)
    left_margin, right_margin = Counter(a), Counter(b)
    expected = sum(left_margin[key] * right_margin[key] for key in labels) / count**2
    observed = agrees / count
    return {"n": count, "agreements": agrees, "observed": observed,
            "cohen_kappa": (observed - expected) / (1 - expected) if expected < 1 else None, "matrix": matrix}


def signature(vote):
    return vote["label"], tuple((row["label"], scope_tags(row)) for row in vote["requirements"])


def scope_tags(mark):
    return tuple(sorted({tag.strip().casefold() for tag in mark.get("scope", "").split(",") if tag.strip()}))


def join(folder, a_path, b_path, decisions_path):
    coordinator = load(folder / "coordinator.json")
    if digest(coordinator["items"]) != coordinator["packet"]:
        raise ValueError("The coordinator packet no longer matches the original reviewer handoffs")
    if any(hashlib.sha256(text.encode()).hexdigest() != sha for sha, text in coordinator["documents"].items()):
        raise ValueError("An archived document changed after handoff")
    items = {item["id"]: item for item in coordinator["items"]}
    a, b = load(a_path), load(b_path)
    if person(a["reviewer"]) == person(b["reviewer"]):
        raise ValueError("Assign two different independent reviewers")
    if coordinator["scope"] == "heldout" and {person(case["author"]) for case in coordinator["intake"]["cases"]} & {
        person(a["reviewer"]), person(b["reviewer"])
    }:
        raise ValueError("Reviewers must be independent from the held-out case authors")
    av, bv = read_votes(a, coordinator, "A", items), read_votes(b, coordinator, "B", items)
    disputed = {key: item for key, item in items.items() if signature(av[key]) != signature(bv[key])}
    stats = {"packet": coordinator["packet"], "reviewers": [a["reviewer"], b["reviewer"]],
             "overall": agreement([av[k]["label"] for k in items], [bv[k]["label"] for k in items], LABELS),
             "requirements": agreement([c["label"] for k in items for c in av[k]["requirements"]],
                                       [c["label"] for k in items for c in bv[k]["requirements"]], CELLS),
             "disagreements": [{"id": key, "reviewer_a": av[key], "reviewer_b": bv[key]} for key in disputed]}
    if decisions_path is None:
        save(folder / "agreement.json", stats)
        html(folder / "adjudicator.html", {"packet": coordinator["packet"], "role": "adjudicator",
             "strict_evidence": coordinator["scope"] == "heldout",
             "documents": {sha: coordinator["documents"][sha] for item in disputed.values()
                           if (sha := item["provenance"].get("document_sha256"))},
             "items": [{**item, "opinions": [av[key], bv[key]]} for key, item in disputed.items()]})
        print(f"{len(disputed)} disagreements across {len(items)} items")
        return
    returned = load(decisions_path)
    adjudicator = returned["reviewer"]
    if person(adjudicator) in {person(a["reviewer"]), person(b["reviewer"])} or returned.get("confirmed") is not True:
        raise ValueError("An independent adjudicator must confirm all decisions")
    if coordinator["scope"] == "heldout" and person(adjudicator) in {
        person(case["author"]) for case in coordinator["intake"]["cases"]
    }:
        raise ValueError("The adjudicator must be independent from case authors")
    decisions = read_votes(returned, coordinator, "adjudicator", disputed)
    rows = []
    for key, item in items.items():
        vote = decisions.get(key, av[key])
        rows.append({**coordinator["mapping"][key], "label": vote["label"], "evidence": vote["evidence"],
                     "requirements": vote["requirements"], "reviewers": stats["reviewers"], "adjudicator": adjudicator,
                     "disagreed": key in disputed, "reviewer_votes": [av[key], bv[key]]})
    if coordinator["scope"] != "heldout":
        save(folder / "open_human_adjudications.json", {"packet": coordinator["packet"], "agreement": stats, "judgments": rows})
    else:
        export_heldout(folder, coordinator["intake"], rows, stats)
    print(f"Validated {len(rows)} adjudicated decisions")


def export_heldout(folder, intake, rows, stats):
    by_pair = {(row["case"], row["source_url"]): row for row in rows}
    cases = []
    for case in intake["cases"]:
        judgments = []
        for source in case["candidates"]:
            row = by_pair[case["id"], source["source_url"]]
            judgments.append({**source, "joint": row["label"] == "fully_satisfies", "verdict": row["label"],
                              "adjudication": row["evidence"],
                              "requirements": {req: {**mark, "label": "unknown" if mark["label"] == "ambiguous" else mark["label"],
                                                      "scopes": scope_tags(mark)}
                                               for req, mark in zip(case["requirements"], row["requirements"], strict=True)}})
        cases.append({**{key: value for key, value in case.items() if key != "candidates"}, "judgments": judgments,
                      "reviewers": row["reviewers"], "adjudicator": row["adjudicator"]})
    save(folder / "independent_final.json", {"annotated_source_families_reviewed": True, "cases": cases})
    save(folder / "heldout_review_audit.json", {"agreement": stats, "judgments": rows})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("open", "open-supplement", "heldout", "adjudicate", "finalize"))
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--intake", type=Path)
    parser.add_argument("--a", type=Path)
    parser.add_argument("--b", type=Path)
    parser.add_argument("--decisions", type=Path)
    args = parser.parse_args()
    folder = args.folder or (PRIVATE / "supplement" if args.mode == "open-supplement" else PRIVATE)
    if args.mode in {"open", "open-supplement", "heldout"}:
        if args.mode == "heldout" and not args.intake:
            parser.error("Supply the coordinator intake file")
        build(folder, args.mode, args.intake)
    else:
        if not (args.a and args.b) or (args.mode == "finalize" and not args.decisions):
            parser.error("Supply --a and --b and, for finalization, --decisions")
        join(folder, args.a, args.b, args.decisions if args.mode == "finalize" else None)


if __name__ == "__main__":
    main()
