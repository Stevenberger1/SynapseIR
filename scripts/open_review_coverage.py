"""Audit the nine-method open shortlist and build its supplementary blind review."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

from scripts.research_review import PRIVATE, archived_item, speaker_turns
from scripts.summarize_completion import independent_reviews
from src.evidence_context import choose_context
from src.optimization_retrieval import corpus, page_key
from src.pilot import ROOT, load, write

BASELINES = Path("experiments/final_checks/presentation_baselines.json")
OPEN = Path("data/raw/completion_evaluation.json")
LEDGER = Path("experiments/learning/retrieval.json")
OUT = Path("experiments/final_checks/open_review_coverage.json")
POSITIVE = {"positive", "verified_positive", "fully_satisfies"}
NEGATIVE = {"verified_partial", "incompatible", "judged_nonrelevant"}


def existing_packet():
    coordinator = load(PRIVATE / "coordinator.json")
    pairs = {(r["case"], r["source_url"]) for r in coordinator["mapping"].values()}
    if len(pairs) != 87:
        raise ValueError("Use the original 87-item reviewer packet")
    return pairs


def inventory():
    archive = load(BASELINES)
    methods = list(archive["methods"])
    contract = load("experiments/completion/evaluation_protocol.json")
    if archive["pool_sha256"] != contract["artifact_sha256"]:
        raise ValueError("The nine-method archive refers to a different shared pool")
    ledger = {r["id"]: r for r in load(LEDGER)["predictions"]}
    rows = archive["case_ranks"]
    if rows.keys() != ledger.keys() or len(methods) != 9:
        raise ValueError("Expected the nine archived methods on all open cases")
    top = {method: {case: (case, r[method]["first"]) for case, r in rows.items()} for method in methods}
    return ledger, top


def original_label(ledger, pair):
    case, url = pair
    if url in ledger[case]["positives"]:
        return "positive"
    return ledger[case]["state_by_url"].get(url, "unjudged")


def pair_inventory():
    ledger, top = inventory()
    union = {pair for ranks in top.values() for pair in ranks.values()}
    return {pair for pair in union - existing_packet() if original_label(ledger, pair) not in POSITIVE | NEGATIVE}


def assessments(ledger, top):
    prior = load("experiments/learning/open_source_spot_review.json")["cases"]
    provisional = {(r["id"], r["url"]): r["judgment"] for r in prior}
    for path in ("data/final_checks/open_source_review.json", "data/final_checks/open_source_review_round2.json"):
        audit = load(path)
        provisional.update({(r["case"], r["url"]): r["label"]
                            for r in audit["judgments"] + audit.get("new_top_judgments", [])})
    expected = {case: {"urls": list(dict.fromkeys([*r["urls"], *(selections[case][1] for selections in top.values())]))}
                for case, r in ledger.items()}
    return provisional, independent_reviews(expected)


def bounds(label):
    return (1, 1) if label in POSITIVE else (0, 0) if label in NEGATIVE else (0, 1)


def paired(left, right, answerable, verdict):
    lo = hi = 0
    movable = set()
    for case in answerable:
        a, b = left[case], right[case]
        if a == b:
            continue
        al, ah = bounds(verdict(a))
        bl, bh = bounds(verdict(b))
        lo += bl - ah
        hi += bh - al
        if al != ah:
            movable.add(a)
        if bl != bh:
            movable.add(b)
    return [lo, hi], movable


def audit():
    ledger, top = inventory()
    provisional, human = assessments(ledger, top)
    previous = existing_packet()
    candidate = pair_inventory()
    pair_set = {key for ranks in top.values() for key in ranks.values()}
    answerable = {case for case, r in ledger.items() if r["positives"]}
    missing = candidate - human.keys()

    def source(key):
        return human.get(key) or provisional.get(key) or original_label(ledger, key)

    def independent(key):
        return human.get(key) or original_label(ledger, key)

    coverage = {}
    for method, ranks in top.items():
        keys = set(ranks.values())
        eligible = {ranks[case] for case in answerable}
        labels = Counter(source(key) for key in eligible)
        lower, upper = (sum(bounds(source(key))[i] for key in eligible) for i in (0, 1))
        coverage[method] = {"cases": len(keys), "answerable": len(eligible),
                            "original_packet_first": len(keys & previous),
                            "supplement_first": len(keys & candidate),
                            "new_pending_first": len(keys & missing),
                            "original_decisive_first": sum(original_label(ledger, k) in POSITIVE | NEGATIVE for k in keys),
                            "human_adjudicated_first": len(keys & human.keys()),
                            "original_known_full_at_1": sum(original_label(ledger, k) == "positive" for k in eligible),
                            "source_supported_first": lower, "source_unresolved_first": upper - lower,
                            "source_bounds": [lower, upper], "source_label_counts": dict(labels),
                            "original_plus_human_bounds": [sum(bounds(independent(k))[i] for k in eligible) for i in (0, 1)]}
    impact = Counter()
    primary = Counter()
    repeats = Counter(key for ranks in top.values() for key in ranks.values())
    comparisons = []
    focus = ({"rrf", "pretrained-4b"}, {"rrf", "ordinary-4b"},
             {"pretrained-4b", "ordinary-4b"}, {"pretrained-0.6b", "graded-partial-0.6b"})
    for left, right in combinations(top, 2):
        source_pair, movable = paired(top[left], top[right], answerable, source)
        independent_pair, _ = paired(top[left], top[right], answerable, independent)
        changes_direction = source_pair[0] < 0 < source_pair[1]
        if changes_direction:
            impact.update(movable)
        if {left, right} in focus and source_pair[0] <= 0 <= source_pair[1]:
            primary.update(movable)
        comparisons.append({"left": left, "right": right, "effect": "right minus left, cases",
                            "source_bounds": source_pair, "original_plus_human_bounds": independent_pair,
                            "pending_supplement_unresolved_pairs": len(movable & missing)})
    priority = [{"case": key[0], "url": key[1], "focus_comparisons": primary[key],
                 "sign_reversible_comparisons": impact[key], "methods_selecting": repeats[key]}
                for key in sorted(missing, key=lambda key: (-primary[key], -impact[key], -repeats[key], key))]
    aggregate = {"unique_first_ranked_pairs": len(pair_set), "in_original_packet": len(pair_set & previous),
                 "outside_original_packet": len(pair_set - previous),
                 "outside_packet_with_decisive_original_label": len(pair_set - previous - candidate),
                 "new_unique_judgments_required": len(candidate), "supplement_pending": len(missing),
                 "supplement_no_answer_pairs": sum(case not in answerable for case, _ in candidate),
                 "new_pending_pairs_material_to_focus": sum(primary[key] > 0 for key in missing),
                 "new_pending_pairs_in_sign_reversible_comparisons": sum(impact[key] > 0 for key in missing),
                 "by_method": coverage, "paired": comparisons}
    return aggregate, priority


def supplementary_items():
    from src.accuracy_train import inputs
    from src.learning_evaluation import study_queries

    archive, hashes = corpus()
    plan = load(OPEN)
    if hashes != plan["corpus_sha256"]:
        raise ValueError("Supplement requires the original archived corpus")
    source, docs, _ = inputs(True)
    legacy, fresh = study_queries(source, docs, load("data/learning/development_open.json"))
    cases = {r["id"]: r for r in legacy + fresh}
    passages = {r["id"]: dict(zip(r["ids"], r["texts"], strict=True)) for r in plan["open"]}
    for case, url in sorted(pair_inventory()):
        row = cases[case]
        conversation = row["queries"][0]
        turns = speaker_turns(conversation)
        requirements = [words for _, words in turns[1:]] if row["requirements"] else [words for _, words in turns]
        if not requirements:
            raise ValueError(f"Missing reviewer-facing requirements: {case}")
        passage = passages[case].get(url)
        if not passage:
            archived = archive[page_key(url)]
            passage = choose_context({"title": archived[0]["title"], "text": "\n\n".join(a["text"] for a in archived)},
                                     conversation, diversified=True, budget=1600)
        yield archived_item(archive, case, conversation, requirements, url, passage)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=PRIVATE / "open_review_coverage.json")
    args = parser.parse_args()
    aggregate, ranking = audit()
    write(args.output, aggregate)
    write(PRIVATE / "supplement_priority_private.json", ranking)
    print(f"{aggregate['new_unique_judgments_required']} supplementary pairs")


if __name__ == "__main__":
    main()
