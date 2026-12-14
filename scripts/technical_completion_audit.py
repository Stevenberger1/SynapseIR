"""Check final technical assets and partition the archived compact-model errors."""
from collections import Counter
import json
from pathlib import Path

from scripts.live_demo import checked_shards
from scripts.open_review_coverage import NEGATIVE, POSITIVE, assessments, inventory, original_label
from scripts.research_review import PRIVATE, digest
from scripts.summarize_final_checks import plan_hash
from scripts.validation_registration import checked_registry, registration_hash
from src.completion import technical_assets
from src.evidence_context import normalized
from src.optimization_retrieval import corpus, page_key
from src.pilot import ROOT, load, write

OUT = Path("experiments/final_checks")
COMPLETION = Path("experiments/completion")


def compact_failures(parents):
    ledger, predictions = inventory()
    provisional, human = assessments(ledger, predictions)
    base, adapted = [predictions[m] for m in ("pretrained-0.6b", "graded-partial-0.6b")]
    plan = {r["id"]: r for r in load("data/raw/completion_evaluation.json")["open"]}
    counts = Counter()
    examples = {}
    transitions = Counter()
    for case, row in ledger.items():
        if not row["positives"]:
            continue
        key = adapted[case]
        first = human.get(key) or provisional.get(key) or original_label(ledger, key)
        previous = human.get(base[case]) or provisional.get(base[case]) or original_label(ledger, base[case])
        available = bool(set(row["positives"]) & set(row["urls"][:20]))
        if first in POSITIVE:
            category = "known_reference_first" if key[1] in row["positives"] else "supported_alternative_first"
        elif not available:
            category = "known_reference_absent_and_top_not_established_full"
        elif first == "verified_partial":
            category = "partial_top_with_known_reference_available"
        elif first == "incompatible":
            category = "incompatible_top_with_known_reference_available"
        elif first in NEGATIVE:
            category = "other_resolved_ranking_error_with_known_reference_available"
        else:
            category = "top_unresolved_with_known_reference_available"
        counts[category] += 1
        if base[case] != key:
            a = "supported" if previous in POSITIVE else "resolved_nonfull" if previous in NEGATIVE else "unresolved"
            b = "supported" if first in POSITIVE else "resolved_nonfull" if first in NEGATIVE else "unresolved"
            transitions[a + "_to_" + b] += 1
        if category.startswith(("partial_top", "incompatible_top", "other_resolved")):
            examples[case] = {"ranked_first": key[1], "source_verdict": first,
                              "same_first_as_pretrained": key == base[case]}
    probes = []
    for case, terms in (("python-dataclass", ("default_factory", "frozen=True")),
                        ("wal-readers", ("concurrently", "checkpointing"))):
        row = plan[case]
        url = next(u for u in row["positives"] if u in row["ids"][:20])
        passage = row["texts"][row["ids"].index(url)].casefold()
        source = " ".join(r["text"] for r in parents[page_key(url)]).casefold()
        probes.append({"case": case, "reference_url": url, "markers": [
            {"marker": term, "in_full_source": term.casefold() in source,
             "in_selected_reference_passage": term.casefold() in passage} for term in terms]})
    return {"partition": dict(counts), "different_first_choice_transitions": dict(transitions),
            "resolved_errors_with_reference_in_pool": examples, "literal_passage_probes": probes,
            "scope": "Source-audited development judgments are provisional. An absent known reference does not prove no valid retrieval.",
            "decision": "Defer additional training. The changed first choices contain no resolved regression from full to a partial or incompatible result."}


def checkpoint_audit():
    cfg = checked_registry()
    arms = {}
    for name, arm in cfg["arms"].items():
        row = {"model": arm["revision"], "adapter": arm["adapter"]}
        if arm["adapter"]:
            path = ROOT / arm["adapter"]
            for filename, key in (("adapter_model.safetensors", "weight_sha256"),
                                  ("adapter_config.json", "adapter_config_sha256")):
                if plan_hash(path / filename) != arm[key]:
                    raise ValueError(f"Checkpoint damaged or changed: {path / filename}")
            row["adapter_hashes_verified"] = True
        arms[name] = row
    return arms


def review_audit():
    result = {}
    for folder in (PRIVATE, PRIVATE / "supplement"):
        row = load(folder / "coordinator.json")
        if digest(row["items"]) != row["packet"] or len(row["mapping"]) != len(row["items"]):
            raise ValueError("Review packet integrity failure")
        for role in ("A", "B"):
            name = folder / f"reviewer-{role.lower()}.html"
            raw = name.read_text(encoding="utf-8").split("const packet = ", 1)[1]
            handoff, _ = json.JSONDecoder().raw_decode(raw)
            if (handoff["packet"] != row["packet"] or handoff["role"] != role
                    or set(handoff) != {"packet", "role", "items", "documents", "strict_evidence"}
                    or sorted(handoff["items"], key=lambda item: item["id"]) != row["items"]
                    or handoff["documents"] != row["documents"]):
                raise ValueError(f"Blind handoff differs from the coordinator manifest: {name}")
        result[folder.name] = {"items": len(row["items"]), "reviewer_files_present": 2,
                               "adjudicated_return_present": (folder / "open_human_adjudications.json").is_file()}
    return result


def experiment_inventory():
    c, f = COMPLETION, OUT
    groups = {
        "nine_baselines": [f / "presentation_baselines.json", f / "open_review_coverage.json"],
        "both_sizes": [c / f"fixed-pretrained-{size}-eval.json" for size in ("compact", "4b")],
        "conventional_vs_graded": [c / f"fixed-reversal-{method}-4b-eval.json" for method in ("control", "conventional")]
                                  + [c / "fixed-reversal-4b-eval.json"],
        "graded_hard_vs_partial": [f / "local_4070_summary.json", f / "local-4070-hard-4b-eval.json",
                                   f / "local-4070-partial-4b-eval.json"],
        "requirement_balancing": [c / "sampling_interventions.json", c / "fixed-balanced-compact-eval.json",
                                  c / "fixed-partial-compact-eval.json"],
        "training_sources_and_order": [c / "fixed-scale-4b-50-eval.json"] + [
            c / f"fixed-{name}-4b-eval.json" for name in ("followir", "mixed", "sequential")],
        "procis_training": [c / f"procis-{name}-eval.json" for name in ("original", "ordinary", "collective")],
        "counterfactual": [c / f"contrast-reversal-{name}-eval.json" for name in ("4b", "control-4b")],
        "behavior_and_artificial": [c / f"{name}-compact-train.json" for name in ("behavior", "artificial")]
                                   + [c / f"fixed-{name}-compact-eval.json" for name in ("behavior", "artificial")],
        "curves_and_exposure": [Path("reports/figures/completion_learning.png"), c / "scale-partial-compact-train.json",
                                c / "scale-compact-train.json", c / "summary.json"],
        "three_seeds": [c / "reversal-control-4b-train.json",
                        c / "final-ordinary-4b-seed7-train.json", c / "final-ordinary-4b-seed13-train.json"],
        "context": [c / "context_visibility.json", f / "final-context-reversal-control-4b-512-eval.json",
                    f / "final-context-reversal-control-4b-1024-eval.json"],
        "external": [f / "freshstack_reservation.json", f / "procis_natural.json", f / "final_comparisons.json"],
        "no_answer_and_rejection": [c / "compatibility-pretrained-compact-eval.json",
                                    c / "compatibility-pretrained-4b-eval.json", f / "final_comparisons.json"],
        "eda_and_error_examples": [f / "presentation_eda.json", Path("reports/presentation_evidence.md"),
                                   Path("reports/figures/presentation_eda_structure.png")],
    }
    return {name: {path.as_posix(): plan_hash(path) for path in paths} for name, paths in groups.items()}


def demos(dataset):
    result = {}
    prior = [*dataset["train"], *(r for rows in dataset["evaluation"].values() for r in rows),
             *load("data/learning/development_open.json")["cases"]]
    seen = {normalized(text).casefold() for row in prior for text in row["queries"]}
    for case in ("queue-observability", "multi-platform-build"):
        path = Path(f"data/raw/live_demo/{case}.json")
        row = load(path)
        actual = {stage: outputs[0] for stage, outputs in row["rankings"].items()}
        if any(set(r["url"] for r in row["rankings"][arm]) != set(row["passages"])
               for arm in ("rrf", "pretrained", "adapted")):
            raise ValueError("The live demo used different reranking inputs")
        if normalized(row["conversation"]).casefold() in seen:
            raise ValueError(f"Demo repeats an archived training or development conversation: {case}")
        result[case] = {"conversation": row["conversation"], "query": row["consolidated_query"], "first": actual,
                        "seconds": row["seconds"], "candidates": len(row["passages"]),
                        "reranker_truncated_candidates": row["reranker_truncated_candidates"],
                        "models": row["models"], "pc_artifact_sha256": plan_hash(path),
                        "exact_conversation_match_in_prior_technical_rows": False,
                        "inspected_candidate_urls": sorted({item["url"] for stage in row["rankings"].values()
                                                            for item in stage}),
                        "laravel_domains_in_rrf_top20": sum("laravel.com/" in url for url in row["passages"])}
    return result


def main():
    parents, hashes = corpus()
    shards = checked_shards(parents, hashes)
    dataset, documents = technical_assets()
    result = {"registered_scoring_sha256": registration_hash(), "registered_arms": checkpoint_audit(),
              "corpus_parents": len(parents), "corpus_sections": sum(map(len, parents.values())),
              "index_shards_verified": len(shards), "technical_training_cases_available": len(dataset["train"]),
              "technical_document_registry_entries_available": len(documents),
              "review_handoffs": review_audit(), "experiment_examples_sha256": experiment_inventory(),
              "demo_smokes_biu_rtx_3080": demos(dataset), "retrieved_negative_analysis": compact_failures(parents)}
    write(OUT / "technical_completion_audit.json", result)


if __name__ == "__main__":
    main()
