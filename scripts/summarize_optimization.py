"""Join scored shards, compare paired runs, and build a blind open review pool."""

from collections import Counter, defaultdict

from scripts.audit_scaling import abstention
from scripts.summarize_qwen_research import compare, scope_sensitivity
from src.milestone_models import scores_artifact
from src.optimization_data import OUT
from src.pilot import ROOT, load, write
from src.qwen_research import data_sources


def main():
    dataset, _ = data_sources()
    cases = {r["id"]: r for rows in dataset["evaluation"].values() for r in rows}
    groups = {r["id"]: (name, r["topic"]) for name,rows in dataset["evaluation"].items() for r in rows}
    revised = {r["id"]: r for r in scope_sensitivity(dataset)}

    def corrected(values):
        score_map = {r["scenario"]: r["scores"] for r in values["predictions"]}
        rows = [revised.get(sid, case) for sid,case in cases.items()]
        return scores_artifact(rows, [score_map[r["id"]] for r in rows])["summary"]["full_at_1"]
    scope = {}
    diagnosis = load("experiments/qwen_milestone/nli_reference.json")
    for item in diagnosis["predictions"]:
        a,b = item["source_profile"],item["nli"]
        if a != b:
            scope.setdefault(item["document"].split("-")[0], Counter())[f"{a}->{b}"] += 1
    result = {"nli_disagreements_by_domain": scope, "retrieval": {}, "runs": {}, "probes": {}}
    root = ROOT / OUT
    paths = sorted(root.glob("*.json"))
    reference = load(f"{OUT}/pretrained-06.json")["development"]["consolidated"]
    shards = [f"{OUT}/specialized-4b-{part}.json" for part in ("a", "b")]
    if all((ROOT / p).exists() for p in shards):
        raw = [load(p) for p in shards]
        results = {r["scenario"]: r["scores"] for shard in raw for r in shard["development"]["consolidated"]["predictions"]}
        if set(results) != set(cases) or sum(len(s["development"]["consolidated"]["predictions"]) for s in raw) != len(cases):
            raise ValueError("4B shards do not cover the same 50 cases exactly once")
        merged = scores_artifact(list(cases.values()), [results[sid] for sid in cases])
        result["runs"]["specialized-4b"] = {"metrics": merged["summary"], "paired": compare(reference, merged, groups),
            "runtime_seconds": sum(r["runtime_seconds"] for r in raw), "peak_mib": max(r["peak_mib"] for r in raw),
            "scope_corrected_full_at_one": corrected(merged)}
    pool = defaultdict(set)
    for path in paths:
        row = load(path)
        if "summary" in row and row["summary"].get("exact_available"):
            result["retrieval"][path.stem] = row["summary"]
            for r in row["predictions"]:
                pool[r["scenario"]].update(d for d, state in zip(r["urls"][:5],r["states"][:5],strict=True)
                                           if state in {"unjudged", "version_alias"})
        measurements = row.get("checkpoints") or ([row] if "development" in row else [])
        for checkpoint in measurements:
            for name, entry in checkpoint["development"].items():
                if {r["scenario"] for r in entry["predictions"]} != set(cases):
                    continue
                label = path.stem if "epoch" not in checkpoint else f"{path.stem}-epoch-{checkpoint['epoch']}"
                label = label if name == "consolidated" else f"{label}-{name}"
                result["runs"][label] = {"metrics": entry["summary"], "paired": compare(reference, entry, groups),
                    "scope_corrected_full_at_one": corrected(entry),
                    "abstention": {k:v for k,v in abstention(entry,cases,groups).items() if not k.endswith("decisions")},
                    "counterfactual": {k:v for k,v in checkpoint.get("counterfactual", {}).items() if k!="predictions"},
                    "runtime_seconds": row["runtime_seconds"], "peak_mib": row["peak_mib"],
                    "candidate_exposures_per_epoch": row.get("candidate_exposures_per_epoch"),
                    "training_loss": checkpoint.get("loss")}
        if row.get("predictions") and "suite" in row["predictions"][0]:
            probe_results = result["probes"].setdefault(path.stem, {})
            for suite in {p["suite"] for p in row["predictions"]}:
                relevant = [p for p in row["predictions"] if p["suite"] == suite]
                probe_results[suite] = {"answerable": sum(bool(p["gold"]) for p in relevant),
                    "correct_rank_one": sum(p["correct_at_one"] for p in relevant),
                    "unanswerable": sum(not p["gold"] for p in relevant),
                    "false_accepts": sum(not p["gold"] and p["accepted_at_zero"] for p in relevant)}
    write(f"{OUT}/analysis.json", result)
    write("data/optimization/blind_open_pool.json", {"cases": [{"scenario": sid,
        "conversation": cases[sid]["queries"][0], "candidate_urls": sorted(urls)} for sid, urls in sorted(pool.items())],
        "status": "Blind pool of unresolved independent retrieval candidates for human adjudication."})


if __name__ == "__main__":
    main()
