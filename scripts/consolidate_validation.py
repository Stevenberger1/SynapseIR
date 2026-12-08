"""Consolidate matched archived results and update bounds after independent review."""
import argparse
from os.path import relpath
from pathlib import Path

from scripts.render_completion_tables import paired_interval, table
from scripts.summarize_final_checks import (OUT, PREVIOUS, RAW, checked_results, external_results,
                                           fixed_replication, open_results, paired, plan_hash)
from src.learning_evaluation import summary
from src.pilot import ROOT, load, write

NAMES = {
    "pretrained-0.6b": "Pretrained 0.6B", "graded-partial-0.6b": "Graded partial 0.6B",
    "pretrained-4b": "Pretrained 4B", "ordinary-seed42": "Ordinary 4B, seed 42",
    "ordinary-seed7": "Ordinary 4B, seed 7", "ordinary-seed13": "Ordinary 4B, seed 13",
    "graded-partial-4b": "Graded partial 4B",
}


def fixed():
    path = RAW / "learning_evaluation_plan.json"
    cohort = {r["id"]: r for r in load(path)["fixed"]}
    plan = plan_hash(path)
    rows = {}
    reference = {}
    for key, tag in (("pretrained-0.6b", "fixed-pretrained-compact"), ("graded-partial-0.6b", "fixed-partial-compact")):
        _, predictions = checked_results(PREVIOUS / f"{tag}-eval.json", cohort, plan)
        if predictions.keys() != cohort.keys():
            raise ValueError("Compact fixed pool differs from the registered archive")
        rows[key] = {}
        for split in ("expanded", "legacy"):
            subset = {k: r for k, r in predictions.items() if r["split"] == split}
            rows[key][split] = summary(list(subset.values()))
            if split in reference:
                rows[key].setdefault("paired_vs_pretrained", {})[split] = paired(reference[split], subset)
            else:
                reference[split] = subset
    for name, row in fixed_replication(True).items():
        rows["pretrained-4b" if name == "pretrained" else "ordinary-" + name] = row
    return rows


def deltas(pair):
    if not pair:
        return "Reference"
    return f"{pair['wins']} / {pair['losses']} ({paired_interval(pair)})"


def pair_range(row):
    bounds = row.get("provisional_paired_effect", {}).get("possible_delta_cases")
    return f"{bounds[0]:+d} to {bounds[1]:+d}" if bounds else "Reference"


def ratio(row, key, denominator="answerable"):
    return f"{row[key]}/{row[denominator]}"


def render(data, output_path):
    def link(path):
        return Path(relpath(ROOT / path, (ROOT / output_path).parent)).as_posix()

    lines = ["# SynapseIR comparative validation", "",
             "All model scores below come from frozen development or external predictions. "
             "The independent technical test remains a separate evaluation.", "",
             "## Fixed-pool development reranking", ""]
    lines.append(table(("Ranker", "Expanded rank one", "Legacy rank one", "Expanded wins / losses (95% interval)",
                        "Legacy wins / losses (95% interval)"), [
        (NAMES[k], ratio(r["expanded"], "known_full_at_1", "cases"), ratio(r["legacy"], "known_full_at_1", "cases"),
         deltas(r.get("paired_vs_pretrained", {}).get("expanded")),
         deltas(r.get("paired_vs_pretrained", {}).get("legacy"))) for k, r in data["fixed"].items()
    ]))
    lines += ["", "The expanded fixed cohort has 77 cases, including six no-answer cases. These fixed-pool counts use "
                    "the total cohort as the denominator. The open tables use answerable conversations."]
    if (ROOT / OUT / "local_4070_summary.json").is_file():
        lines += ["", "The matched local 4B graded experiment used a different 71-case expanded subset. "
                  "Pretrained scored 54/71 expanded and 47/50 legacy, graded hard scored 53/71 and 46/50, "
                  f"and graded partial scored 53/71 and 48/50. [Paired local comparison]({link(OUT / 'local_4070_summary.json')})"]
    review = data["open"]
    for depth in ("20", "50"):
        lines += ["", f"## Shared open retrieval at depth {depth}", ""]
        lines.append(table(("Ranker", "Known rank one", "Known hit at 5", "Source-supported rank one", "Unresolved at rank one",
                            "Original plus independent bounds", "Known wins / losses (95% interval)", "Source-audited paired bounds"), [
            (NAMES[k], ratio(r, "known_full_at_1"), ratio(r, "known_hit_at_5"), ratio(r, "source_supported_first"),
             r["unresolved_first"], f"{r['original_plus_independent_bounds_at_1'][0]} to {r['original_plus_independent_bounds_at_1'][1]}",
             deltas(r.get("paired_vs_pretrained")), pair_range(r)) for k, values in review["systems"].items()
            for r in [values[depth]]
        ]))
    lines += ["", f"Independent adjudications loaded: {review['independent_judgments']}. "
              "Source-supported totals combine archival checks and any decisive independent judgments. "
              "The separate original-plus-independent bounds exclude provisional source assessments. Both ranges leave unresolved choices open. "
              "The paired intervals apply to known-reference rank one. Paired bounds apply to relevance and cancel shared unresolved choices. "
              "Depth 50 uses the stratified 32-case subset.", ""]
    names = {"bm25": "BM25", "base-compact": "Pretrained 0.6B", "trained-compact": "Graded partial 0.6B",
             "base-4b": "Pretrained 4B", "ordinary-4b": "Ordinary 4B", "partial-4b": "Graded partial 4B",
             "hard-4b": "Graded hard 4B", "bge": "BGE"}
    for key, heading in (("freshstack", "FreshStack nugget benchmark"), ("procis", "ProCIS target-turn relevance")):
        lines += [f"## {heading}", ""]
        lines.append(table(("Ranker", "Rank one", "Hit at 5", "nDCG at 10", "Wins / losses (95% interval)"), [
            (names[arm], ratio(r, "known_full_at_1"), ratio(r, "known_hit_at_5"),
             f"{r.get('graded_target_ndcg_at_10', r['ndcg_at_10_retrievable']):.3f}",
             deltas(r["paired_vs_base"]) if "paired_vs_base" in r else "Reference" if arm.startswith("base-") else "Unavailable")
            for arm, r in data["external"][key].items()
        ]))
        lines.append("")
    lines += ["## Evidence status", "",
              "- **Observed improvements.** Compact graded partial gained four expanded fixed-pool rank-one cases with zero losses. "
              "Its paired 95% interval is +1.3 to +9.1 percentage points. The same adapter gained three FreshStack cases with zero losses. "
              "Complete ProCIS prefixes gained three rank-one cases in each of the two uncapped 4B comparisons. "
              "The FreshStack and ProCIS intervals include zero.",
              "- **Negative results.** All four 4B arms retrieved the same 15 full FreshStack answers first. "
              "The 1,024-token technical check improved evidence visibility and reduced rank-one success in all three trained arms. "
              "Collective ProCIS augmentation lost one paired rank-one case against ordinary augmentation.",
              "- **Inconclusive.** The ordinary 4B adapter's provisional open gain remains small across seeds. "
              "Independent technical recommendation accuracy and joint satisfaction across real speakers require adjudication.",
              "", f"[Full experiment report]({link('reports/final_checks.md')}) | "
              f"[Independent protocol]({link('data/final_checks/independent_test_intake.md')})", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=RAW / "validation/comparative_results.md")
    parser.add_argument("--json", type=Path, default=RAW / "validation/comparative_results.json")
    args = parser.parse_args()
    content = {"fixed": fixed(), "open": open_results(True, include_compact=True, write_packet=False),
               "external": external_results(True)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.output).write_text(render(content, args.output), encoding="utf-8")
    write(args.json, content)


if __name__ == "__main__":
    main()
