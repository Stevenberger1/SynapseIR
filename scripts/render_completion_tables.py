"""Build concise result tables directly from the persisted completion summary."""

from pathlib import Path

from src.completion import OUT
from src.pilot import ROOT, load

def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(x) for x in row) + " |" for row in rows)
    return "\n".join(lines)


def cell(value, denominator):
    return f"{value}/{denominator}" if denominator else "—"


def paired_interval(result):
    interval = result.get("family_bootstrap_95")
    return f"{100*interval[0]:+.1f} to {100*interval[1]:+.1f} pp" if interval else "—"


def recall(result, split="expanded"):
    data = result.get("summary", {}).get(split)
    return cell(data["known_full_at_1"], data["answerable"]) if data else "—"


def counts_for(tag, training):
    key = tag.removeprefix("fixed-")
    step = None
    prefix, _, suffix = key.rpartition("-")
    if key not in training and prefix in training and suffix.isdigit():
        key, step = prefix, suffix
    run = training.get(key)
    if not run:
        return {}
    checkpoints = run["checkpoints"]
    return next((point["counts"] for point in checkpoints if str(point["step"]) == step), {}) if step else checkpoints[-1]["counts"]


def main():
    report = load(OUT / "summary.json")
    evaluation, training = report["evaluation"], report["training"]
    prior = load("experiments/learning/summary.json")["models"]
    matrix = []
    for name, compact, large in [
        ("Pretrained on the current scorer", "pretrained-compact", "pretrained-4b"),
        ("Pretrained from the earlier matched study", "", ""),
        ("Conventional technical from the earlier matched study", "", ""),
        ("Graded technical from the earlier matched study", "", ""),
        ("Verified technical, 100 unique", "scale-compact-50", "scale-4b-50"),
        ("Verified technical, 200 unique", "scale-compact-100", "scale-4b-100"),
        ("Largest verified technical cohort", "scale-compact-137", "scale-4b-137"),
        ("FollowIR, 150 groups with seed 42", "", "followir-4b"),
        ("Mixed", "", "mixed-4b"),
        ("Sequential", "sequential-compact", "sequential-4b"),
        ("Verified counterfactual with graded supervision", "reversal-compact", "reversal-4b"),
        ("Verified counterfactual with conventional supervision", "reversal-conventional-compact", "reversal-conventional-4b"),
        ("Verified partial negatives", "partial-compact", ""),
        ("Requirement-balanced negatives", "balanced-compact", ""),
    ]:
        values = [recall(evaluation.get("fixed-" + key, {})) for key in (compact, large)]
        if name == "Pretrained from the earlier matched study":
            values = [cell(prior[f"pretrained-{k}"]["fixed"]["expanded"]["known_full_at_1"], 71) for k in ("compact", "4b")]
        if name.startswith("Conventional technical"):
            values = [cell(prior[f"conventional-{k}"]["fixed"]["expanded"]["known_full_at_1"], 71) for k in ("compact", "4b")]
        if name.startswith("Graded technical"):
            values = [cell(prior[f"graded-{k}"]["fixed"]["expanded"]["known_full_at_1"], 71) for k in ("compact", "4b")]
        if name.startswith("FollowIR"):
            values[0] = cell(prior["followir-compact"]["fixed"]["expanded"]["known_full_at_1"], 71)
        if name == "Mixed":
            values[0] = cell(prior["mixed-compact"]["fixed"]["expanded"]["known_full_at_1"], 71)
        matrix.append([name, *values])
    fixed, scaling, reps, context, leading = [], [], [], [], {}
    for key in ("followir-compact", "followir-seed7-compact"):
        row = prior[key]["fixed"]
        reps.append([key + " (earlier study)", cell(row["legacy"]["known_full_at_1"], 50),
                     cell(row["expanded"]["known_full_at_1"], 71)])
    for tag, info in sorted(evaluation.items()):
        if not tag.startswith("fixed-"):
            continue
        values = info["summary"]
        if not {"legacy", "expanded"} <= values.keys():
            continue
        old, fresh = values["legacy"], values["expanded"]
        name = tag.removeprefix("fixed-")
        size = "4b" if "-4b" in name else "compact"
        if not name.startswith("pretrained-"):
            key = (fresh["known_full_at_1"], old["known_full_at_1"], fresh["ndcg_at_10_retrievable"])
            if size not in leading or key > leading[size][0]:
                leading[size] = key, name, recall(info)
        counts = counts_for(tag, training)
        cert = info.get("paired_against_pretrained", {}).get("expanded", {})
        fixed.append([tag.removeprefix("fixed-"), recall(info, "legacy"), recall(info),
                      cell(fresh["known_hit_at_5"], fresh["answerable"]), f'{fresh["ndcg_at_10_retrievable"]:.3f}',
                      f'{fresh["coverage_at_1_judged_mean"]:.3f} ({fresh["coverage_at_1_judged_count"]})',
                      paired_interval(cert)])
        if "scale-" in tag or "repeat100-" in tag:
            scaling.append([tag.removeprefix("fixed-"), counts.get("distinct_scenarios", "—"), counts.get("groups", "—"),
                            counts.get("update_count", "—"), counts.get("documents", "—"), len(counts.get("families", {})), counts.get("exposures", "—"),
                            counts.get("positives", "—"), counts.get("verified_negatives", "—"), recall(info)])
        if "-seed" in tag or tag == "fixed-partial-compact":
            label = "partial-compact (seed 42)" if tag == "fixed-partial-compact" else name
            reps.append([label, recall(info, "legacy"), recall(info)])
    matrix.append(["Highest new single-run LoRA score", *(
        f"{leading[size][2]} ({leading[size][1]})" if size in leading else "—" for size in ("compact", "4b")
    )])
    for tag, info in sorted(evaluation.items()):
        if "overall" not in info:
            continue
        row = info["overall"]
        context.append([tag, cell(row["known_full_at_1"], row["answerable"]), info["truncated"],
                        cell(info["evidence_visible"], info["evidence_total"])])
    open_table, open_accounting, depth_pairs = [], [], []
    for tag, depths in report["open"].items():
        for depth, row in sorted(depths.items(), key=lambda x: int(x[0])):
            denom = row["answerable"]
            open_table.append([tag.removeprefix("open-"), depth, row["cases"], cell(row["retrieved_reference"], denom),
                               cell(row["known_full_at_one"], denom), cell(row["known_hit_at_five"], denom),
                               cell(row["source_supported_first"], denom),
                               cell(row["unresolved_first_on_answerable"], denom),
                               cell(row["human_full_first"], row["human_judged_first"]),
                               paired_interval(row.get("paired_known_vs_pretrained", {}))])
            open_accounting.append([tag.removeprefix("open-"), depth, row["prior_reference_miss"],
                                    row["reference_in_pool_but_not_first"],
                                    row["source_supported_first"] - row["known_full_at_one"],
                                    row.get("first_version_alias", 0), row.get("first_incompatible", 0),
                                    row["no_answer_false_accept"]])
            if "depth_pair" in row:
                pair = row["depth_pair"]
                n = pair["answerable"]
                depth_pairs.append([tag.removeprefix("open-"), cell(pair["reference_at_twenty"], n),
                                    cell(pair["reference_at_fifty"], n), cell(pair["known_first_at_twenty"], n),
                                    cell(pair["known_first_at_fifty"], n), pair["top_document_changed"], pair["won"], pair["lost"]])
    flips, abstention, procis = [], [], []
    for tag, val in report["analyses"].items():
        if tag.startswith("contrast-"):
            flips.append([tag.removeprefix("contrast-"), val["pairs"], val.get("a_correct", 0), val.get("b_correct", 0),
                         val.get("both_directions_correct", 0), val.get("correct_paraphrase_top", 0),
                         val.get("explicit_incompatible_first", 0)])
        if tag.startswith("compatibility-"):
            before, after = val["zero_threshold_accepts"], val["held_out_counts"]
            abstention.append([tag.removeprefix("compatibility-"), after["answerable"], after["no_answer"],
                               before.get("correct", 0), after["correct_accepts"], before.get("no_answer", 0),
                               after["no_answer_false_accepts"]])
    for tag, val in evaluation.items():
        if not tag.startswith("procis-"):
            continue
        a, b = val["summary"]["ordinary"], val["summary"]["collective"]
        counts = training.get(tag, {}).get("checkpoints", [])
        procis.append([tag.removeprefix("procis-"), counts[-1]["counts"]["exposures"] if counts else 0,
                       cell(a["known_full_at_1"], a["answerable"]), f'{a["ndcg_at_10_retrievable"]:.3f}',
                       cell(b["known_full_at_1"], b["answerable"]), f'{b["ndcg_at_10_retrievable"]:.3f}',
                       cell(b["false_accept_no_answer"], b["no_answer"])])
    sections = [
        ("Model comparison on the 71 answerable expanded fixed cases",
         ("Method", "Qwen 0.6B", "Qwen 4B"), matrix),
        ("Dataset size and actual training exposures",
         ("Run", "Unique", "Groups", "Updates", "Distinct docs", "Families", "Exposures", "Positives", "Verified negatives", "Expanded Full@1"), scaling),
        ("Fixed-pool results, including behavioral and artificial training",
         ("Run", "Legacy Full@1", "Expanded Full@1", "Expanded Hit@5", "nDCG@10", "Judged coverage", "Paired 95% interval"), fixed),
        ("Direct comparisons on expanded fixed pools",
         ("Control → intervention", "Improved cases", "Regressed cases", "Paired 95% interval"),
         [[tag, pair["expanded"]["won"], pair["expanded"]["lost"], paired_interval(pair["expanded"])]
          for tag, pair in report["matched_interventions"].items()]),
        ("Additional seeds",
         ("Run", "Legacy Full@1", "Expanded Full@1"), reps),
        ("Context and passage selection on the shared diagnostic",
         ("Run", "Known Full@1", "Truncated candidate passages", "Visible evidence anchors"), context),
        ("Open recommendation on identical candidates",
         ("Ranker", "Depth", "Cases", "Reference retrieved", "Known Full@1", "Known Hit@5",
          "Source-supported Full@1", "Unresolved first", "Independent adjudication Full@1", "Paired 95% interval"), open_table),
        ("Open retrieval and relevance accounting",
         ("Ranker", "Depth", "Known reference absent", "Known reference present below first", "Source-checked alternatives at first",
          "Unresolved version alias at first", "Known incompatible at first", "False accepts on no-answer cases"), open_accounting),
        ("Paired depth changes on the shared 32-case subset",
         ("Ranker", "Known reference at 20", "Known reference at 50", "Full@1 from 20", "Full@1 from 50",
          "Changed first document", "Improved cases", "Regressed cases"), depth_pairs),
        ("Reversal and paraphrase diagnostics",
         ("Ranker", "Pairs", "Direction A", "Direction B", "Both directions", "Correct paraphrase", "Explicit incompatible first"), flips),
        ("No-answer calibration with one excluded family",
         ("Ranker", "Answerable", "No answer", "Known correct accepts at zero", "Known correct accepts calibrated",
          "False accepts at zero", "False accepts calibrated"), abstention),
        ("ProCIS matched augmentation",
         ("Arm", "Training exposures", "Ordinary Full@1", "Ordinary nDCG@10", "Collective Full@1", "Collective nDCG@10",
          "Collective no-answer false accepts"), procis),
    ]
    body = ["# SynapseIR completion results",
            "An em dash denotes an unmeasured cell or a denominator of zero. Earlier matched studies are explicitly labeled. "
            "Known hit counts use the frozen relevance references. The open source-supported count supplements those references "
            "with the targeted author source checks. Independent judgments, when available, have their own denominator. "
            "Paired intervals use 2,000 family-resampled bootstrap draws against the corresponding pretrained model."]
    for heading, headers, rows in sections:
        if rows:
            body += ["## " + heading, table(headers, rows)]
    target = ROOT / Path("reports/completion_tables.md")
    target.write_text("\n\n".join(body) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
