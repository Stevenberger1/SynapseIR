"""Reapply the format and answer-leakage checks to saved dialogue outputs."""

from src.language_model import dialogue_issues
from src.pilot import ROOT, RUN, get_pilot, load, write


def main():
    config, docs, scenarios, judgments = get_pilot()
    scenarios_by_id = {scenario["id"]: scenario for scenario in scenarios}
    records = []
    for path in sorted((ROOT / RUN).glob("language_model*.json")):
        for sid, result in load(path)["scenarios"].items():
            if "dialogue_raw" not in result:
                continue
            scenario = scenarios_by_id[sid]
            positives = [docs[d]["title"] for d, judgment in judgments[sid].items() if judgment["joint"]]
            vocabulary = " ".join([scenario["topic"], *(config["requirements"][r] for r in scenario["requires"])])
            issues = dialogue_issues(result["dialogue_raw"], positives, vocabulary)
            if "generation_hit_token_limit" in result.get("dialogue_issues", []):
                issues.append("generation_hit_token_limit")
            records.append({"run": path.name, "scenario": sid, "issues": issues,
                            "eligible_for_independent_semantic_review": not issues})
    write(RUN / "dialogue_audit.json", {"records": records})


if __name__ == "__main__":
    main()
