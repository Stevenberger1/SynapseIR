"""Register the independent evaluation settings and enforce the scoring contract."""
import argparse
import subprocess
import sys
from pathlib import Path

from scripts.research_review import digest, save
from scripts.score_independent_test import fingerprint
from src.pilot import ROOT, load

REGISTRY = ROOT / "data/final_checks/validation_registration.json"
RUNTIME = ("configs/models.json", "src/completion_eval.py", "src/learning.py", "src/learning_evaluation.py",
           "src/pretrained.py", "src/completion.py", "src/pilot.py", "src/qwen_research.py")
ARMS = {
    "base-0.6b": ("qwen-reranker", None, None),
    "partial-0.6b": ("qwen-reranker", "partial-compact", "partial-compact"),
    "base-4b": ("qwen-reranker-4b", None, None),
    "ordinary-4b": ("qwen-reranker-4b", "reversal-control-4b", "reversal-control-4b"),
    "ordinary-4b-seed7": ("qwen-reranker-4b", "final-ordinary-4b-seed7", "final-ordinary-4b-seed7"),
    "ordinary-4b-seed13": ("qwen-reranker-4b", "final-ordinary-4b-seed13", "final-ordinary-4b-seed13"),
    "partial-4b": ("qwen-reranker-4b", "local-4070-partial-4b", "local-4070-partial-4b"),
}


def runtime_hashes():
    return {name: digest((ROOT / name).read_text(encoding="utf-8")) for name in RUNTIME}


def registration_hash():
    return digest(load(REGISTRY))


def registration():
    catalog = load("configs/models.json")
    arms = {}
    for name, (model, adapter, tag) in ARMS.items():
        checkpoint = load(f"experiments/completion/{tag}-train.json")["checkpoints"][-1] if tag else None
        path = checkpoint["adapter"] if checkpoint else None
        if checkpoint and Path(path).parts[-2] != adapter:
            raise ValueError(f"Unexpected checkpoint for {name}")
        weight = fingerprint(ROOT / path / "adapter_model.safetensors") if path else None
        if checkpoint and weight != checkpoint["sha256"]:
            raise ValueError(f"Weight does not match the completed run for {name}")
        arms[name] = {"model": model, "revision": catalog[model], "adapter": path,
                      "weight_sha256": weight,
                      "adapter_config_sha256": fingerprint(ROOT / path / "adapter_config.json") if path else None}
    return {
        "registered_before_independent_labels": True, "development_commit": "f666990",
        "primary_comparison": ["base-4b", "ordinary-4b"], "arms": arms,
        "inference": {"scope": "fixed", "context": 512, "batch": 4, "offset": 0, "limit": 0,
                      "query": "Complete ordered conversation", "accept_if_margin_above": 0},
        "retrieval": {"independent_primary": "Coordinator-frozen judged candidate pool. No first-stage retrieval.",
                      "heldout_candidate_order": "Lexicographic source URL before reranking",
                      "tie_rule": "Descending score then lexicographic source URL",
                      "historical_open_pool": "Frozen Qwen embedding and section BM25 reciprocal rank fusion pool",
                      "historical_open_depths": [20, 50],
                      "historical_pool_sha256": load("experiments/completion/evaluation_protocol.json")["artifact_sha256"],
                      "historical_retrieval_config_sha256": fingerprint(ROOT / "experiments/learning/retrieval.json")},
        "endpoints": {"primary": "Joint satisfaction at rank 1 on answerable cases",
                      "secondary": ["Known hit at 5", "Binary nDCG at 10", "Coverage at rank 1", "No-answer false acceptance"],
                      "paired": "Wins, losses, paired percentage-point effect, 95% cluster bootstrap and exact two-sided McNemar",
                      "unresolved": "Report lower and upper bounds. Shared unresolved choices cancel in paired bounds."},
        "runtime_sha256": runtime_hashes(),
    }


def checked_registry():
    locked = load(REGISTRY)
    if runtime_hashes() != locked["runtime_sha256"]:
        raise ValueError("The scoring implementation differs from the registered evaluation")
    return locked


def verify_run(prediction, arm):
    locked = checked_registry()
    selected = locked["arms"][arm]
    config = prediction["config"]
    fixed = locked["inference"]
    if (any(config[k] != fixed[k] for k in ("scope", "context", "batch", "offset", "limit"))
            or config["model"] != selected["model"] or config["adapter"] != selected["adapter"]
            or prediction["revision"] != selected["revision"]
            or prediction.get("adapter_sha256") != selected["weight_sha256"]
            or prediction.get("adapter_config_sha256") != selected["adapter_config_sha256"]
            or prediction.get("registration_sha256") != registration_hash()):
        raise ValueError(f"Prediction does not match the frozen arm or inference configuration: {arm}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("register", "score"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    if args.mode == "register":
        save(REGISTRY, registration())
        return
    if not (args.arm and args.plan and args.freeze):
        parser.error("Scoring requires --arm, --plan and --freeze")
    plan = args.plan.resolve()
    case_freeze = load(args.freeze)
    if (case_freeze.get("status") != "frozen"
            or case_freeze.get("registration_sha256") != registration_hash()
            or case_freeze.get("blind_plan_sha256") != fingerprint(plan)):
        raise ValueError("The case freeze and blind plan do not match the registration")
    locked = checked_registry()
    arm = locked["arms"][args.arm]
    options = ["--model", arm["model"], "--context", "512", "--batch", "4",
               "--plan", str(plan), "--scope", "fixed", "--tag", f"independent-{args.arm}",
               "--output-dir", str(plan.parent), "--registration", str(REGISTRY)]
    if arm["adapter"]:
        weights = ROOT / arm["adapter"] / "adapter_model.safetensors"
        config = weights.with_name("adapter_config.json")
        if fingerprint(weights) != arm["weight_sha256"] or fingerprint(config) != arm["adapter_config_sha256"]:
            raise ValueError("Adapter differs from the registered checkpoint")
        options.extend(["--adapter", arm["adapter"]])
    subprocess.run([sys.executable, "-m", "src.completion_eval", *options], cwd=ROOT, check=True)
    verify_run(load(plan.parent / f"independent-{args.arm}-eval.json"), args.arm)


if __name__ == "__main__":
    main()
