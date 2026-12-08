"""Run the remaining comparisons on one authorized worker GPU."""

import argparse
import subprocess
import sys
from pathlib import Path

from src.pilot import ROOT, load

OUT = Path("experiments/final_checks")
TRAIN_OUT = Path("experiments/completion")
ADAPTERS = Path("data/raw/completion_adapters")
COMPACT = "qwen-reranker"
LARGE = "qwen-reranker-4b"
BEST_LARGE = "reversal-control-4b"
PARTIAL_LARGE = "final-partial-4b"


def score(tag, model, *, scope="fixed", context=512, adapter=None, plan=None, offset=0, limit=0):
    batch = 5 if context == 1024 and model == LARGE else 8 if model == LARGE else 12
    options = ["src.completion_eval", "--tag", tag, "--model", model, "--scope", scope,
               "--context", str(context), "--batch", str(batch), "--output-dir", OUT.as_posix()]
    if adapter:
        options += ["--adapter", (ADAPTERS / adapter / "50").as_posix()]
    if plan:
        options += ["--plan", f"data/raw/{plan}"]
    if limit:
        options += ["--offset", str(offset), "--limit", str(limit)]
    return 210, options


def training(tag, *, policy="verified", seed=42, variant="standard"):
    return 215, ["src.completion", "train", "--model", LARGE, "--groups", "100", "--tag", tag,
                 "--seed", str(seed), "--cohort-seed", "42", "--policy", policy,
                 "--variant", variant, "--max-updates", "25"]


def jobs(phase):
    if phase == "transfer":
        for policy in ("partial", "hard"):
            tag = f"final-{policy}-4b"
            yield training(tag, policy=policy)
            yield score(tag, LARGE, adapter=tag)
        for offset in range(0, 104, 26):
            yield score(f"{PARTIAL_LARGE}-open-shard{offset}", LARGE, scope="open",
                        adapter=PARTIAL_LARGE, offset=offset, limit=26)
    elif phase == "replication":
        for seed in (7, 13):
            tag = f"final-ordinary-4b-seed{seed}"
            yield training(tag, seed=seed, variant="ordinary-reversal")
            yield score(tag, LARGE, adapter=tag)
            for offset in range(0, 104, 26):
                yield score(f"{tag}-open-shard{offset}", LARGE, scope="open", adapter=tag, offset=offset, limit=26)
    elif phase == "context":
        for model, adapter in ((COMPACT, "partial-compact"), (LARGE, BEST_LARGE), (LARGE, PARTIAL_LARGE)):
            for tokens in (512, 1024):
                yield score(f"final-context-{adapter}-{tokens}", model, scope="context", context=tokens, adapter=adapter)
    else:
        for model, adapter, tag in ((COMPACT, None, "base-compact"), (COMPACT, "partial-compact", "trained-compact"),
                                    (LARGE, None, "base-4b"), (LARGE, BEST_LARGE, "ordinary-4b"),
                                    (LARGE, PARTIAL_LARGE, "partial-4b"), ("bge-reranker", None, "bge")):
            yield score(f"final-freshstack-{tag}", model, adapter=adapter, plan="final_freshstack.json")
            yield score(f"final-procis-{tag}", model, adapter=adapter, plan="final_procis_natural.json", scope="procis")
            if model == LARGE:
                yield score(f"final-procis-opener-{tag}", model, adapter=adapter, plan="final_procis_opener.json", scope="procis")


def execute(duration, options):
    tag = options[options.index("--tag") + 1]
    if options[0] != "src.completion":
        target = ROOT / OUT / f"{tag}-eval.json"
        if not target.is_file():
            subprocess.run([sys.executable, "-u", "-m", *options], cwd=ROOT, timeout=duration, check=True)
        return
    manifest = ROOT / TRAIN_OUT / f"{tag}-train.json"
    for _ in range(4):
        state = load(manifest) if manifest.is_file() else {}
        if state.get("completed"):
            return
        command = [sys.executable, "-u", "-m", *options, *(["--resume"] if state else [])]
        try:
            subprocess.run(command, cwd=ROOT, timeout=duration, check=True)
        except subprocess.TimeoutExpired:
            # A committed checkpoint can be resumed even when the process was capped.
            if not manifest.is_file():
                raise
    if not manifest.is_file() or not load(manifest)["completed"]:
        raise RuntimeError(f"Bounded attempts left {tag} incomplete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("transfer", "replication", "context", "external"))
    parser.add_argument("--run", action="store_true", help="Execute on the authorized worker instead of printing the schedule")
    args = parser.parse_args()
    for seconds, command in jobs(args.phase):
        print(seconds, "python -m", *command, flush=True)
        if args.run:
            execute(seconds, command)
