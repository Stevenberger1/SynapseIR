"""Rebuild the git-ignored public data needed by scripts.midterm_evidence, without a GPU.

Run it in a separate clone, because the original builders also rewrite tracked files:

    git clone -c core.autocrlf=false <repository> rebuild && cd rebuild
    python -m scripts.rebuild_public_data <download folder>

Use Python 3.11 with numpy 2.4.6, scipy 1.17.1, pandas 3.0.3, scikit-learn 1.9.0, networkx 3.6.1, sympy 1.14.0,
pyarrow 24.0.0, matplotlib 3.10.9, tokenizers, beautifulsoup4 and lxml: several documents come from the docstrings
of those installed versions. Adapters, dense indexes and reviewer files are not rebuilt.
"""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from urllib.request import urlretrieve

from src.pilot import ROOT, load, write

SOURCE = "https://huggingface.co/datasets/nuhmanpk/dev-knowledge-base/resolve/6071ea28a64745a46a7f4572dd9a9ad1dba48aac/data/"
DOWNLOADS = {"devbase/train.parquet": SOURCE + "train-00000-of-00001.parquet", "devbase/test.parquet": SOURCE + "test-00000-of-00001.parquet",
             "tokenizer.json": "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/tokenizer.json"}


def module(name, *arguments):
    print("Running", name, flush=True)
    subprocess.run([sys.executable, "-X", "utf8", "-W", "ignore", "-m", name, *map(str, arguments)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


def set_newlines(path, newline):
    """The archived hashes cover exact bytes, and the two plans were saved with different line endings."""
    data = (ROOT / path).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", newline)
    (ROOT / path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def fixed_and_open_plan():
    """Repeat src.learning_evaluation's plan from the committed rankings instead of rerunning dense retrieval."""
    from src.accuracy_train import inputs
    from src.evidence_context import choose_context
    from src.learning_evaluation import PLAN, balanced_subset, corpus, page_key, representation, source_metadata, study_queries

    ledger = load("experiments/learning/retrieval.json")
    parents, hashes = corpus()
    if hashes != ledger["corpus_sha256"]:
        raise ValueError("Rebuilt corpus differs from the archived corpus")
    source, docs, earlier = inputs(True)
    payload = load("data/learning/development_open.json")
    historical, fresh = study_queries(source, docs, payload)
    ranked = {row["id"]: row for row in ledger["predictions"]}
    catalog = {url: {"title": parts[0]["title"], "text": "\n\n".join(p["text"] for p in parts)} for url, parts in parents.items()}
    docs.update({row["id"]: row for row in load("data/raw/accuracy_authored_documents.json")})
    authored = load("data/accuracy/authored_challenge.json")["cases"]
    closed = [dict(row, family=family, evaluation_set="expanded") for family, row in [*earlier, *(("pandas", c) for c in authored)]]
    texts = lambda store, ids, request: [choose_context(store[i], request, diversified=True, budget=1600) for i in ids]

    fixed, opened = [], []
    for case in [*historical, *fresh, *closed]:
        request, positives = case["queries"][0], case["positive_ids"]
        is_open = "scope" in case
        ids = list(dict.fromkeys([*ranked[case["id"]]["urls"][:8], *positives])) if is_open else case["candidate_ids"]
        query, = representation(request, "consolidated")
        fixed.append({"id": case["id"], "family": case["family"], "split": case["evaluation_set"], "query": query, "answerable": bool(positives),
                      "positives": positives, "states": source_metadata(case, ids), "ids": ids, "texts": texts(catalog if is_open else docs, ids, request)})
    selected = {row["id"] for row in [*balanced_subset(historical, 8), *balanced_subset(fresh, 8)]}
    for case in [*historical, *fresh]:
        if case["id"] not in selected:
            continue
        row, request = ranked[case["id"]], case["queries"][0]
        urls, good = row["urls"], set(row["positives"])
        known = ({page_key(docs[i]["url"]): state for i, state in source_metadata(case, case["candidate_ids"]).items()}
                 if case["evaluation_set"] == "legacy" else {})
        states = {url: {"state": "positive", "coverage": 1.} if url in good else known.get(url, {"state": row["state_by_url"][url], "coverage": None})
                  for url in urls}
        query, = representation(request, "consolidated")
        opened.append({"id": case["id"], "family": case["family"], "split": case["evaluation_set"], "query": query, "answerable": bool(good),
                       "ids": urls, "states": states, "positives": sorted(good), "texts": texts(catalog, urls, request)})
    write(PLAN, {"corpus_sha256": hashes, "development_sha256": payload["cases_sha256"], "fixed_cases": len(fixed),
                 "expanded": sum(row["split"] == "expanded" for row in fixed), "open_case_ids": [row["id"] for row in opened],
                 "fixed": fixed, "open": opened})
    return set_newlines(PLAN, b"\n")


def main(folder):
    for name, url in DOWNLOADS.items():
        target = folder / name
        if not target.exists():
            print("Downloading", name, flush=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".partial")
            urlretrieve(url, partial)
            partial.replace(target)
    (ROOT / "data/raw").mkdir(parents=True, exist_ok=True)
    module("scripts.build_scaling_dataset")
    import scripts.build_optimization_expansion as expansion
    expansion.procis_probes = lambda: None  # Needs a separate ProCIS archive and does not feed technical training.
    expansion.main()
    for name in ("build_accuracy_data", "extend_accuracy_data", "build_accuracy_challenge", "audit_learning_labels", "build_learning_data", "audit_completion_labels"):
        module("scripts." + name)
    module("scripts.expand_devbase", folder / "devbase", "--broad")
    module("scripts.acquire_scaling_sources")
    plan = fixed_and_open_plan()
    if plan != load("experiments/completion/fixed-pretrained-compact-eval.json")["plan_sha256"]:
        raise ValueError(f"Rebuilt fixed-pool plan hash differs: {plan}")
    module("scripts.prepare_completion_evaluation")
    print("Fixed plan", plan, "\nOpen plan ", set_newlines("data/raw/completion_evaluation.json", b"\r\n"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Where the public downloads are kept")
    main(parser.parse_args().folder.resolve())
