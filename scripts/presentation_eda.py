"""Regenerate presentation EDA from the archived snapshots, without changing data."""
import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path

from src.accuracy_train import inputs
from src.completion import technical_assets
from src.evidence_context import normalized
from src.learning_evaluation import study_queries
from src.optimization_retrieval import corpus, page_key
from src.pilot import ROOT, load, write

OUTPUT = Path("experiments/final_checks/presentation_eda.json")
FIGURES = ROOT / "reports/figures"


def signatures(values):
    return Counter(hashlib.sha256(normalized(v).encode()).hexdigest() for v in values)


def main():
    from tokenizers import Tokenizer
    import matplotlib.pyplot as plt
    import numpy as np

    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.tokenizer))
    dataset, docs = technical_assets()
    train = dataset["train"]
    source, base_docs, _ = inputs(True)
    old, fresh = study_queries(source, base_docs, load("data/learning/development_open.json"))
    development = old + fresh
    open_plan = load("data/raw/completion_evaluation.json")
    open_rows = open_plan["open"]
    parents, corpus_hashes = corpus()
    if open_plan["corpus_sha256"] != corpus_hashes:
        raise ValueError("Archive differs from the frozen open input")
    doc_ids = {d for row in train for d in row["candidate_ids"]}
    documents = [docs[key] for key in sorted(doc_ids)]
    labels, candidates = Counter(), Counter()
    for case in train:
        for doc in case["candidate_ids"]:
            j = case["judgments"][doc]
            cells = list(j["cells"].values())
            labels.update(c["label"] for c in cells)
            if j["joint"]:
                candidates["full"] += 1
            elif j["contradicted"]:
                candidates["partial_with_contradiction" if j["supported"] else "contradiction_without_support"] += 1
            elif any(c["label"] == "unknown" for c in cells):
                candidates["unresolved"] += 1
            else:
                candidates["nonjoint_without_unknown"] += 1
    train_queries = [r["queries"][0] for r in train]
    dev_queries = [r["queries"][0] for r in development]
    train_keys = {page_key(d["url"]) for d in documents}
    dev_keys = {page_key(url) for row in development for url in row["reference_urls"]}
    train_families = Counter(r.get("family") or r["topic"] for r in train)
    dev_families = Counter(r["family"] for r in development)
    speakers = Counter(len(set(re.findall(r"^([^:\n]{1,40}):", text, flags=re.M))) for text in train_queries)
    dev_speakers = Counter(len(set(re.findall(r"^([^:\n]{1,40}):", text, flags=re.M))) for text in dev_queries)
    requirements = Counter(len(r["requirements"]) for r in train)
    dev_requirements = Counter(len(r["requirements"]) for r in development)
    texts = {
        "Training conversations": train_queries,
        "Open development conversations": dev_queries,
        "Unique training document IDs": [d["text"] for d in documents],
        "Top-20 selected passage exposures": [p for row in open_rows for p in row["texts"][:20]],
    }
    lengths = {k: [len(result.ids) for result in tok.encode_batch(v, add_special_tokens=False)] for k, v in texts.items()}
    doc_frequency = signatures(texts["Unique training document IDs"])
    train_q, dev_q = signatures(train_queries), signatures(dev_queries)
    result = {
        "tokenizer": {"model": load("configs/models.json")["qwen-generator"],
                      "sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()},
        "training": {"cases": len(train), "unique_document_ids": len(doc_ids), "unique_canonical_source_urls": len(train_keys),
                     "speakers": dict(speakers), "requirements": dict(requirements), "labels": dict(labels),
                     "candidate_exposures_by_label": dict(candidates), "families": dict(train_families),
                     "domains": dict(Counter(r.get("domain", "unspecified") for r in train))},
        "open_development": {"cases": len(development), "known_answerable": sum(r["answerable"] for r in open_rows),
                             "families": dict(dev_families), "speakers": dict(dev_speakers), "requirements": dict(dev_requirements),
                             "unique_known_reference_urls": len(dev_keys), "corpus_parent_urls": len(parents),
                             "corpus_sections": sum(map(len, parents.values()))},
        "overlap": {"train_repeated_primary_queries": sum(v-1 for v in train_q.values()),
                    "open_repeated_primary_queries": sum(v-1 for v in dev_q.values()),
                    "train_open_identical_normalized_queries": len(train_q.keys() & dev_q.keys()),
                    "train_duplicate_normalized_document_text_extra_ids": sum(v-1 for v in doc_frequency.values()),
                    "train_open_shared_canonical_reference_urls": len(train_keys & dev_keys),
                    "train_open_exact_string_family_overlap": sorted(train_families.keys() & dev_families.keys())},
        "token_lengths": {k: {"count": len(v), "p50": float(np.percentile(v, 50)),
                               "p90": float(np.percentile(v, 90)), "max": max(v),
                               "above_512_raw_tokens": sum(length > 512 for length in v)} for k, v in lengths.items()},
        "sealed_independent_test": "Pending authentic collection and adjudication",
    }
    write(OUTPUT, result)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colors = ("#087f8c", "#36568c")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for offset, (label, a, b) in enumerate((("Speakers", speakers, dev_speakers), ("Requirements", requirements, dev_requirements))):
        keys = sorted(a.keys() | b.keys())
        target = axes[0, offset]
        target.bar([i - .17 for i in keys], [a[i] for i in keys], .34, color=colors[0], label="Training")
        target.bar([i + .17 for i in keys], [b[i] for i in keys], .34, color=colors[1], label="Open development")
        target.set(xlabel=label + " per conversation", ylabel="Cases", xticks=keys)
        if label == "Requirements" and 0 in keys:
            target.set_xticks(keys, ["Unlisted" if key == 0 else str(key) for key in keys])
        target.legend(frameon=False)
    ax = axes[1, 0]
    names = ("supported", "contradicted", "unknown")
    ax.bar(names, [labels[name] for name in names], color=("#087f8c", "#ad5941", "#887d99"))
    ax.set(ylabel="Candidate-requirement cells", title="Training supervision")
    ax = axes[1, 1]
    domain = Counter(r.get("domain", "unspecified") for r in train).most_common(8)
    ax.barh([k.replace("_", " ") for k, _ in reversed(domain)], [v for _, v in reversed(domain)], color=colors[1])
    ax.set(xlabel="Training cases", title="Most frequent recorded domains")
    fig.savefig(FIGURES / "presentation_eda_structure.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for label, values in lengths.items():
        xs = np.sort(np.asarray(values)).clip(min=1)
        ax.step(xs, np.arange(1, len(xs)+1) / len(xs), label=label, linewidth=2)
    ax.axvline(512, ls="--", color="#555", label="512-token input budget")
    ax.set(xscale="log", xlabel="Tokens per component (log scale)", ylabel="Fraction at or below length",
           title="Archived input lengths before prompt assembly")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(FIGURES / "presentation_eda_lengths.png", dpi=150)
    plt.close(fig)
    comparison = load("experiments/final_checks/presentation_baselines.json")["methods"]
    names = ["BM25", "Qwen Embedding", "RRF", "BGE on RRF", "Prompted on RRF",
             "Qwen 0.6B on RRF", "Adapted 0.6B on RRF", "Qwen 4B on RRF", "Ordinary 4B on RRF"]
    y = list(range(len(names)))
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for i, (name, metrics) in enumerate(zip(names, comparison.values(), strict=True)):
        ax.plot([metrics["known_full_at_1"], metrics["known_hit_at_20"]], [i, i], color="#c2cad5", zorder=1)
    for key, color, label in (("known_full_at_1", colors[0], "Known full at 1"),
                              ("known_hit_at_20", colors[1], "Known hit at 20")):
        ax.scatter([r[key] for r in comparison.values()], y, color=color, label=label, zorder=2)
    ax.set(yticks=y, yticklabels=names, xlabel="Answerable conversations out of 101", xlim=(0, 104),
           title="First recommendation and candidate availability")
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(FIGURES / "presentation_open_baselines.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
