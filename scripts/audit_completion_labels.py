"""Verify remaining direct incompatibilities against pinned implementations and documents."""

import ast
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from scripts.build_corpus import fetch
from src.accuracy_train import inputs
from src.completion import DATA, OUT, technical_assets, verified_negative
from src.pilot import load, write

PIN = "25dee604bae18205b01548348388baf7a1cdfe0e"
RAW = f"https://raw.githubusercontent.com/scikit-learn/scikit-learn/{PIN}/"
SKLEARN = {
    "ExtraTreeClassifier": ("sklearn/tree/_classes.py", {"fit_parallel": "n_jobs"}),
    "DecisionTreeClassifier": ("sklearn/tree/_classes.py", {"fit_parallel": "n_jobs"}),
    "GradientBoostingClassifier": ("sklearn/ensemble/_gb.py",
                                   {"fit_parallel": "n_jobs", "class_weight": "class_weight", "monotone": "monotonic_cst"}),
    "SVC": ("sklearn/svm/_classes.py", {"fit_parallel": "n_jobs"}),
    "LinearSVC": ("sklearn/svm/_classes.py", {"fit_parallel": "n_jobs"}),
    "MultinomialNB": ("sklearn/naive_bayes.py", {"fit_parallel": "n_jobs", "class_weight": "class_weight"}),
    "LogisticRegression": ("sklearn/linear_model/_logistic.py", {"monotone": "monotonic_cst"}),
}


def decisions(docs):
    import numpy as np
    if sys.version_info[:3] != (3, 11, 9) or np.__version__ != "2.4.6":
        raise ValueError("Audit uses the pinned 3.11.9 and NumPy 2.4.6 behavior")
    files = sorted({path for path, _ in SKLEARN.values()})
    with ThreadPoolExecutor() as executor:
        source = dict(zip(files, executor.map(lambda p: ast.parse(fetch(RAW + p)), files), strict=True))
    out = []

    def add(doc, requirement, label, evidence, url=None):
        out.append({"document": doc, "requirement": requirement, "label": label, "evidence": evidence,
                    "source": url or docs[doc].get("source_url", docs[doc]["url"])})

    for name, (path, requirements) in SKLEARN.items():
        cls = next(n for n in source[path].body if isinstance(n, ast.ClassDef) and n.name == name)
        init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        params = {arg.arg for arg in [*init.args.posonlyargs, *init.args.args, *init.args.kwonlyargs]}
        assert init.args.kwarg is None
        for requirement, option in requirements.items():
            if requirement == "fit_parallel" and ("parallel" in (ast.get_docstring(cls) or "").casefold()):
                continue
            if option not in params:
                add(name, requirement, "contradicted", f"The pinned {name} public constructor has no {option} control. "
                    "The finding addresses this direct fit API and its documented configuration.")
    src = np.array([9, 4, 7])
    for name, value in (("sort", np.sort(src)), ("partition", np.partition(src, 1))):
        assert sorted(value.tolist()) == [4, 7, 9]
        add(f"numpy-array-ordering:{name}", "numpy_indices", "contradicted",
            "The call returns numeric input values. Index permutations use the separate arg-sort or arg-partition API.")
    for name in ("call", "check_call"):
        fn = getattr(subprocess, name)
        result = fn([sys.executable, "-c", "import sys; print(2); print(3,file=sys.stderr)"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert type(result) is int and result == 0
        add(f"cpython-subprocess-apis:{name}", "python_separate_errors", "contradicted",
            "The executable call returns an integer, including when separate streams are configured, so it cannot return both outputs.")

    pg_cases = [
        ("pg-sparse-vectors", "neighbor_query", "supported", "LIMIT 5",
         "The pinned example uses ORDER BY on sparse-vector L2 distance and LIMIT 5."),
        ("pg-hnsw", "faster_build", "contradicted", "slower build times",
         "The pinned comparison describes HNSW builds as slower than IVFFlat."),
        ("pg-hnsw", "ann_hamming", "supported", "bit_hamming_ops",
         "The pinned HNSW index example uses the binary Hamming operator class."),
        ("pg-hnsw", "ann_jaccard", "supported", "bit_jaccard_ops",
         "The pinned HNSW index example uses the binary Jaccard operator class."),
        ("pg-half-precision-indexing", "neighbor_query", "supported", "LIMIT 5",
         "The same example shows a bounded L2 ranking over the half-vector cast."),
        ("pg-iterative-index-scans", "neighbor_query", "supported", "WITH relaxed_results AS MATERIALIZED",
         "The pinned filtered example contains a distance order and limit in its inner candidate query."),
    ]
    for doc, req, label, anchor, evidence in pg_cases:
        if anchor not in docs[doc]["text"]:
            raise ValueError(f"Pinned evidence changed for {doc}")
        add(doc, req, label, evidence)
    return out


def main():
    original, docs, _ = inputs(True)
    existing = load("data/raw/learning_expanded_v1.json")
    known = {(doc, req) for row in existing["train"] for doc, j in row["judgments"].items()
             for req, c in j["cells"].items() if c["label"] == "unknown"}
    updates = [row for row in decisions(docs) if (row["document"], row["requirement"]) in known]
    write(DATA / "label_overrides.json", {"status": "Executable or pinned-source technical checks. Human review pending.",
                                          "decisions": updates})
    corrected, _ = technical_assets()
    write("data/raw/completion_corrected_v2.json", corrected)
    mined = load("experiments/qwen_milestone/mining-expanded-mining.json")["candidate_scores"]
    outcomes, queue = Counter(), defaultdict(list)
    before = {row["id"]: row for row in existing["train"]}
    old = {row["id"]: row for row in original["train"]}
    changes, added = [], []
    for case in corrected["train"]:
        sid = case["id"]
        prior = before[sid]
        for doc, judgment in case["judgments"].items():
            for req, cell in judgment["cells"].items():
                if cell != prior["judgments"][doc]["cells"][req]:
                    changes.append((sid, doc, req, cell["label"]))
        added.extend((sid, doc) for doc in set(case["positive_ids"]) - set(prior["positive_ids"]))
        if sid not in mined:
            continue
        scores = mined[sid]
        gold = old[sid]["positive_ids"]
        at = max(scores[d] for d in gold)
        for doc, score in scores.items():
            if doc in gold or score <= at:
                continue
            status = ("verified_positive" if doc in case["positive_ids"] else "verified_incompatible"
                      if case["judgments"][doc]["contradicted"] else "verified_partial" if verified_negative(case, doc)
                      else "unresolved")
            outcomes[status] += 1
            if status == "unresolved":
                for req, c in case["judgments"][doc]["cells"].items():
                    if c["label"] == "unknown":
                        queue[doc, req].append(sid)
    items = [{"document": doc, "source": docs[doc].get("source_url", docs[doc]["url"]),
              "requirement": corrected["requirements"][req], "affected_cases": sorted(sids),
              "representative_conversation": before[sorted(sids)[0]]["queries"][0],
              "review_focus": (
                  "Distinguish evidence in the candidate's named README section from capabilities covered elsewhere on the page."
                  if doc.startswith("pg-") else
                  "Decide whether assigning a file handle counts or the requirement demands passing input bytes directly."
                  if doc.startswith("cpython-subprocess") else
                  "Check whether selecting named arrays before sorting is permitted or the call must accept field names directly."
                  if doc.endswith("lexsort") else
                  "Check solver and multiclass scope for worker parallelism before assigning a verdict."
              )}
             for (doc, req), sids in sorted(queue.items(), key=lambda x: (-len(x[1]), x[0]))]
    write(DATA / "remaining_label_review.json", {"status": "Independent human judgments pending.",
                                                  "batches": [items[i:i+10] for i in range(0, len(items), 10)]})
    write(OUT / "label_audit.json", {"transition_count": len(changes), "changes": changes,
                                     "new_positive_pairs": sorted(added), "historical_flagged_outcomes": outcomes})
    print(len(updates), len(changes), dict(outcomes))


if __name__ == "__main__":
    main()
