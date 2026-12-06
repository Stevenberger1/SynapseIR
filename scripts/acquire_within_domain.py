"""Acquire unseen scikit-learn API families for a same-domain development set."""

import ast
import hashlib

from concurrent.futures import ThreadPoolExecutor
from scripts.build_corpus import REVISIONS, fetch
from src.pilot import write

FAMILIES = {
    "ensemble/_weight_boosting.py": ("AdaBoostClassifier", "AdaBoostRegressor"),
    "ensemble/_hist_gradient_boosting/gradient_boosting.py": (
        "HistGradientBoostingClassifier", "HistGradientBoostingRegressor",
    ),
    "neural_network/_multilayer_perceptron.py": ("MLPClassifier", "MLPRegressor"),
}


def source_docs(path):
    revision = REVISIONS["scikit_learn"]
    repo = "scikit-learn/scikit-learn"
    raw = fetch(f"https://raw.githubusercontent.com/{repo}/{revision}/sklearn/{path}")
    classes = {node.name: node for node in ast.parse(raw).body if isinstance(node, ast.ClassDef)}
    rows = []
    for name in FAMILIES[path]:
        cls = classes[name]
        text = ast.get_docstring(cls)
        rows.append({"id": name, "title": name, "domain": "ml", "family": path, "revision": revision,
                     "version": "1.7.2", "license": "BSD-3-Clause",
                     "url": f"https://github.com/{repo}/blob/{revision}/sklearn/{path}#L{cls.lineno}",
                     "sha256": hashlib.sha256(text.encode()).hexdigest(), "text": text})
    return rows


def main():
    with ThreadPoolExecutor(max_workers=len(FAMILIES)) as executor:
        docs = [row for group in executor.map(source_docs, FAMILIES) for row in group]
    write("data/next_milestone/within_domain_docs.json", docs)


if __name__ == "__main__":
    main()
