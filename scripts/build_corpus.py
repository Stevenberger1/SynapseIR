"""Acquire a small version-pinned corpus from upstream source documentation."""

import ast
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REVISIONS = json.loads((ROOT / "configs/sources.json").read_text())
CLASSES = {
    "ensemble/_forest.py": ["RandomForestClassifier", "ExtraTreesClassifier", "RandomForestRegressor"],
    "ensemble/_gb.py": ["GradientBoostingClassifier"],
    "tree/_classes.py": ["DecisionTreeClassifier", "ExtraTreeClassifier"],
    "linear_model/_logistic.py": ["LogisticRegression"],
    "naive_bayes.py": ["GaussianNB", "MultinomialNB"],
    "neighbors/_classification.py": ["KNeighborsClassifier"],
    "svm/_classes.py": ["SVC", "LinearSVC"],
}
PG_SECTIONS = (
    "Querying", "HNSW", "IVFFlat", "Filtering", "Iterative Index Scans",
    "Half-Precision Vectors", "Binary Vectors", "Sparse Vectors",
    "Hybrid Search", "Indexing Subvectors", "Half-Precision Indexing", "Binary Quantization",
)


def fetch(url):
    with urlopen(url, timeout=25) as response:
        return response.read().decode("utf-8")


def sklearn_records():
    repo = "scikit-learn/scikit-learn"
    revision = REVISIONS["scikit_learn"]
    for path, titles in CLASSES.items():
        source_path = f"sklearn/{path}"
        source = fetch(f"https://raw.githubusercontent.com/{repo}/{revision}/{source_path}")
        classes = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.ClassDef)}
        for title in titles:
            node = classes[title]
            yield {
                "id": title, "title": title, "domain": "ml", "family": repo,
                "url": f"https://github.com/{repo}/blob/{revision}/{source_path}#L{node.lineno}",
                "revision": revision, "version": "1.7.2", "license": "BSD-3-Clause",
                "text": ast.get_docstring(node),
            }


def pgvector_records():
    repo = "pgvector/pgvector"
    revision = REVISIONS["pgvector"]
    source = fetch(f"https://raw.githubusercontent.com/{repo}/{revision}/README.md")
    headings = list(re.finditer(r"^(#{2,3}) (.+)$", source, re.M))
    seen = set()
    for i, heading in enumerate(headings):
        title = heading[2]
        if title not in PG_SECTIONS or title in seen:
            continue
        seen.add(title)
        # Immediate section text. Child headings have their own scopes.
        end = headings[i + 1].start() if i + 1 < len(headings) else len(source)
        slug = title.lower().replace(" ", "-")
        yield {
            "id": f"pg-{slug}", "title": title, "domain": "vector", "family": repo,
            "url": f"https://github.com/{repo}/blob/{revision}/README.md#{slug}",
            "revision": revision, "version": "0.8.2", "license": "PostgreSQL",
            "text": source[heading.end():end].strip(),
        }


def main():
    records = [*sklearn_records(), *pgvector_records()]
    for record in records:
        record["sha256"] = hashlib.sha256(record["text"].encode()).hexdigest()
    output = ROOT / "data/processed/documents.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} source documents to {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
