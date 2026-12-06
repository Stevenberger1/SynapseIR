"""Acquire complete pinned documentation families to supplement the broad index."""

import ast
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor

from scripts.acquire_workloads import KUBE_REVISION
from scripts.build_corpus import REVISIONS, fetch
from src.evidence_context import coherent_passages
from src.pilot import ROOT, write


def files(repository, revision, folder, suffix, recursive=False):
    url = f"https://api.github.com/repos/{repository}/contents/{folder}?ref={revision}"
    for entry in json.loads(fetch(url)):
        path = entry["path"]
        if entry["type"] == "file" and path.endswith(suffix):
            yield path
        elif entry["type"] == "dir" and recursive:
            yield from files(repository, revision, path, suffix, True)


def kubernetes(path):
    repo = "kubernetes/website"
    raw = fetch(f"https://raw.githubusercontent.com/{repo}/{KUBE_REVISION}/{path}")
    title = re.search(r"(?m)^title:\s*(.+)$", raw)
    slug = path.removeprefix("content/en").removesuffix(".md").removesuffix("/_index")
    return [{"source": "kubernetes", "revision": KUBE_REVISION, "version": "1.35",
             "title": title[1].strip('"\'') if title else slug.rsplit("/", 1)[-1],
             "url": "https://v1-35.docs.kubernetes.io" + slug + "/",
             "text": re.sub(r"\A---\r?\n.*?\r?\n---\r?\n", "", raw, count=1, flags=re.S).strip()}]


def scikit(path):
    repo = "scikit-learn/scikit-learn"
    revision = REVISIONS["scikit_learn"]
    tree = ast.parse(fetch(f"https://raw.githubusercontent.com/{repo}/{revision}/{path}"))
    return [{"source": "scikit_learn", "revision": revision, "version": "1.7.2", "title": node.name,
             "url": f"https://github.com/{repo}/blob/{revision}/{path}#L{node.lineno}", "text": text}
            for node in tree.body if isinstance(node, ast.ClassDef) and not node.name.startswith(("Base", "_"))
            and (text := ast.get_docstring(node)) and len(text.split()) >= 40]


def main():
    # The acquisition rules enumerate chapters and module trees without reading query judgments.
    kube_paths = sorted(files("kubernetes/website", KUBE_REVISION, "content/en/docs/concepts/workloads", ".md", True))
    sklearn_paths = [p for family in ("ensemble", "neural_network") for p in
                     files("scikit-learn/scikit-learn", REVISIONS["scikit_learn"], f"sklearn/{family}", ".py")]
    sklearn_paths.extend(files("scikit-learn/scikit-learn", REVISIONS["scikit_learn"],
                               "sklearn/ensemble/_hist_gradient_boosting", ".py"))
    with ThreadPoolExecutor(max_workers=8) as workers:
        documents = [doc for batch in workers.map(kubernetes, kube_paths) for doc in batch]
        documents.extend(doc for batch in workers.map(scikit, sorted(sklearn_paths)) for doc in batch)
    p = ROOT / "data/raw/official_supplement_sections.jsonl"
    count = 0
    with p.open("w", encoding="utf-8", newline="\n") as stream:
        for doc in documents:
            digest = hashlib.sha256(doc["url"].encode()).hexdigest()[:16]
            sections = coherent_passages(doc["text"], limit=1100)
            for i, text in enumerate(sections):
                if not text.strip():
                    continue
                row = {**doc, "id": f"official-{digest}:{i}", "text": text}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    with p.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    write("experiments/scaling/official_source_manifest.json",
          {"source_parents": len(documents), "sections": count, "sections_sha256": checksum,
           "families": ["Kubernetes workload chapter", "scikit-learn ensemble and neural_network module trees"],
           "sources": [{k: v for k, v in d.items() if k != "text"} for d in documents]})
    print(f"Acquired {len(documents)} official source parents and {count} sections.")


if __name__ == "__main__":
    main()
