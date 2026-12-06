"""Fetch pinned official Kubernetes documentation and a scikit-learn reference."""

import ast
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor

from scripts.build_corpus import REVISIONS, fetch
from src.pilot import write

KUBE_REVISION = "8817d358864b70a9710c5ad34f78df6a239be33d"
WORKLOADS = ("deployment", "replicaset", "statefulset", "daemonset", "job", "cron-jobs")
TITLES = ("Deployment", "ReplicaSet", "StatefulSet", "DaemonSet", "Job", "CronJob")


def workload(pair):
    slug, title = pair
    path = f"content/en/docs/concepts/workloads/controllers/{slug}.md"
    original = fetch(f"https://raw.githubusercontent.com/kubernetes/website/{KUBE_REVISION}/{path}")
    text = re.sub(r"\A---\r?\n.*?\r?\n---\r?\n", "", original, count=1, flags=re.S).strip()
    return {"id": f"kube-{slug}", "title": title, "domain": "kubernetes", "family": "kubernetes-workloads",
            "revision": KUBE_REVISION, "version": "1.35", "license": "CC-BY-4.0",
            "url": f"https://v1-35.docs.kubernetes.io/docs/concepts/workloads/controllers/{slug}/",
            "source_url": f"https://github.com/kubernetes/website/blob/{KUBE_REVISION}/{path}", "text": text}


def bagging():
    revision = REVISIONS["scikit_learn"]
    path = "sklearn/ensemble/_bagging.py"
    root = f"https://raw.githubusercontent.com/scikit-learn/scikit-learn/{revision}"
    source = ast.parse(fetch(f"{root}/{path}"))
    node = next(item for item in source.body if isinstance(item, ast.ClassDef) and item.name == "BaggingClassifier")
    return {"id": node.name, "title": node.name, "domain": "ml", "family": f"sklearn/{path}",
            "revision": revision, "version": "1.7.2", "license": "BSD-3-Clause",
            "url": f"https://github.com/scikit-learn/scikit-learn/blob/{revision}/{path}#L{node.lineno}",
            "text": ast.get_docstring(node)}


def main():
    with ThreadPoolExecutor(max_workers=6) as executor:
        docs = list(executor.map(workload, zip(WORKLOADS, TITLES)))
    docs.append(bagging())
    for doc in docs:
        doc["sha256"] = hashlib.sha256(doc["text"].encode()).hexdigest()
    write("data/milestone/source_documents.json", docs)
    print(f"Acquired {len(docs)} pinned documentation records.")


if __name__ == "__main__":
    main()
