"""Build provisional, evidence-checked API-family scenarios from pinned local docstrings."""

import itertools
import hashlib
import inspect
import subprocess
import sys
from collections import Counter

from src.milestone import template
from src.pilot import BM25, annotation, load, write
from src.qwen_dataset import DATASET, strengths

OUT = "data/raw/scaling_dataset.json"
SOURCES = "data/raw/scaling_source_documents.json"

ARRAY = {
    "axis": ("Choose the array axis to order.", {
        "sort": "Axis along which to sort.", "argsort": "Axis along which to sort.",
        "partition": "Axis along which to sort.", "argpartition": "Axis along which to sort.",
        "lexsort": "Axis to be indirectly sorted.", "ndarray.sort": "Axis along which to sort.",
        "ndarray.partition": "Axis along which to sort.", "ndarray.argsort": "a.argsort(axis=-1",
        "ndarray.argpartition": "a.argpartition(kth, axis=-1",
    }),
    "stable": ("Keep the relative order of elements that compare equal.", {
        "sort": "the relative order of ``a`` values which compare as equal.",
        "argsort": "the relative order of ``a`` values which compare as equal.",
        "lexsort": "Perform an indirect stable sort using a sequence of keys.",
        "ndarray.sort": "the relative order of ``a`` values which compare as equal.",
    }),
    "fields": ("Specify the precedence of named fields in a structured array.", {
        name: "order : str or list of str, optional" for name in
        ("sort", "argsort", "partition", "argpartition", "ndarray.sort", "ndarray.partition")
    }),
    "indices": ("Return indices for use when accessing associated arrays.", {
        "argsort": "Returns the indices that would sort an array.",
        "argpartition": "Array of indices that partition `a` along the specified axis.",
        "lexsort": "Array of indices that sort the keys along the specified axis.",
        "ndarray.argsort": "Returns the indices that would sort this array.",
        "ndarray.argpartition": "Returns the indices that would partition this array.",
    }),
    "kth": ("Put designated order statistics in their final positions without fully sorting every partition.", {
        name: "kth : int or sequence of ints" for name in ("partition", "argpartition", "ndarray.partition")
    } | {"ndarray.argpartition": "a.argpartition(kth, axis=-1"}),
    "in_place": ("Rearrange the existing array in place.", {
        "ndarray.sort": "Sort an array in-place.", "ndarray.partition": ">>> a.partition(3)\n>>> a",
    }),
    "copy": ("Return a rearranged copy of the array values.", {
        "sort": "Return a sorted copy of an array.", "partition": "Return a partitioned copy of an array.",
    }),
}

PROCESS = {
    "timeout": ("Set a time limit for waiting for the process.", {
        "run": "If timeout is given, and the process takes too long", "call": "timeout, then return the returncode attribute.",
        "check_output": "def check_output(*popenargs, timeout=None, **kwargs):",
    }),
    "stdin": ("Supply the child's standard input directly with the call.", {
        "run": 'There is an optional argument "input"', "check_output": 'There is an additional optional argument, "input"',
    }),
    "failure": ("Raise a CalledProcessError on a nonzero exit.", {
        "run": "If check is True and the exit code was non-zero", "check_call": "raise CalledProcessError.",
        "check_output": "If the exit code was non-zero it raises a CalledProcessError.",
    }),
    "stdout": ("Read the completed child's standard output as returned data.", {
        "run": "The returned instance will have attributes args, returncode, stdout and stderr.",
        "check_output": "Run command with arguments and return its output.",
    }),
    "separate_errors": ("Return standard error separately from standard output.", {
        "run": "Pass stdout=PIPE and/or stderr=PIPE in order to capture them",
    }),
    "completed": ("Return a process result object with the exit status and original arguments.", {
        "run": "The returned instance will have attributes args, returncode, stdout and stderr.",
    }),
}


def groups():
    import numpy as np
    if np.__version__ != "2.4.6" or sys.version_info[:3] != (3, 11, 9):
        raise RuntimeError("Reproduce the source profile with NumPy 2.4.6 and CPython 3.11.9")
    docs = {name: getattr(np.ndarray, name[8:]) if name.startswith("ndarray.") else getattr(np, name)
            for name in {name for _, cells in ARRAY.values() for name in cells} | {"sort_complex"}}
    proc = {name: getattr(subprocess, name) for name in ("run", "call", "check_output", "check_call")}
    yield ("numpy", "numpy-array-ordering", "2.4.6", "We need to arrange NumPy array data for downstream processing.",
           ARRAY, docs, "https://numpy.org/doc/2.4/reference/generated/numpy.{}.html")
    yield ("python", "cpython-subprocess-apis", "3.11.9", "We need a Python API to run a local tool and wait for completion.",
           PROCESS, proc, "https://docs.python.org/3.11/library/subprocess.html#subprocess.{}")


def build():
    dataset = load(DATASET / "judged_cases.json")
    source_docs, scenarios, counts = [], [], Counter()
    for domain, family, version, topic, profile, functions, urls in groups():
        docs = {}
        for name, fn in sorted(functions.items()):
            text = inspect.getdoc(fn)
            if domain == "python":
                text += "\n\n" + inspect.getsource(fn)
            doc = {"id": f"{family}:{name}", "domain": domain, "family": family, "version": version,
                   "title": name, "url": urls.format(name), "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}
            docs[doc["id"]] = doc
        source_docs.extend(docs.values())
        descriptions = {f"{domain}_{key}": value[0] for key, value in profile.items()}
        coverage = {f"{domain}_{key}": {f"{family}:{name}": anchor for name, anchor in value[1].items()}
                    for key, value in profile.items()}
        dataset["requirements"].update(descriptions)
        bm25 = BM25({d: row["title"] + "\n" + row["text"] for d, row in docs.items()})
        for width in (2, 3):
            for keys in itertools.combinations(descriptions, width):
                labels = {d: {**annotation(keys, doc, coverage), "same_domain": True} for d, doc in docs.items()}
                positive, masks = strengths(labels)
                if not positive or len(masks) < 2:
                    continue
                sid = family + ":" + "+".join(keys)
                queries = [template(topic, keys, descriptions, sid + str(i), bool(i)) for i in range(2)]
                scenarios.append({"id": sid, "domain": domain, "topic": topic, "requirements": list(keys),
                    "generation": "candidate_set_first", "positive_ids": sorted(positive), "candidate_ids": list(docs),
                    "judgments": labels, "queries": queries, "baseline_scores": bm25.score(queries[0])})
                counts[domain] += 1
    dataset["train"].extend(scenarios)
    write(OUT, dataset)
    write(SOURCES, source_docs)
    admitted = {d for row in scenarios for d in row["candidate_ids"]}
    write("experiments/scaling/training_expansion.json", {"new_scenarios": counts, "total_cases": len(dataset["train"]),
          "new_candidate_documents": len(admitted), "documents": [
              {k: v for k, v in d.items() if k != "text"} for d in source_docs if d["id"] in admitted],
          "label_status": "Provisional API-level source profiles; unresolved cells are unknown."})
    write("data/scaling/blind_api_review.json", {"cases": [{"id": c["id"], "conversation": c["queries"][0],
        "requirements": [dataset["requirements"][key] for key in c["requirements"]],
        "candidate_urls": sorted(d["url"] for d in source_docs if d["id"] in c["candidate_ids"])} for c in scenarios]})
    public_cases = []
    for case in scenarios:
        judgments = {d: {**row, "cells": {key: {
            **{k: v for k, v in cell.items() if k != "evidence"},
            **({"source_offsets": [cell["evidence"]["start"], cell["evidence"]["end"]]} if "evidence" in cell else {}),
        } for key, cell in row["cells"].items()}} for d, row in case["judgments"].items()}
        public_cases.append({**case, "judgments": judgments})
    write("data/scaling/api_judgments.json", {"cases": public_cases,
          "requirements": {k: v for k, v in dataset["requirements"].items() if k.startswith(("numpy_", "python_"))},
          "status": "Provisional source-profile labels. Offsets refer to reproducible docstrings and source code."})


if __name__ == "__main__":
    build()
