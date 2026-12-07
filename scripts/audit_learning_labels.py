"""Apply verified source decisions to a new training version and queue unresolved cells."""

import json
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from scripts.build_corpus import fetch
from src.accuracy_train import inputs
from src.pilot import load, write

REDIS = "https://raw.githubusercontent.com/redis/redis/7.2.0/src/commands/"
PG_ORDER = "https://www.postgresql.org/docs/17/indexes-ordering.html"


def relabel(judgment, requirement, label, source, evidence):
    judgment["cells"][requirement] = {"label": label, "scopes": [], "source": source, "verification": evidence}
    cells = list(judgment["cells"].values())
    counts = Counter(cell["label"] for cell in cells)
    scopes = [set(cell["scopes"]) for cell in cells if cell["label"] == "supported" and cell.get("scopes")]
    joint_scopes = set.intersection(*scopes) if scopes else set()
    judgment.update(supported=counts["supported"], contradicted=counts["contradicted"],
                    joint=counts["supported"] == len(cells) and (not scopes or bool(joint_scopes)),
                    joint_scopes=sorted(joint_scopes))


def verified():
    from bs4 import BeautifulSoup

    def specification(doc):
        url = REDIS + doc.removeprefix("redis-") + ".json"
        raw, = json.loads(fetch(url)).values()
        return doc, url, raw

    result = {}
    names = ["xack", "xpending", "xread", "xreadgroup", "xrange", "xautoclaim", "xclaim", "xrevrange"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        specs = {doc: (url, row) for doc, url, row in pool.map(specification, ["redis-" + n for n in names])}

    def flatten(rows):
        for row in rows:
            yield row
            yield from flatten(row.get("arguments", []))

    for doc, (url, row) in specs.items():
        short = doc.removeprefix("redis-")
        arguments = list(flatten(row["arguments"]))
        tokens = {a.get("token", "").casefold() for a in arguments}
        names = {a["name"].casefold() for a in arguments}
        all_arguments = ", ".join(sorted((tokens | names) - {""}))
        checks = {
            "redis_block": "block" in tokens,
            "redis_ack": short == "xack",
            "redis_consumer_group": short == "xreadgroup",
            "redis_bounded_id": short in {"xrange", "xrevrange", "xpending"} and {"start", "end"} <= names,
            "redis_reverse": short == "xrevrange",
            "redis_pending": short in {"xpending", "xclaim", "xautoclaim", "xreadgroup"},
            "redis_claim": short in {"xclaim", "xautoclaim"},
        }
        # A command such as XACK takes a list of IDs but returns an aggregate count, not bounded entries.
        if short in {"xack", "xread", "xreadgroup", "xrange", "xrevrange", "xautoclaim", "xpending"}:
            checks["redis_count"] = "count" in tokens or short == "xpending" and "count" in names
        if short in {"xread", "xreadgroup"}:
            streams = next(a for a in arguments if a["name"] == "streams")
            repeats = {a["name"].casefold() for a in streams["arguments"] if a.get("multiple")}
            if not {"key", "id"} <= repeats:
                raise ValueError("Cannot verify repeated stream key and ID arguments")
            checks["redis_multiple_streams"] = True
        for requirement, supports in checks.items():
            result[doc, requirement] = ("supported" if supports else "contradicted", url,
                                        f"Redis 7.2.0 command contract. {row['summary']} Arguments: {all_arguments}.")

    if sys.version_info[:3] != (3, 11, 9):
        raise RuntimeError("Use CPython 3.11.9 for the subprocess checks")
    code = [sys.executable, "-c"]
    for name in ("call", "check_call"):
        fn = getattr(subprocess, name)
        try:
            fn([*code, "import time; time.sleep(.5)"], timeout=.1)
        except subprocess.TimeoutExpired:
            pass
        else:
            raise RuntimeError("Missing expected subprocess timeout")
        assert type(fn([*code, "pass"])) is int
        assert fn([*code, "import sys; sys.stderr.write('err'); sys.stdout.write('out')"],
                  stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL) == 0
        result[f"cpython-subprocess-apis:{name}", "python_timeout"] = (
            "supported", f"https://docs.python.org/3.11/library/subprocess.html#subprocess.{name}",
            "A subprocess exceeding the explicit timeout raised TimeoutExpired.")
        for req in ("python_completed", "python_stdout"):
            result[f"cpython-subprocess-apis:{name}", req] = (
                "contradicted", f"https://docs.python.org/3.11/library/subprocess.html#subprocess.{name}",
                "The pinned API returns an integer exit code. Redirected output is not returned by the call.")
    assert subprocess.call([*code, "raise SystemExit(3)"]) == 3
    result["cpython-subprocess-apis:call", "python_failure"] = (
        "contradicted", "https://docs.python.org/3.11/library/subprocess.html#subprocess.call",
        "The call returned exit code 3 without raising.")

    import numpy as np
    if np.__version__ != "2.4.6":
        raise RuntimeError("Use NumPy 2.4.6 for array behavior checks")
    array = np.array([3, 2, 1])
    assert array.sort() is None
    assert array.partition(1) is None
    original = np.array([3, 2, 1])
    separate = np.partition(original, 1)
    assert original.tolist() == [3, 2, 1] and not np.shares_memory(original, separate)
    for name in ("ndarray.sort", "ndarray.partition"):
        url = f"https://numpy.org/doc/2.4/reference/generated/numpy.{name}.html"
        for req in ("numpy_indices", "numpy_copy"):
            result[f"numpy-array-ordering:{name}", req] = ("contradicted", url, "The method changes the input and returns None.")
    for name in ("partition", "argpartition"):
        result[f"numpy-array-ordering:{name}", "numpy_in_place"] = (
            "contradicted", f"https://numpy.org/doc/2.4/reference/generated/numpy.{name}.html",
            "This free function returns a new result and leaves the input unchanged.")
    url = "https://numpy.org/doc/2.4/reference/generated/numpy.ndarray.sort.html"
    result["numpy-array-ordering:ndarray.sort", "numpy_kth"] = ("contradicted", url, "This method sorts the full axis and exposes no kth argument.")
    page = BeautifulSoup(fetch(PG_ORDER), "html.parser").get_text(" ", strip=True)
    if "only B-tree can produce sorted output" not in page:
        raise RuntimeError("PostgreSQL 17 ordering evidence changed")
    result["pg17-brin", "pg_sorted"] = ("contradicted", PG_ORDER, "Only B-tree indexes produce sorted output directly.")
    return result


def main():
    verified_cells = verified()
    data, docs, _ = inputs(True)
    mined = load("experiments/qwen_milestone/mining-expanded-mining.json")["candidate_scores"]
    transitions, outcomes = [], Counter()
    unresolved = defaultdict(list)
    for case in data["train"]:
        sid = case["id"]
        old = set(case["positive_ids"])
        scores = mined.get(sid, {})
        top = max((scores.get(doc, float("-inf")) for doc in old), default=float("inf"))
        flagged = {doc for doc, score in scores.items() if doc not in old and score > top}
        for doc, judgment in case["judgments"].items():
            for requirement, cell in judgment["cells"].items():
                decision = verified_cells.get((doc, requirement))
                if cell["label"] == "unknown" and decision:
                    relabel(judgment, requirement, *decision)
                    transitions.append({"case": sid, "document": doc, "requirement": requirement,
                                        "from": "unknown", "to": decision[0], "source": decision[1]})
            if doc not in flagged:
                continue
            unknown = [req for req, cell in judgment["cells"].items() if cell["label"] == "unknown"]
            outcome = ("promoted" if judgment["joint"] else "verified_incompatibility" if judgment["contradicted"]
                       else "unresolved" if unknown else "verified_partial")
            outcomes[outcome] += 1
            for req in unknown:
                unresolved[doc, req].append((scores[doc] - top, sid))
        case["positive_ids"] = [doc for doc in case["candidate_ids"] if case["judgments"][doc]["joint"]]
    items = []
    cases = {row["id"]: row for row in data["train"]}
    for (doc, req), examples in sorted(unresolved.items(), key=lambda kv: (-len(kv[1]), -max(kv[1])[0], kv[0])):
        sid = max(examples)[1]
        items.append({"id": f"{doc}:{req}", "conversation": cases[sid]["queries"][0],
                      "source_url": docs[doc].get("source_url", docs[doc]["url"]),
                      "requirement": data["requirements"][req], "affected_cases": len(examples)})
    write("data/raw/learning_corrected_v1.json", data)
    write("data/learning/blind_corrections.json", {"status": "Independent review pending.",
          "batches": [items[start:start+12] for start in range(0, len(items), 12)]})
    write("experiments/learning/label_corrections.json", {"version": "corrected-v1", "transitions": transitions,
          "outcomes": outcomes, "unresolved_unique_document_requirements": len(items)})


if __name__ == "__main__":
    main()
