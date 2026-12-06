"""Expand supervision with versioned API families and a held-out SQLite challenge."""

import concurrent.futures as futures
import hashlib
import html
import inspect
import itertools
import re
import sqlite3

from scripts.build_corpus import fetch
from src.milestone import template
from src.optimization_data import OUT
from src.pilot import BM25, annotation, evidence_span, load, write
from src.qwen_dataset import strengths


def profiles():
    import numpy as np
    if np.__version__ != "2.4.6":
        raise RuntimeError("The source profiles were checked against NumPy 2.4.6")
    doc = "https://numpy.org/doc/2.4/reference/generated/numpy.{}.html"
    join = ("stack", "concatenate", "vstack", "hstack", "dstack", "column_stack", "block", "append")
    yield "numpy", "numpy-join", "2.4.6", "We need to join arrays in a NumPy preprocessing pipeline.", doc, {
        n: inspect.getdoc(getattr(np, n)) for n in join
    }, {
        "new_axis": ("Create a new dimension for the inputs.", {"stack": "Join a sequence of arrays along a new axis."}),
        "existing_axis": ("Join along an existing axis.", {"concatenate": "Join a sequence of arrays along an existing axis."}),
        "out": ("Write into a preallocated result array.",
                {n: ["supported", "out : ndarray, optional", "buffer"] for n in ("stack", "concatenate")}),
        "dtype": ("Set the result dtype in the call.",
                  {n: ["supported", "dtype : str or dtype", "typed"] for n in ("stack", "concatenate", "vstack", "hstack")}),
        "casting": ("Specify the input casting rule.",
                    {n: "casting :" for n in ("stack", "concatenate", "vstack", "hstack")}),
        "flatten": ("Flatten the inputs before joining when no axis is given.",
                    {"concatenate": "arrays are flattened before use.", "append": "both `arr` and `values` are flattened before use."}),
        "rows": ("Join input arrays row-wise.", {"vstack": "Stack arrays in sequence vertically (row wise)."}),
        "columns": ("Turn one-dimensional input arrays into columns of the result.",
                    {"column_stack": "Stack 1-D arrays as columns into a 2-D array."}),
    }
    split = ("split", "array_split", "hsplit", "vsplit", "dsplit", "unstack", "take", "compress")
    yield "numpy", "numpy-split", "2.4.6", "We need to split or select slices from a NumPy array.", doc, {
        n: inspect.getdoc(getattr(np, n)) for n in split
    }, {
        "axis": ("Choose the axis to operate along.", {n: "axis : int" for n in ("split", "take", "compress", "unstack")}),
        "split": ("Return the result as multiple subarrays.",
                  {n: "Split an array into multiple sub-arrays" for n in ("split", "array_split")} |
                  {n: "Split an array into multiple sub-arrays" for n in ("hsplit", "vsplit")} |
                  {"dsplit": "Split array"}),
        "views": ("Return views into the original array.", {"split": "as views into `ary`."}),
        "unequal": ("Accept a section count that does not divide the length evenly.",
                    {"array_split": "an integer that does *not* equally"}),
        "flat": ("Allow operating on a flattened input.",
                 {"take": "By default, the flattened", "compress": "flattened array."}),
        "out": ("Allow a prepared output array.", {n: "out : ndarray" for n in ("take", "compress")}),
        "rows": ("Split along rows.", {"vsplit": "Split an array into multiple sub-arrays vertically"}),
    }
    functions = {"wait": futures.wait, "as_completed": futures.as_completed, "Executor.map": futures.Executor.map,
                 "Executor.shutdown": futures.Executor.shutdown, "Future.result": futures.Future.result,
                 "Future.exception": futures.Future.exception, "Future.cancel": futures.Future.cancel}
    url = "https://docs.python.org/3.11/library/concurrent.futures.html#concurrent.futures.{}"
    yield "python", "python-future-control", "3.11", "We need to handle concurrent jobs in a Python batch worker.", url, {
            n: inspect.getdoc(f) for n,f in functions.items()
        }, {
            "timeout": ("Set how long to wait for a result.",
                        {n: "timeout:" for n in ("wait","as_completed","Executor.map","Future.result","Future.exception")}),
            "many": ("Work with a collection of existing futures.",
                     {n: "The sequence of Futures" for n in ("wait","as_completed")}),
            "finished_order": ("Yield items as their futures finish.",
                               {"as_completed": "yields each as it completes."}),
            "cancel": ("Cancel pending work.",
                       {"Future.cancel": "Cancel the future if possible.", "Executor.shutdown": "cancel_futures:"}),
            "result": ("Return a completed call's value.", {"Future.result": "Return the result of the call"}),
            "exception": ("Return the exception object instead of just waiting for completion.",
                          {"Future.exception": "Return the exception raised by the call"}),
        }


def sqlite_challenge():
    raw = fetch("https://www.sqlite.org/json1.html")
    headings = list(re.finditer(r'<h2 id="([^"]+)">.*?</h2>', raw, flags=re.S))
    names = ("json_extract", "jsonb_extract", "json_array_length", "json_type", "json_valid", "json_remove", "json_quote")
    docs = {}
    for name in names:
        anchor = f"the_{name}_function"
        i = next(i for i,m in enumerate(headings) if m[1] == anchor)
        body = raw[headings[i].end():headings[i+1].start()]
        text = " ".join(html.unescape(re.sub("<[^>]+>", " ", body)).split())
        docs[name] = {"id": name, "url": f"https://www.sqlite.org/json1.html#{anchor}", "title": name,
                      "family": "sqlite-json-functions", "text": text}
    connection = sqlite3.connect(":memory:")
    probes = [("select json_extract(?, '$.n')", '{"n":3}', 3),
              ("select json_array_length(?, '$.n')", '{"n":[3,4]}', 2),
              ("select json_type(?, '$.n')", '{"n":[3,4]}', "array"),
              ("select json_valid(?)", "not-json", 0),
              ("select json_remove(?, '$.n')", '{"n":3}', "{}"),
              ("select json_quote(?)", "test", '"test"')]
    for sql, value, expected in probes:
        assert connection.execute(sql, (value,)).fetchone()[0] == expected
    tasks = [
        ("read-scalar", "Dana: The payload has a JSON number at a path.\nNoa: We need the actual SQL integer so we can compare it to a numeric limit, not the property's type name.", ["json_extract", "jsonb_extract"]),
        ("old-scalar", "Dana: Our deployed SQLite is 3.40 and we cannot upgrade this month.\nNoa: Read a JSON integer at a path as an SQL integer. A newer JSONB-only function won't ship.", ["json_extract"]),
        ("count-array", "Lee: One property contains an array of bookings.\nJo: We need only the array's length at that path, without flattening it into rows.", ["json_array_length"]),
        ("check-type", "Dana: Our path might end in an array or a number.\nNoa: Return the name of the JSON value's type. We don't need the value itself.", ["json_type"]),
        ("validate", "Lee: Half the inputs are plain strings that might not be valid JSON.\nJo: I just want a yes-or-no indicator for well-formed JSON.", ["json_valid"]),
        ("remove", "Ari: Find the field at a supplied JSON path.\nLee: I originally wanted the value, but now I need the whole JSON object back with that field removed.", ["json_remove"]),
        ("quote", "Dana: Our input is ordinary SQL text.\nAmir: Turn it into a JSON string literal, with quotes and escapes.", ["json_quote"]),
        ("impossible", "Lee: For one fixed document and path, this one scalar expression must return both the numeric field as an SQL integer and the name of its type as SQL text.\nDana: The integration accepts only one scalar result, with no wrapping or second column.", []),
    ]
    cases = [{"id": sid, "queries": [q], "candidate_ids": list(docs), "positive_ids": good}
             for sid,q,good in tasks]
    write("data/raw/optimization_sqlite_docs.json", list(docs.values()))
    write("data/optimization/sqlite_challenge.json", {"cases": cases, "sqlite_runtime": sqlite3.sqlite_version,
          "source_fingerprint": hashlib.sha256(raw.encode()).hexdigest(), "notes": "Source-backed challenge; independent review pending."})


def generation_probes():
    import numpy as np
    a, b = np.array([1, 2]), np.array([3, 4])
    real = [
        {"id": "so-columns", "source": "https://stackoverflow.com/questions/42909716",
         "queries": ["Dana: I have two equally long NumPy vectors.\nLee: Use one vector per output column. The rows should pair up by their positions."],
         "candidate_ids": ["numpy-join:" + n for n in ("column_stack", "stack", "concatenate", "hstack", "vstack")],
         "positive_ids": ["numpy-join:column_stack", "numpy-join:stack"]},
        {"id": "so-extra-axis", "source": "https://stackoverflow.com/questions/43673093",
         "queries": ["Lee: Each API response is already represented by an array of the same shape.\nDana: Build one result with a separate dimension for the response number. We need to choose where that dimension appears."],
         "candidate_ids": ["numpy-join:" + n for n in ("stack", "concatenate", "vstack", "hstack", "dstack")],
         "positive_ids": ["numpy-join:stack"]},
    ]
    assert np.array_equal(np.column_stack((a,b)), np.stack((a,b), axis=1))
    assert np.concatenate((a,b)).ndim == 1 and np.stack((a,b), axis=1).ndim == 2
    artificial = {
        "probe-axis-added": {"title": "Joining equal-sized inputs", "text":
            "Given two arrays of the same shape, the operation creates a new axis whose position the caller chooses."},
        "probe-axis-reused": {"title": "Joining equal-sized inputs", "text":
            "Given two arrays of the same shape, the operation joins along an existing axis whose position the caller chooses."},
    }
    ids = list(artificial)
    controls = [{"id": f"controlled-{i}", "queries": [query], "candidate_ids": ids, "positive_ids": [pos]}
                for i,(query,pos) in enumerate((
                    ("Group arrays along a new dimension at a chosen position.", ids[0]),
                    ("Group arrays along a dimension that already exists at a chosen position.", ids[1]),
                    ("Add a dimension to group the arrays. The caller specifies its position.", ids[0]),
                ))]
    write("data/optimization/generation_probes.json", {"real_question_prototypes": real,
          "artificial_documents": artificial, "artificial_controls": controls,
          "scope": "Prototype factual paraphrases and artificial documents for diagnostics only. Their families also appear in the training survey."})


def procis_probes():
    wiki = load("data/raw/procis_milestone.json")["wikipedia"]
    topics = [
        (("approval voting", "single transferable vote", "tactical voting"),
         ("single-winner electoral system", "proportional representation through ranked voting"),
         "Amir: We need an electoral system described in a reference article.\nDana: The procedure should use ballots and a definite method for allocating seats.",
         ("Choose exactly one winner while allowing a voter to support several people.",
          "Choose representatives for a multi-seat district proportionally using ranked ballots.")),
        (("standard deviation", "algorithms for calculating variance", "arithmetic mean", "statistics"),
         ("variation or dispersion of a set of data values", "numerical instability as well as to arithmetic overflow"),
         "Dana: We are checking a Wikipedia reference for our statistics application.\nLee: Our data has a lot of variation and we need a clear distinction between the candidate articles.",
         ("Define the dispersion measure where a low value indicates that observations cluster around the mean.",
          "Explain why a method for computing dispersion can have numerical error and arithmetic overflow at large values.")),
        (("ada (programming language)", "java (programming language)", "logo (programming language)", "python (programming language)"),
         ("design-by-contract", "as few implementation dependencies as possible"),
         "Dana: We need a programming language reference for a comparative technical discussion.\nLee: Consider languages that can support an object-oriented program.",
         ("The deciding criterion is support for contracts as part of the language together with synchronous task communication.",
          "The deciding criterion is an explicit aim to reduce implementation dependencies and let application code run across platforms.")),
    ]
    cases = []
    for i, (ids, anchors, common, decisions) in enumerate(topics):
        for j, (doc, anchor, decision) in enumerate(zip(ids[:2], anchors, decisions, strict=True)):
            evidence_span(wiki[doc], anchor)
            cases.append({"id": f"wiki-flip-{i}-{j}", "queries": [common + "\nNoa: " + decision],
                          "candidate_ids": ["wiki:" + d for d in ids], "positive_ids": ["wiki:" + doc]})
        if i == 0:
            cases.append({"id": f"wiki-combined-{i}",
                          "queries": [common + "\nNoa: " + decisions[0] + " " + decisions[1] +
                                      " Both constraints must be shown in the same article."],
                          "candidate_ids": ["wiki:" + d for d in ids], "positive_ids": []})
    docs = {f"wiki:{title}": {"title": title, "text": wiki[title]} for ids,_,_,_ in topics for title in ids}
    write("data/raw/optimization_wikipedia_docs.json", docs)
    write("data/optimization/wikipedia_challenge.json", {"cases": cases,
          "scope": "Paired Wikipedia requirement changes and combined constraints. Source verified positive anchors; no-answer provisional within the listed pool."})


def main():
    dataset = load("data/raw/scaling_dataset.json")
    new, added_docs, total = [], [], 0
    generation = {}
    for domain, family, version, topic, url, sources, profile in profiles():
        docs = {n: {"id": f"{family}:{n}", "family": family, "domain": domain,
                   "url": url.format(n), "title": n, "version": version, "text": text}
                for n,text in sources.items()}
        descriptions = {f"{family}:{k}": detail[0] for k,detail in profile.items()}
        coverage = {f"{family}:{k}": {docs[n]["id"]: anchor for n,anchor in detail[1].items()}
                    for k,detail in profile.items()}
        dataset["requirements"].update(descriptions)
        index = BM25({d["id"]: d["title"] + "\n" + d["text"] for d in docs.values()})
        count = 0
        for width in (2,3):
            for keys in itertools.combinations(descriptions, width):
                total += 1
                labels = {d["id"]: annotation(keys, d, coverage) for d in docs.values()}
                good, masks = strengths(labels)
                if not good or len(masks) < 2:
                    continue
                sid = "+".join(keys)
                queries = [template(topic, keys, descriptions, sid+str(i), bool(i)) for i in range(2)]
                new.append({"id": sid, "domain": domain, "topic": topic, "requirements": list(keys),
                            "queries": queries, "candidate_ids": list(labels), "positive_ids": good,
                            "judgments": labels, "baseline_scores": index.score(queries[0]),
                            "generation": "candidate_set_first"})
                count += 1
        added_docs.extend(docs.values())
        generation[family] = count
    dataset["train"].extend(new)
    write("data/raw/optimization_dataset.json", dataset)
    write("data/raw/optimization_source_documents.json", added_docs)
    write(f"{OUT}/expansion.json", {"new_scenarios": generation, "new_candidates": len(added_docs),
          "scenarios_total": len(dataset["train"]), "examined": total,
          "sources": [{k:v for k,v in d.items() if k != "text"} for d in added_docs]})
    write("data/optimization/blind_expanded_review.json", {"cases": [
          {"id": c["id"], "queries": c["queries"], "candidate_ids": c["candidate_ids"]} for c in new]})
    sqlite_challenge()
    generation_probes()
    procis_probes()


if __name__ == "__main__":
    main()
