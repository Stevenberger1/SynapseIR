"""Build behavior-verified alternatives to training on signature contracts."""

import inspect
import itertools
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from src.completion import DATA, OUT
from src.pilot import write


def main():
    import networkx as nx
    import numpy as np
    import pandas as pd
    import scipy
    from scipy import optimize

    if (sys.version_info[:3], nx.__version__, np.__version__, pd.__version__, scipy.__version__) != (
            (3, 11, 9), "3.6.1", "2.4.6", "3.0.3", "1.17.1"):
        raise ValueError("Behavior cases require the pinned environment")
    graph = nx.Graph()
    graph.add_weighted_edges_from([("s", "a", 1), ("a", "t", 1), ("s", "b", 1), ("b", "t", 1), ("s", "t", 3)])
    assert len(list(nx.all_shortest_paths(graph, "s", "t", weight="weight"))) == 2
    assert nx.shortest_path_length(graph, "s", "t", weight="weight") == 2
    assert nx.shortest_path(graph, "s", "t", weight="weight") in [["s", "a", "t"], ["s", "b", "t"]]
    values = np.array([9, 2, 7, 5])
    assert np.partition(values, 1)[1] == 5 and values.tolist() == [9, 2, 7, 5]
    assert values[np.argpartition(values, 1)[1]] == 5
    assert values[np.argsort(values)].tolist() == [2, 5, 7, 9]
    assert np.sort(values).tolist() == [2, 5, 7, 9]
    items = ["A", "B", "C", "D"]
    assert list(itertools.islice(iter(items), 1, None, 2)) == ["B", "D"]
    assert list(itertools.takewhile(lambda item: item < "C", iter(items))) == ["A", "B"]
    assert list(itertools.dropwhile(lambda item: item < "C", iter(items))) == ["C", "D"]
    assert re.findall(r"([A-Z]+):(\d+)", "X:3 Y:9") == [("X", "3"), ("Y", "9")]
    assert [m.span() for m in re.finditer(r"\d+", "X:3 Y:9")] == [(2, 3), (6, 7)]
    assert re.split(r"\s+", "a b c", maxsplit=1) == ["a", "b c"]
    frame = pd.DataFrame({"sku": [["a", "b"]], "qty": [[1, 2]]}, index=[11])
    assert frame.explode(["sku", "qty"]).index.tolist() == [11, 11]
    assert frame.melt(ignore_index=False).index.tolist() == [11, 11]
    assert isinstance(frame.stack(), pd.Series)
    x = np.arange(6, dtype=float)
    y = 1.6*x + np.array([.02, -.03, .1, 0., -.08, .02])
    coef, covariance = optimize.curve_fit(lambda x, a: a*x, x, y, p0=[1.], bounds=(.5, 2.))
    assert .5 < coef[0] < 2 and covariance.shape == (1, 1)
    bounded = optimize.least_squares(lambda a: a[0]*x-y, [1.], bounds=(.5, 2.), loss="soft_l1")
    assert bounded.success and "covariance" not in bounded
    assert len(optimize.leastsq(lambda a: a[0]*x-y, [1.], full_output=True)) == 5

    definitions = [
        ("weighted-tied-paths", "networkx-path-behavior", [nx.all_shortest_paths, nx.shortest_path, nx.shortest_path_length],
         "The edge weights represent elapsed time. Enumerate every tied shortest route between the two nodes.",
         "Enumerate weighted ties in the executable four-node graph."),
        ("weighted-distance", "networkx-path-behavior", [nx.shortest_path_length, nx.shortest_path, nx.all_shortest_paths],
         "Compare routes by edge cost. Return only the numeric shortest distance for one source and one target.",
         "The correct call returns the scalar total of 2."),
        ("partition-values", "numpy-order-behavior", [np.partition, np.argpartition, np.sort],
         "I need the data values around an order statistic. Put that element in its final position without fully sorting the result.",
         "Partition places the selected value at the kth position and leaves the input unchanged."),
        ("sort-permutation", "numpy-order-behavior", [np.argsort, np.sort, np.argpartition],
         "Sort by this one array. Return the full reordering permutation so I can apply it to a second array.",
         "Applying the returned indices yields an entirely sorted result."),
        ("lazy-stride", "iterator-behavior", [itertools.islice, itertools.takewhile, itertools.dropwhile],
         "Process a stream without turning it into a list first. Skip the first item and take every second item after it.",
         "The consumed iterator yields B and D."),
        ("lazy-until", "iterator-behavior", [itertools.takewhile, itertools.dropwhile, itertools.islice],
         "Read from a stream until a predicate first fails. Yield only the items strictly before that failure.",
         "The yielded prefix is A and B, stopping before C."),
        ("regex-offsets", "regex-behavior", [re.finditer, re.findall, re.split],
         "Find every nonoverlapping match and report the start and end offsets of each occurrence.",
         "The iterator exposes the two tested span pairs."),
        ("regex-first-delimiter", "regex-behavior", [re.split, re.findall, re.finditer],
         "Split at the first run of spaces. Preserve the remainder as one string, even if it also contains spaces.",
         "The direct bounded split returns a and b c."),
        ("list-zip", "pandas-shape-behavior", [pd.DataFrame.explode, pd.DataFrame.melt, pd.DataFrame.stack],
         "Unpack two equal-length list fields at the same time. Keep their items aligned and preserve the original row label.",
         "The paired columns expand and row index 11 is retained twice."),
        ("wide-column-labels", "pandas-shape-behavior", [pd.DataFrame.melt, pd.DataFrame.explode, pd.DataFrame.stack],
         "Turn named measurement columns into a variable-name column and a value column, with the old row index retained.",
         "The melted output retains the repeated index and its column-name field."),
        ("bounded-curve-covariance", "scipy-fit-behavior", [optimize.curve_fit, optimize.least_squares, optimize.leastsq],
         "Fit a curve with coefficient bounds and return a covariance estimate directly, without a second calculation.",
         "The tested curve fit returns bounded coefficients and a covariance matrix."),
        ("robust-residual-fit", "scipy-fit-behavior", [optimize.least_squares, optimize.leastsq, optimize.curve_fit],
         "Pass a residual-vector function directly, use a soft outlier-resistant loss and enforce coefficient bounds.",
         "The bounded residual fit succeeds with soft_l1."),
    ]
    records = []
    for ident, family, functions, request, evidence in definitions:
        ids = [fun.__name__ for fun in functions]
        records.append({"id": ident, "family": family, "query": f"Jo: We need one API in our implementation.\nMaya: {request}",
                        "ids": [f"behavior:{family}:{name}" for name in ids],
                        "texts": [f"{f.__qualname__}\n\n{inspect.getdoc(f)}"[:7000] for f in functions],
                        "source_ids": [f"{f.__module__}.{f.__qualname__}" for f in functions], "evidence": evidence})
    # Check a separate non-Python domain in a new repo under the temporary directory only.
    with tempfile.TemporaryDirectory(prefix="synapseir-git-probe-") as temporary:
        def git(*args):
            return subprocess.check_output(["git", "-C", temporary, *args], text=True, stderr=subprocess.PIPE)
        git("init", "-q")
        path = Path(temporary) / "fixture"
        path.write_text("first\n", encoding="utf8")
        git("add", "fixture")
        git("-c", "user.name=SynapseIR", "-c", "user.email=probe@example.invalid", "commit", "-qm", "fixture")
        path.write_text("index version\n", encoding="utf8")
        git("add", "fixture")
        path.write_text("worktree version\n", encoding="utf8")
        assert "+index version" in git("diff", "--cached")
        assert "+worktree version" in git("diff")
        assert "MM fixture" in git("status", "--short")
        cli = {"version": git("--version").strip(), "checks": ["separate staged patch", "separate unstaged patch",
               "simultaneous index and working-tree status"]}
    write("data/raw/completion_behavior.json", records)
    write(DATA / "behavior_contracts.json", {"status": "Executed on pinned runtime. No human labels implied.",
        "cases": [{k: v for k,v in row.items() if k != "texts"} for row in records], "non_python_probe": cli})
    write(OUT / "behavior_manifest.json", {"cases": len(records), "families": len({r["family"] for r in records}),
                                           "non_python_probe": cli})


if __name__ == "__main__":
    main()
