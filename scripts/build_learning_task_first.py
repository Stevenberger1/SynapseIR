"""Build a small behavioral supervision supplement from public problems and proposals."""

import warnings

from src.pilot import load, write


def main():
    import numpy as np
    import pandas as pd
    import scipy
    import sklearn
    from scipy import optimize, sparse
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.svm import LinearSVC

    if (pd.__version__, scipy.__version__, sklearn.__version__) != ("3.0.3", "1.17.1", "1.9.0"):
        raise RuntimeError("Use the pinned versions recorded in the source references")

    frame = pd.DataFrame({"sku": [["green", "red"]], "price": [[2, 4]]}, index=[57])
    expanded = frame.explode(["sku", "price"])
    assert expanded.index.tolist() == [57, 57]
    assert expanded[["sku", "price"]].to_records(index=False).tolist() == [("green", 2), ("red", 4)]
    try:
        frame.assign(price=[[2]]).explode(["sku", "price"])
    except ValueError:
        pass
    else:
        raise ValueError("Unequal list lengths were expected to be incompatible")

    x = np.arange(5, dtype=float)
    y = 1.8 * x + np.array([.01, -.05, .02, .03, -.01])
    fit, cov = optimize.curve_fit(lambda x, a: a*x, x, y, p0=[1.], bounds=(.1, 2.))
    assert .1 < fit[0] < 2. and cov.shape == (1, 1) and np.isfinite(cov[0, 0])
    least_squares = optimize.least_squares(lambda a: a[0]*x-y, [1.], bounds=(.1, 2.))
    assert "cov" not in least_squares and "cov_x" not in least_squares
    _, legacy_cov, *_ = optimize.leastsq(lambda a: a[0]*x-y, [1.], full_output=True)
    assert legacy_cov.shape == (1, 1)
    try:
        optimize.curve_fit(lambda x, a: a*x, x, y, p0=[1.], bounds=(.1, 2.), method="lm")
    except ValueError:
        pass
    else:
        raise ValueError("Bounded method LM was expected to fail")

    samples = sparse.csr_matrix([[0, 1], [1, 1], [2, 0], [3, 0], [0, 2], [3, 1]])
    labels = np.array([0, 0, 1, 1, 0, 1])
    classes = {0: 1., 1: 2.}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        for estimator in (LogisticRegression(class_weight=classes), LinearSVC(class_weight=classes)):
            assert estimator.fit(samples, labels).predict(samples).shape == labels.shape
        assert MultinomialNB().fit(samples, labels).predict(samples).shape == labels.shape
        assert "class_weight" not in MultinomialNB().get_params()
        try:
            HistGradientBoostingClassifier(class_weight=classes, max_iter=2).fit(samples, labels)
        except TypeError:
            pass
        else:
            raise ValueError("The pinned histogram estimator should reject direct sparse input")

    proposals = {row["id"]: row for row in load("data/next_milestone/scenario_proposals.json")["cases"]}
    proposal = proposals["scikit_learn-proposal-001"]
    assert proposal["requirements"] == ["Handle sparse input.", "Accept per-class weights."]
    pd_docs = "https://pandas.pydata.org/pandas-docs/version/3.0.3/reference/api/pandas.DataFrame."
    scipy_docs = "https://docs.scipy.org/doc/scipy-1.17.1/reference/generated/scipy.optimize."
    sklearn_docs = "https://scikit-learn.org/1.9/modules/generated/sklearn."
    rows = [
        {"id": "synchronized-unpacking", "source": "https://stackoverflow.com/questions/71635952/pandas-explode-multi-column",
         "conversation": "Mar: Two fields in our table contain aligned lists of the same length.\nJo: Put each pair on its own row in one operation. Keep the original row label so I can trace where it came from.",
         "requirements": ["Unpack aligned list elements together.", "Keep original row labels."],
         "candidates": [[pd_docs+"explode.html", "supported", "supported"], [pd_docs+"melt.html", "contradicted", "supported"],
                        [pd_docs+"stack.html", "contradicted", "supported"]]},
        {"id": "bounds-and-covariance", "source": "https://stackoverflow.com/questions/43945051/equivalent-of-cov-x-from-legacy-scipy-optimize-leastsq-in-scipy-optimize-least",
         "conversation": "Mar: The coefficient needs to stay inside the physical range during a curve fit.\nJo: Return the fitted coefficients and their covariance as direct outputs. I cannot add a matrix calculation.",
         "requirements": ["Optimize inside parameter bounds.", "Return a covariance estimate directly."],
         "candidates": [[scipy_docs+"curve_fit.html", "supported", "supported"], [scipy_docs+"least_squares.html", "supported", "contradicted"],
                        [scipy_docs+"leastsq.html", "contradicted", "supported"]]},
        {"id": "sparse-cost-sensitive", "source": proposal["id"],
         "conversation": "Jo: This whole table is in a sparse format so converting it to a dense matrix would exhaust the process.\nMar: There are two classes and false negatives are expensive. Use an estimator that accepts a separate weight for each class directly.",
         "requirements": proposal["requirements"],
         "candidates": [[sklearn_docs+"linear_model.LogisticRegression.html", "supported", "supported"],
                        [sklearn_docs+"svm.LinearSVC.html", "supported", "supported"],
                        [sklearn_docs+"naive_bayes.MultinomialNB.html", "supported", "contradicted"],
                        [sklearn_docs+"ensemble.HistGradientBoostingClassifier.html", "contradicted", "supported"]]},
    ]
    write("data/learning/task_first_supplement.json", {"scope": "Executable training supplement reserved for a later matched run.",
          "candidate_schema": ["source_url", "requirement_1", "requirement_2"], "cases": rows})


if __name__ == "__main__":
    main()
