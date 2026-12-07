"""Add independent numerical API families using executable signature contracts."""

import inspect
from importlib import import_module
from itertools import combinations

from src.milestone import template
from src.pilot import BM25, annotation, load, write

GROUPS = [
    ("scipy.integrate", "quad dblquad tplquad nquad fixed_quad quad_vec simpson romb trapezoid cumulative_trapezoid cumulative_simpson",
     "We need a numerical integration routine for an analysis tool.", "epsabs epsrel args axis x full_output limit points workers initial"),
    ("scipy.interpolate", "interp1d CubicSpline PchipInterpolator Akima1DInterpolator UnivariateSpline BSpline KroghInterpolator BarycentricInterpolator make_interp_spline",
     "We need a callable interpolator for sampled numeric data.", "axis extrapolate bounds_error bc_type method check_finite weights"),
    ("scipy.signal", "savgol_filter filtfilt sosfiltfilt lfilter sosfilt medfilt wiener upfirdn decimate",
     "We need a filter or resampling routine for a signal array.", "axis padtype method zi padlen zero_phase mode window_length"),
    ("scipy.linalg", "svd qr cholesky lu ldl eigh schur polar hessenberg",
     "We need a matrix factorization routine whose API matches our numerical code.", "check_finite overwrite_a lower mode pivoting driver output calc_q"),
    ("scipy.stats", "ttest_ind ttest_rel ttest_1samp wilcoxon mannwhitneyu kruskal f_oneway ranksums",
     "We need a statistical test exposed as a directly callable routine.", "axis alternative nan_policy keepdims method equal_var correction"),
    ("numpy", "quantile percentile nanquantile nanpercentile median nanmedian average mean",
     "We need to compute an array summary in a preprocessing step.", "axis out weights method overwrite_input keepdims"),
    ("numpy.linalg", "eig eigvals eigh eigvalsh svd qr cholesky solve lstsq",
     "We need a numerical linear-algebra operation with an explicit configuration contract.", "UPLO full_matrices compute_uv hermitian mode upper rcond"),
]
DESCRIPTIONS = {
    "epsabs":"Accept an explicit absolute error tolerance.","epsrel":"Accept an explicit relative error tolerance.",
    "args":"Allow extra arguments for the numeric callback.","axis":"Let the caller select the operating axis.",
    "x":"Allow explicit sample positions.","full_output":"Expose an option for detailed solver output.",
    "limit":"Expose a subdivision limit argument.","points":"Accept explicit break points.",
    "workers":"Expose a worker-count option.","initial":"Accept an initial value argument.",
    "extrapolate":"Expose an explicit extrapolation option.","bounds_error":"Expose a bounds-error switch.",
    "bc_type":"Allow choosing a boundary condition type.","method":"Accept an argument selecting the algorithm.",
    "check_finite":"Expose a switch for checking that array values are finite.","weights":"Accept explicit weights.",
    "padtype":"Let the caller choose the padding type.","zi":"Accept explicit starting filter state.",
    "padlen":"Let the caller choose padding length.","zero_phase":"Expose a zero-phase option.",
    "mode":"Expose a selectable operation mode.","window_length":"Allow specifying the window length.",
    "overwrite_a":"Expose an option that permits overwriting the input matrix.",
    "lower":"Allow selecting the lower triangular convention.","pivoting":"Expose a pivoting option.",
    "driver":"Let the caller choose a driver.","output":"Allow choosing the output representation.",
    "calc_q":"Expose an option to compute the transformation matrix.",
    "alternative":"Accept an explicit alternative hypothesis.",
    "nan_policy":"Expose a policy for missing numeric values.","keepdims":"Allow preserving reduced dimensions.",
    "equal_var":"Expose the equal-variance assumption as an option.",
    "correction":"Expose a correction switch.","out":"Accept a caller-supplied output array.",
    "overwrite_input":"Allow the caller to permit input modification.",
    "UPLO":"Let the caller specify which triangle is stored.","full_matrices":"Let us choose full or reduced matrices.",
    "compute_uv":"Expose an option for returning singular vectors.","hermitian":"Expose a Hermitian input option.",
    "upper":"Allow selecting an upper triangular factor.","rcond":"Accept an explicit singular-value cutoff ratio.",
}


def main():
    import numpy as np
    import scipy
    if (np.__version__,scipy.__version__) != ("2.4.6","1.17.1"):
        raise RuntimeError("Use the pinned NumPy and SciPy API versions")
    base = load("data/raw/accuracy_technical.json")
    added, docs, census = [], [], {}
    for module, names, topic, params in GROUPS:
        api = import_module(module)
        family = module if module != "numpy" else "numpy-summary"
        entries = {}
        capabilities = {}
        for name in names.split():
            fun = getattr(api,name)
            try:
                signature = inspect.signature(fun)
            except (ValueError,TypeError):
                continue
            ident = f"numeric:{module}.{name}"
            if module.startswith("scipy"):
                url = f"https://docs.scipy.org/doc/scipy-1.17.1/reference/generated/{module}.{name}.html"
                version = scipy.__version__
            else:
                url = f"https://numpy.org/doc/2.4/reference/generated/{module}.{name}.html"
                version = np.__version__
            entries[ident] = {"id":ident,"title":name,"family":family,"version":version,"url":url,
                              "domain":module.split(".")[0],"text":f"{name}{signature}\n\n{inspect.getdoc(fun)}"}
            capabilities[ident] = set(signature.parameters)
        if len(entries)<4:
            continue
        index = BM25({k:d["text"] for k,d in entries.items()})
        accepted, unique = [], set()
        for keys in combinations(params.split(),2):
            mask = tuple(tuple(key in cap for key in keys) for cap in capabilities.values())
            if mask in unique or not {(True,True),(True,False),(False,True)} <= set(mask):
                continue
            unique.add(mask)
            reqs = [f"numeric:{k}" for k in keys]
            base["requirements"].update({r:DESCRIPTIONS[k] for r,k in zip(reqs,keys,strict=True)})
            labels = {}
            for ident, caps in capabilities.items():
                synthetic = {r:{ident:["supported" if k in caps else "contradicted",
                    f"Public signature exposes {k}: {'yes' if k in caps else 'no'}", "direct-api"]}
                    for k,r in zip(keys,reqs,strict=True)}
                check_text = "\n".join(v[ident][1] for v in synthetic.values())
                labels[ident] = annotation(reqs,{**entries[ident],"text":check_text},synthetic)
                labels[ident]["same_domain"] = True
            sid = f"numeric-{family}-" + "-".join(keys)
            variants = [template(topic,reqs,base["requirements"],sid+str(i),bool(i)) for i in range(2)]
            accepted.append({"id":sid,"topic":topic,"domain":module.split(".")[0],"family":family,
                "queries":variants,"requirements":reqs,"candidate_ids":list(entries),
                "positive_ids":[d for d,j in labels.items() if j["joint"]],"judgments":labels,
                "baseline_scores":index.score(variants[0]),"generation":"runtime_api_contract"})
            if len(accepted)>=14:
                break
        if accepted:
            census[family]={"new_cases":len(accepted),"new_documents":len(entries)}
            added.extend(accepted)
            docs.extend(entries.values())
    base["train"].extend(added)
    write("data/raw/accuracy_extended_technical.json",base)
    write("data/raw/accuracy_extended_documents.json",docs)
    write("experiments/accuracy/numerical_expansion.json",{"families":census,
          "training_scenarios":len(base["train"]),"unique_documents":len({d for row in base["train"] for d in row["candidate_ids"]}),
          "pools":len({tuple(sorted(c["candidate_ids"])) for c in base["train"]}),
          "added":len(added),"documents":[{k:v for k,v in d.items() if k!="text"} for d in docs]})
    write("data/accuracy/blind_numerical_review.json",{"cases":[{"id":c["id"],"conversation":c["queries"][0],
          "candidate_urls":[d["url"] for d in docs if d["id"] in c["candidate_ids"]]} for c in added]})


if __name__=="__main__":
    main()
