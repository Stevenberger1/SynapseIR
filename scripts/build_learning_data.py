"""Expand the corrected dataset using independently failing, versioned direct API contracts."""

import inspect
import itertools
import sys
from collections import Counter
from importlib import import_module

from src.accuracy_train import inputs
from src.optimization_data import flips
from src.pilot import BM25, annotation, write, load

# Candidates share a task; the choices differ in the options they expose directly. This build
# deliberately leaves pandas relational methods and the earlier numerical API pools out.
FAMILIES = [
    ("pandas", "DataFrame", "pandas-frame-shape", "reshape a data frame", "pivot pivot_table melt stack unstack explode droplevel swaplevel set_axis reorder_levels", "index columns values aggfunc fill_value dropna sort level ignore_index axis copy"),
    ("pandas", "DataFrame", "pandas-frame-clean", "clean and align columns before importing", "drop dropna drop_duplicates rename reindex replace fillna interpolate clip", "axis columns index inplace errors limit method subset thresh keep fill_value"),
    ("pandas", "DataFrame", "pandas-frame-summary", "summarize numeric columns", "sum mean var mad std sem min max prod quantile median rank mode describe count", "axis skipna numeric_only min_count ddof q interpolation method pct ascending sort"),
    ("pandas", "Series", "pandas-series-transform", "transform a single measured variable", "diff pct_change shift astype map apply aggregate transform where mask replace round", "periods freq fill_value dtype errors na_action by_row engine axis inplace other cond decimals"),
    ("pandas", "", "pandas-reader", "load an external table", "read_csv read_table read_fwf read_json read_xml read_excel read_html read_parquet read_pickle read_feather read_stata", "usecols dtype dtype_backend nrows chunksize parse_dates storage_options compression engine encoding columns"),
    ("pandas", "DataFrame", "pandas-writer", "export a tabular result", "to_csv to_excel to_json to_parquet to_orc to_feather to_html to_markdown to_stata to_xml", "index columns header compression encoding storage_options engine mode na_rep float_format"),
    ("scipy.signal", "", "signal-spectrum", "estimate signal frequency content", "welch periodogram csd coherence spectrogram stft istft lombscargle", "fs window nperseg noverlap nfft detrend scaling return_onesided average axis"),
    ("scipy.signal", "", "signal-window", "design a window for a sampled signal", "get_window kaiserord firwin firwin2 firls remez savgol_coeffs", "fs width window pass_zero scale antisymmetric weight maxiter grid_density deriv"),
    ("scipy.optimize", "", "scalar-optimization", "solve a scalar numerical problem", "brent golden fminbound minimize_scalar root_scalar bisect brentq brenth ridder newton toms748", "args xtol rtol maxiter full_output disp bracket bounds method derivative"),
    ("scipy.ndimage", "", "image-smoothing", "filter a numerical image", "gaussian_filter gaussian_filter1d median_filter uniform_filter maximum_filter minimum_filter sobel prewitt laplace spline_filter", "axis axes radius sigma size footprint order output mode cval origin truncate"),
    ("scipy.ndimage", "", "image-transform", "transform an image array geometrically", "rotate shift zoom affine_transform map_coordinates geometric_transform spline_filter", "axes order output output_shape mode cval prefilter grid_mode offset reshape"),
    ("scipy.special", "", "special-polynomials", "evaluate or represent orthogonal polynomials", "chebyt chebyu gegenbauer hermite hermitenorm jacobi laguerre genlaguerre legendre sh_legendre", "n alpha beta monic"),
    ("scipy.spatial.distance", "", "spatial-distance", "compute numerical distances", "cdist pdist minkowski cityblock cosine euclidean seuclidean mahalanobis correlation jaccard hamming", "metric out p w V VI centered"),
    ("scipy.sparse", "", "sparse-construction", "construct sparse matrices or arrays", "diags diags_array eye eye_array identity random random_array kron block_diag bmat hstack vstack", "shape format dtype offsets k m n density rng data_rvs"),
    ("scipy.sparse.linalg", "", "sparse-linear-solve", "solve a sparse system", "cg bicg bicgstab cgs gmres lgmres minres qmr tfqmr lsqr lsmr", "x0 rtol atol maxiter callback M M1 M2 restart conlim damp show"),
    ("scipy.cluster.hierarchy", "", "hierarchical-clustering", "organize observations into a hierarchy", "linkage fcluster fclusterdata dendrogram cut_tree inconsistent leaders cophenet", "method metric depth criterion R optimal_ordering labels p t height n_clusters"),
    ("scipy.stats", "", "stats-interval-testing", "infer uncertainty from sampled observations", "bootstrap permutation_test monte_carlo_test power pearsonr spearmanr kendalltau linregress theilslopes siegelslopes", "axis alternative method confidence_level n_resamples batch vectorized nan_policy keepdims rng paired"),
    ("scipy.stats", "", "stats-variation", "summarize the scale or moments of a sample", "moment skew kurtosis variation sem iqr median_abs_deviation zscore zmap gmean hmean", "axis ddof dtype weights nan_policy keepdims center scale rng interpolation fisher bias"),
    ("scipy.stats", "", "stats-count-tests", "compare observed counts with a reference distribution", "chisquare power_divergence fisher_exact barnard_exact boschloo_exact binomtest goodness_of_fit anderson kstest cramervonmises", "axis alternative method correction lambda_ ddof n p value nan_policy keepdims"),
    ("scipy.optimize", "", "multivariate-optimization", "fit parameters to an objective function", "minimize least_squares leastsq curve_fit differential_evolution dual_annealing basinhopping shgo direct", "jac bounds args method callback constraints seed rng maxiter workers vectorized full_output x0 tol"),
    ("scipy.ndimage", "", "image-segmentation", "measure or transform connected regions of an image", "label find_objects sum_labels center_of_mass mean median minimum maximum extrema minimum_position maximum_position distance_transform_edt distance_transform_cdt", "labels index output structure sampling return_distances return_indices distances indices metric"),
    ("scipy.ndimage", "", "binary-region-morphology", "change regions in a binary image", "binary_erosion binary_dilation binary_opening binary_closing binary_fill_holes binary_hit_or_miss binary_propagation generate_binary_structure iterate_structure", "structure iterations mask output border_value origin brute_force axes structure1 structure2"),
    ("sklearn.covariance", "", "covariance-estimation", "estimate the covariance structure of observations", "EmpiricalCovariance ShrunkCovariance LedoitWolf OAS GraphicalLasso GraphicalLassoCV MinCovDet EllipticEnvelope", "store_precision assume_centered shrinkage block_size max_iter tol n_jobs random_state support_fraction"),
    ("sklearn.semi_supervised", "", "semi-supervised-labeling", "fit a model with a mix of labeled and unlabeled samples", "LabelPropagation LabelSpreading SelfTrainingClassifier", "kernel gamma n_neighbors max_iter tol n_jobs"),
    ("sklearn.calibration", "", "probability-calibration", "evaluate or calibrate probability predictions", "calibration_curve CalibratedClassifierCV CalibrationDisplay.from_estimator CalibrationDisplay.from_predictions", "n_bins strategy pos_label method cv n_jobs ensemble response_method ref_line"),
    ("networkx.algorithms.traversal", "", "graph-traversal", "traverse a graph starting at selected vertices", "bfs_edges bfs_tree bfs_predecessors bfs_successors generic_bfs_edges dfs_edges dfs_tree dfs_predecessors dfs_successors dfs_labeled_edges edge_bfs edge_dfs", "source reverse depth_limit sort_neighbors orientation neighbors"),
    ("networkx.algorithms.link_prediction", "", "graph-link-scoring", "score possible links in a graph", "resource_allocation_index jaccard_coefficient adamic_adar_index preferential_attachment cn_soundarajan_hopcroft ra_index_soundarajan_hopcroft within_inter_cluster common_neighbor_centrality", "ebunch community delta alpha"),
    ("sympy", "", "symbolic-rewriting", "rewrite a symbolic expression", "simplify expand factor cancel together apart collect radsimp trigsimp powsimp powdenest ratsimp", "deep force ratio measure rational modulus extension exact full gens symbolic combine method"),
    ("scipy.fft", "", "fft-transform", "compute a frequency transform", "fft ifft rfft irfft fft2 ifft2 rfft2 fftn rfftn dct dst dctn", "n s axis axes norm overwrite_x workers plan type orthogonalize"),
    ("sklearn.preprocessing", "", "feature-scaling", "transform observed numeric feature values", "StandardScaler RobustScaler MinMaxScaler MaxAbsScaler Normalizer PowerTransformer QuantileTransformer PolynomialFeatures SplineTransformer Binarizer", "copy with_mean with_std quantile_range clip norm method random_state standardize include_bias order"),
    ("sklearn.impute", "", "feature-imputation", "fill missing feature values", "SimpleImputer KNNImputer MissingIndicator", "missing_values add_indicator keep_empty_features copy metric n_neighbors strategy"),
    ("sklearn.metrics", "", "classification-metrics", "measure a classifier on held-out observations", "precision_score recall_score f1_score accuracy_score balanced_accuracy_score roc_auc_score average_precision_score log_loss brier_score_loss matthews_corrcoef classification_report", "labels sample_weight average pos_label zero_division normalize adjusted multi_class max_fpr"),
    ("sklearn.metrics", "", "regression-metrics", "assess numeric predictions", "mean_absolute_error mean_squared_error root_mean_squared_error median_absolute_error r2_score explained_variance_score mean_tweedie_deviance mean_absolute_percentage_error d2_absolute_error_score mean_pinball_loss", "sample_weight multioutput force_finite power alpha"),
    ("sklearn.ensemble", "", "ensemble-meta-estimation", "combine fitted estimators", "VotingClassifier VotingRegressor StackingClassifier StackingRegressor BaggingClassifier BaggingRegressor AdaBoostClassifier AdaBoostRegressor", "n_jobs estimators estimator weights verbose passthrough cv stack_method random_state n_estimators learning_rate"),
    ("sklearn.feature_selection", "", "feature-selection", "select input features before training", "SelectKBest SelectPercentile SelectFpr SelectFdr SelectFwe SelectFromModel VarianceThreshold RFE RFECV SequentialFeatureSelector", "score_func k percentile alpha threshold prefit max_features step cv scoring n_jobs direction tol"),
    ("sklearn.random_projection", "", "random-projection", "reduce dimensionality with a random projection", "GaussianRandomProjection SparseRandomProjection johnson_lindenstrauss_min_dim", "n_components eps random_state dense_output density compute_inverse_components"),
    ("sklearn.metrics.pairwise", "", "pairwise-comparison", "compare rows of two feature matrices", "cosine_similarity cosine_distances linear_kernel polynomial_kernel rbf_kernel laplacian_kernel sigmoid_kernel euclidean_distances manhattan_distances chi2_kernel pairwise_distances", "gamma degree coef0 dense_output squared X_norm_squared Y_norm_squared metric n_jobs"),
    ("networkx.algorithms.shortest_paths.generic", "", "graph-shortest-path", "find or summarize paths in a graph", "shortest_path shortest_path_length all_shortest_paths all_pairs_all_shortest_paths has_path average_shortest_path_length", "source target weight method"),
    ("networkx.algorithms.centrality", "", "graph-centrality", "measure node importance in a graph", "betweenness_centrality closeness_centrality load_centrality harmonic_centrality eigenvector_centrality katz_centrality degree_centrality hits", "k normalized weight seed distance cutoff max_iter tol nstart alpha beta"),
    ("networkx.algorithms.community", "", "graph-community", "find communities in a network", "greedy_modularity_communities louvain_communities louvain_partitions label_propagation_communities asyn_lpa_communities asyn_fluidc k_clique_communities girvan_newman", "weight resolution cutoff best_n threshold seed k max_iter"),
    ("networkx.generators.random_graphs", "", "graph-random", "generate a random graph for a simulation", "gnp_random_graph fast_gnp_random_graph gnm_random_graph dense_gnm_random_graph random_regular_graph watts_strogatz_graph connected_watts_strogatz_graph newman_watts_strogatz_graph barabasi_albert_graph", "n p m d k seed directed tries initial_graph"),
    ("networkx.readwrite", "", "graph-serialization", "save or load a graph representation", "read_edgelist read_weighted_edgelist read_gml read_graphml read_gexf write_edgelist write_weighted_edgelist write_gml write_graphml write_gexf", "encoding delimiter nodetype data create_using comments relabel label encoding prettyprint"),
    ("sympy.solvers", "", "symbolic-solving", "solve a system or relation symbolically", "solve solveset linsolve nonlinsolve nsolve solve_linear_system solve_undetermined_coeffs", "symbols domain dict set verify check simplify"),
    ("sympy.integrals", "", "symbolic-integration", "integrate a symbolic expression", "integrate line_integrate rationaltools.ratint manualintegrate.manualintegrate", "meijerg risch heurisch manual conds"),
    ("json", "", "json-serialization", "read or write a JSON boundary in Python", "load loads dump dumps JSONDecoder JSONEncoder", "cls object_hook object_pairs_hook parse_float parse_constant indent sort_keys ensure_ascii allow_nan skipkeys"),
    ("collections", "Counter", "counter-tallies", "calculate and update frequency tallies", "most_common total update subtract elements copy", "n iterable"),
    ("statistics", "", "stdlib-statistics", "compute a descriptive statistic in Python", "mean fmean geometric_mean harmonic_mean stdev variance pstdev pvariance median quantiles covariance correlation linear_regression", "weights mu xbar n method proportional"),
    ("difflib", "", "text-differences", "summarize changes between two text versions", "unified_diff context_diff ndiff diff_bytes get_close_matches SequenceMatcher Differ HtmlDiff", "n fromfile tofile fromfiledate tofiledate lineterm linejunk charjunk autojunk cutoff"),
    ("csv", "", "csv-read-write", "load or export delimited records", "reader writer DictReader DictWriter Sniffer.get_dialect Sniffer.sniff", "dialect fieldnames restkey restval extrasaction delimiters"),
    ("tarfile", "TarFile", "archive-members", "read or add local archive members", "add addfile list extract extractall extractfile getmember getmembers getnames", "arcname recursive filter path members numeric_owner set_attrs verbose"),
]

ALIASES = {
    "axis": "let me choose the dimension to operate along", "axis0": "operate along the first dimension",
    "out": "write the result into my preallocated output array", "dtype": "let me set the result data type",
    "random_state": "let me reproduce the result with a fixed random seed",
    "sample_weight": "accept a separate weight for each observation",
    "n_jobs": "expose a worker-count control", "encoding": "let me select the character encoding",
    "storage_options": "let me pass storage connection options in the same call",
    "inplace": "offer an option to modify the existing object in place",
    "skipna": "let me choose whether to skip missing values",
    "ddof": "let me set the degrees of freedom adjustment", "eps": "accept an explicit error tolerance",
}

VERSIONS = {"pandas": "3.0.3", "scipy": "1.17.1", "sklearn": "1.9.0", "networkx": "3.6.1", "sympy": "1.14.0"}


def nested(module, name):
    for part in name.split("."):
        module = getattr(module, part)
    return module


def url_for(module, obj, name, version):
    namespace = ".".join(part for part in (module, obj, name) if part)
    base = module.split(".")[0]
    if base == "scipy":
        return f"https://docs.scipy.org/doc/scipy-{version}/reference/generated/{namespace}.html"
    if base == "sklearn":
        release = ".".join(version.split(".")[:2])
        return f"https://scikit-learn.org/{release}/modules/generated/{namespace}.html"
    if base == "pandas":
        return f"https://pandas.pydata.org/pandas-docs/version/{version}/reference/api/{namespace}.html"
    if base == "networkx":
        return f"https://networkx.org/documentation/{version}/reference/generated/{namespace}.html"
    if base == "sympy":
        return f"https://docs.sympy.org/{version}/modules/{module.split('.')[-1]}/{module.split('.')[-1]}.html#{namespace}"
    return f"https://docs.python.org/3.11/library/{module}.html#{namespace}"


def main():
    if sys.version_info[:3] != (3, 11, 9):
        raise RuntimeError("Use CPython 3.11.9 for the frozen direct API checks")
    base = load("data/raw/learning_corrected_v1.json")
    _, prior_docs, dev = inputs(True)
    prior_urls = {doc["url"].split("#")[0] for _, case in dev for doc in (prior_docs[d] for d in case["candidate_ids"])}
    docs, added, census = {}, [], Counter()
    for module, obj, family, task, names, traits in FAMILIES:
        imported = import_module(module)
        api = nested(imported, obj) if obj else imported
        package = module.split(".")[0]
        version = getattr(import_module(package), "__version__", ".".join(map(str, sys.version_info[:3])))
        if package in VERSIONS and version != VERSIONS[package]:
            raise RuntimeError(f"Unexpected {package} version for the frozen training data: {version}")
        entries, capabilities = {}, {}
        for name in names.split():
            try:
                target = nested(api, name)
                signature = inspect.signature(target)
            except (AttributeError, TypeError, ValueError):
                continue
            url = url_for(module, obj, name, version)
            if not inspect.getdoc(target) or url.split("#")[0] in prior_urls:
                continue
            ident = f"learning-api:{module}:{obj}:{name}"
            entries[ident] = {"id": ident, "title": ".".join(filter(None, (obj, name))), "family": family,
                              "version": version, "domain": package, "url": url,
                              "text": f"{name}{signature}\n\n{inspect.getdoc(target)}"}
            capabilities[ident] = set(signature.parameters)
        if len(entries) < 4:
            continue
        index = BM25({doc: row["text"] for doc, row in entries.items()})
        patterns = set()
        accepted = []
        traits = tuple(dict.fromkeys(traits.split()))
        for keys in itertools.chain(itertools.combinations(traits, 2), itertools.combinations(traits, 3)):
            mask = tuple(tuple(key in cap for key in keys) for cap in capabilities.values())
            full = (True,) * len(keys)
            single_failures = {tuple(i != failed for i in range(len(keys))) for failed in range(len(keys))}
            if full not in mask or len(single_failures & set(mask)) < 2 or mask in patterns:
                continue
            patterns.add(mask)
            requirements = {f"learning-api:{key}": ALIASES.get(key, f"expose a direct `{key}` option") for key in keys}
            base["requirements"].update(requirements)
            description = list(requirements.values())
            conversations = [
                [f"Nadia: I need to {task} in our pipeline.", f"Jules: Please {description[0]}.",
                 f"Eli: The same API must {description[1]}.", *[f"Nadia: Also {item}." for item in description[2:]]],
                [f"Eli: We have to {task} before handing it over.", f"Nadia: The call has to {description[0]}.",
                 f"Jules: Please check one other constraint. It must {description[1]}.", *[f"Eli: And {item}." for item in description[2:]]],
            ]
            observed = "\n".join(conversations[len(accepted) % len(conversations)])
            sid = f"learning-api:{family}:{'+'.join(keys)}"
            judgments = {}
            for doc, caps in capabilities.items():
                cells = {req: {doc: ["supported" if key in caps else "contradicted",
                         f"The public signature {'includes' if key in caps else 'omits'} parameter {key}.", "public-signature"]}
                         for key, req in zip(keys, requirements, strict=True)}
                evidence = "\n".join(mapping[doc][1] for mapping in cells.values())
                judgments[doc] = annotation(list(requirements), {**entries[doc], "text": evidence}, cells)
                judgments[doc]["same_domain"] = True
            accepted.append({"id": sid, "topic": task, "family": family, "domain": package, "queries": [observed],
                             "requirements": list(requirements), "candidate_ids": list(entries), "judgments": judgments,
                             "positive_ids": [doc for doc, judgment in judgments.items() if judgment["joint"]],
                             "baseline_scores": index.score(observed), "generation": "independent_runtime_signature"})
            if len(accepted) >= 6:
                break
        if accepted:
            docs.update(entries)
            added.extend(accepted)
            census[family] = {"cases": len(accepted), "documents": len(entries), "version": version}
    base["train"].extend(added)
    write("data/raw/learning_expanded_v1.json", base)
    write("data/raw/learning_expanded_documents.json", docs)
    write("experiments/learning/expansion.json", {"added": len(added), "total": len(base["train"]), "families": census,
          "documents": len({doc for case in base["train"] for doc in case["candidate_ids"]}),
          "pools": len({tuple(sorted(case["candidate_ids"])) for case in base["train"]}),
          "sources": [{k: v for k, v in row.items() if k != "text"} for row in docs.values()]})
    write("data/learning/blind_training_expansion.json", {"status": "Executable public signatures; independent review pending.",
          "cases": [{"id": case["id"], "conversation": case["queries"][0],
                     "candidate_urls": [docs[doc]["url"] for doc in case["candidate_ids"]]} for case in added]})
    eligible = [pair for pair in flips(base["train"], base["requirements"]) if pair["contains_explicit_contradiction"]]
    by_id = {row["id"]: row for row in base["train"]}
    confirmed = [
        pair for pair in eligible
        if all(by_id[case]["judgments"][alternative]["contradicted"]
               for case, alternative in zip(pair["source_cases"], reversed(pair["reversing_docs"]), strict=True))
    ]
    write("data/learning/verified_reversals.json", {
        "policy": "One edited requirement and a shared candidate pool. Each reversing alternative has a recorded incompatible requirement in the opposite case.",
        "pairs": confirmed, "distinct_candidate_pools": len({tuple(pair["candidate_ids"]) for pair in confirmed}),
        "contains_explicit_contradiction_in_at_least_one_direction": len(eligible),
    })


if __name__ == "__main__":
    main()
