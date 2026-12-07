"""Build scoped API-contract cases and acquire a separate FollowIR training slice."""

import hashlib
import inspect
import itertools
import json
from collections import Counter, defaultdict
from importlib import import_module
from urllib.request import urlopen

from src.milestone import template
from src.pilot import BM25, annotation, load, write
from src.qwen_research import data_sources

OUT = "experiments/accuracy"
FOLLOW_REV = "545192353a0192e2ed0e0e4f1604ff8a231f8733"
POOLS = {
    "linear_model": ("ARDRegression BayesianRidge ElasticNet HuberRegressor Lasso Lars OrthogonalMatchingPursuit"
                     " PassiveAggressiveRegressor RANSACRegressor Ridge SGDRegressor",
                     "We need a linear regressor for numeric outcomes."),
    "neighbors": ("KNeighborsClassifier KNeighborsRegressor RadiusNeighborsClassifier RadiusNeighborsRegressor"
                  " NearestCentroid NearestNeighbors LocalOutlierFactor", "We need a nearest-neighbor method."),
    "decomposition": ("PCA IncrementalPCA KernelPCA FastICA TruncatedSVD NMF SparsePCA FactorAnalysis",
                      "We need dimensionality reduction for an existing feature matrix."),
    "cluster": ("KMeans MiniBatchKMeans Birch DBSCAN OPTICS AgglomerativeClustering MeanShift SpectralClustering",
                "We need an unsupervised clustering estimator."),
    "mixture": ("GaussianMixture BayesianGaussianMixture", "We need to fit a distribution mixture."),
    "covariance": ("EmpiricalCovariance EllipticEnvelope GraphicalLasso GraphicalLassoCV LedoitWolf MinCovDet OAS ShrunkCovariance",
                   "We need a covariance estimator for a multivariate data set."),
    "random_projection": ("GaussianRandomProjection SparseRandomProjection", "We need a random feature projection."),
    "manifold": ("Isomap LocallyLinearEmbedding MDS SpectralEmbedding TSNE", "We need a manifold embedding."),
    "feature_selection": ("VarianceThreshold SelectKBest SelectPercentile SelectFpr SelectFdr SelectFwe GenericUnivariateSelect",
                          "We need to select input features."),
    "naive_bayes": ("BernoulliNB CategoricalNB ComplementNB GaussianNB MultinomialNB",
                    "We need a naive Bayes classifier."),
    "svm": ("SVC NuSVC LinearSVC SVR NuSVR LinearSVR OneClassSVM", "We need a support-vector method."),
    "kernel_approximation": ("Nystroem RBFSampler AdditiveChi2Sampler PolynomialCountSketch SkewedChi2Sampler",
                              "We need a kernel feature map."),
    "preprocessing": ("StandardScaler MinMaxScaler RobustScaler MaxAbsScaler QuantileTransformer"
                      " PowerTransformer Normalizer Binarizer", "We need a numeric feature transformation."),
    "preprocessing-encoding": ("OneHotEncoder OrdinalEncoder LabelEncoder LabelBinarizer MultiLabelBinarizer TargetEncoder",
                               "We need to encode categorical or label data."),
    "feature_extraction.text": ("CountVectorizer HashingVectorizer TfidfTransformer TfidfVectorizer",
                                "We need to produce features from text."),
    "impute": ("SimpleImputer KNNImputer MissingIndicator", "We need to handle missing values in a feature matrix."),
    "model_selection": ("KFold StratifiedKFold GroupKFold TimeSeriesSplit ShuffleSplit GroupShuffleSplit"
                        " StratifiedShuffleSplit LeaveOneOut LeaveOneGroupOut",
                        "We need a cross-validation splitter."),
}
HELDOUT = {"impute", "model_selection", "kernel_approximation"}
METHODS = {
    "probabilities": ("Expose a method for class probabilities under default settings.", "predict_proba"),
    "decision": ("Expose unthresholded decision scores.", "decision_function"),
    "incremental": ("Support updating a fitted model one batch at a time.", "partial_fit"),
    "inverse": ("Expose an inverse transform back to the input representation.", "inverse_transform"),
    "names": ("Expose the names of the output features.", "get_feature_names_out"),
    "transform": ("Expose a transform for a separate set of observations.", "transform"),
    "predict": ("Expose predictions for new observations.", "predict"),
    "score_samples": ("Provide individual scores for observations.", "score_samples"),
}
OPTIONS = {
    "seed": ("Expose a random_state constructor argument.", "random_state"),
    "jobs": ("Expose a constructor option controlling parallel workers.", "n_jobs"),
    "count": ("Expose a parameter for the number of output components.", "n_components"),
    "weights": ("Accept an explicit sample-weight argument at fit time.", "sample_weight"),
    "sparse": ("Expose an explicit sparse-output option.", "sparse_output"),
    "shuffle": ("Expose an option for shuffling the inputs when splitting.", "shuffle"),
    "gap": ("Allow leaving a gap between the training and test windows.", "gap"),
    "test_size": ("Allow choosing the test portion size explicitly.", "test_size"),
    "indicator": ("Allow asking for a missingness indicator alongside transformed inputs.", "add_indicator"),
    "strategy": ("Let us choose the missing-value imputation strategy.", "strategy"),
}


def followir():
    from src.pilot import ROOT
    raw = ROOT/"data/raw/followir_accuracy_train.jsonl"
    if not raw.exists():
        url = f"https://huggingface.co/datasets/jhu-clsp/FollowIR-train/resolve/{FOLLOW_REV}/train.jsonl"
        with urlopen(url, timeout=25) as stream:
            data = stream.read(8_000_001)
        if len(data) > 8_000_000:
            raise ValueError("FollowIR training snapshot exceeds expected size")
        raw.write_bytes(data)
    rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
    allowed = ("webtopics_", "09.distillation-", "ent06.", "T11filter_", "06-08.all-blog-", "novelty")
    groups = defaultdict(list)
    for row in rows:
        if row["id"].startswith(allowed):
            groups[row["id"], row["query"], row["instruction"]].append(row)
    pairs = []
    for (sid, query, instruction), records in sorted(groups.items()):
        positive = [r["document"] for r in records if r["label"] == "true"]
        negative = [r["document"] for r in records if r["label"] == "false"]
        if positive and negative and positive[0] != negative[0]:
            # Preserve the instruction's scope. Separating the turns does not make it human dialogue.
            pairs.append({"id": sid, "query": f"Dana: {query}\nNoa: {instruction}", "texts": [positive[0], negative[0]]})
    write("data/raw/accuracy_external.json", pairs)
    write(f"{OUT}/external_audit.json", {"dataset": "jhu-clsp/FollowIR-train", "revision": FOLLOW_REV,
          "licence": "Apache-2.0 release metadata", "rows": len(rows), "fields": sorted(rows[0]),
          "labels": Counter(r["label"] for r in rows), "retained_group_pairs": len(pairs),
          "retained_track_prefixes": allowed, "raw_sha256": hashlib.sha256(raw.read_bytes()).hexdigest()})


def profile(cls, family, version):
    from sklearn.base import is_classifier, is_regressor
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        instance = cls()
    values = {k: hasattr(instance, method) for k, (_, method) in METHODS.items()}
    params = inspect.signature(cls).parameters
    for key, (_, param) in OPTIONS.items():
        member = getattr(instance, "fit", None)
        values[key] = (member is not None and param in inspect.signature(member).parameters
                      if key == "weights" else param in params)
    tagged = hasattr(instance, "__sklearn_tags__")
    values.update({"classifier": tagged and is_classifier(instance), "regressor": tagged and is_regressor(instance)})
    kind = {"classifier": ("Predict discrete class labels.", "classifier"),
            "regressor": ("Predict continuous numeric outcomes.", "regressor")}
    catalog = METHODS | OPTIONS | kind
    fragments = [inspect.getdoc(cls) or ""]
    for method in dict.fromkeys([*(m for _,m in METHODS.values()), "fit", "split"]):
        public = getattr(instance, method, None)
        if public is not None:
            fragments.append(f"{method}{inspect.signature(public)}\n{(inspect.getdoc(public) or '')[:450]}")
    checks = []
    labels = {}
    for key, yes in values.items():
        evidence = f"Runtime API contract, scikit-learn {version}, default configuration: {catalog[key][0]} {'Yes.' if yes else 'No.'}"
        checks.append(evidence)
        labels[key] = ["supported" if yes else "contradicted", evidence, "default"]
    module = family.split("-")[0]
    doc = {"id": f"api19:{cls.__name__}", "title": cls.__name__, "text": "\n\n".join(fragments),
           "version": version, "family": f"sklearn-{family}", "domain": "sklearn-api",
           "runtime_contract": "\n".join(checks),
           "url": f"https://scikit-learn.org/1.9/modules/generated/sklearn.{module}.{cls.__name__}.html"}
    return doc, labels, {key: row[0] for key,row in catalog.items()}, values


def technical():
    import sklearn
    if sklearn.__version__ != "1.9.0":
        raise RuntimeError("Install the pinned scikit-learn 1.9.0 API for this label generator")
    base, original_docs = data_sources("diverse")
    known = {doc["title"] for doc in original_docs.values()}
    sources, train, development, admissions = {}, [], [], {}
    for family, (names, topic) in POOLS.items():
        mod = import_module("sklearn." + family.split("-")[0])
        raw = []
        for name in names.split():
            if name not in known and hasattr(mod, name):
                try:
                    raw.append(profile(getattr(mod, name), family, sklearn.__version__))
                except (ValueError, TypeError):
                    continue
        if len(raw) < 4:
            continue
        docs = {d["id"]: d for d,_,_,_ in raw}
        descriptions = raw[0][2]
        patterns = set()
        coverage = {k:{d["id"]: c[k] for d,c,_,_ in raw} for k in descriptions}
        idx = BM25({d: row["text"] for d,row in docs.items()})
        cohort = development if family in HELDOUT else train
        before = len(cohort)
        for keys in itertools.combinations(descriptions, 2):
            matrix = tuple(tuple(cap[k] for k in keys) for _,_,_,cap in raw)
            masks = set(matrix)
            if (True,True) not in masks or not ({(True,False),(False,True)} <= masks) or matrix in patterns:
                continue
            patterns.add(matrix)
            reqs = [f"api19:{k}" for k in keys]
            base["requirements"].update({k:descriptions[v] for k,v in zip(reqs,keys,strict=True)})
            sid = f"api19-{family}-" + "-".join(keys)
            authored = [template(topic, reqs, base["requirements"], sid+str(i), bool(i)) for i in range(2)]
            renamed = {f"api19:{k}": coverage[k] for k in keys}
            labels = {d:annotation(reqs, {**doc, "text": doc["runtime_contract"]}, renamed) for d,doc in docs.items()}
            for judgment in labels.values():
                judgment["same_domain"] = True
            cohort.append({"id": sid, "topic": topic, "domain": "sklearn-api", "family": family,
                           "requirements": reqs, "queries": authored, "candidate_ids": list(docs),
                           "positive_ids": [d for d in docs if labels[d]["joint"]], "judgments": labels,
                           "baseline_scores": idx.score(authored[0]), "generation": "runtime_api_contract"})
            if len(cohort)-before == 12:
                break
        if len(cohort) > before:
            sources.update(docs)
            admissions[family] = {"cases": len(cohort)-before, "documents": len(docs),
                                  "split": "development" if family in HELDOUT else "train"}
        if family == "model_selection":
            examples = [
                ("gap", ("gap",), "Maya: Validation must follow training in time order.\nSam: Put an explicit gap between the two windows so adjacent records don't straddle the split."),
                ("revised", ("gap",), "Maya: I mentioned shuffling the rows yesterday.\nSam: Drop the shuffling idea. They are time-ordered, and the screening protocol needs an explicit gap between each training and test window."),
                ("fraction", ("test_size",), "Dana: The project already specifies the test-set fraction.\nNoa: The splitter has to accept that fraction as an explicit argument. We'll choose the number of runs later."),
                ("reproducible", ("seed","test_size"), "Dana: Use a holdout-style split and let me choose the evaluation fraction.\nLee: Give me a seed argument so I can rerun the same random split."),
                ("split-options", ("shuffle","seed"), "Lee: Our data is in classroom order.\nNoa: The splitting API should have both a shuffle switch and a random-state argument."),
                ("incompatible", ("gap","shuffle"), "Maya: We require an explicit train-test gap in this splitter.\nSam: The same splitter must also give us a shuffle option. We can't use a wrapper or combine two APIs."),
            ]
            for sid, keys, observed in examples:
                reqs = [f"api19:{k}" for k in keys]
                base["requirements"].update({k:descriptions[v] for k,v in zip(reqs,keys,strict=True)})
                labels = {d:annotation(reqs,{**doc,"text":doc["runtime_contract"]},
                                       {f"api19:{k}":coverage[k] for k in keys}) for d,doc in docs.items()}
                for judgment in labels.values():
                    judgment["same_domain"] = True
                development.append({"id":f"authored-split-{sid}","topic":"Validation splitters", "domain":"sklearn-api",
                                    "queries":[observed], "candidate_ids":list(docs), "requirements":reqs,
                                    "judgments":labels, "positive_ids":[d for d in docs if labels[d]["joint"]],
                                    "generation":"authored_api_challenge"})
            sources.update(docs)
            admissions[family] = {"cases":len(development)-before,"documents":len(docs),"split":"development"}
    base["train"].extend(train)
    base["evaluation"]["unseen_api_families"] = development
    write("data/raw/accuracy_technical.json", base)
    write("data/raw/accuracy_documents.json", list(sources.values()))
    write(f"{OUT}/technical_audit.json", {"scikit_learn": sklearn.__version__, "new_train":len(train),
          "new_development":len(development), "admissions":admissions,
          "train_scenarios":len(base["train"]), "train_documents":len({d for c in base["train"] for d in c["candidate_ids"]}),
          "train_pools":len({tuple(sorted(c["candidate_ids"])) for c in base["train"]}),
          "sources":[{k:v for k,v in row.items() if k not in {"text","runtime_contract"}} for row in sources.values()]})
    write("data/accuracy/blind_api_review.json", {"cases":[{"id":c["id"], "conversation":c["queries"][0],
          "candidate_urls":[sources[d]["url"] for d in c["candidate_ids"]]} for c in (*train,*development)],
          "status":"Executable default-API judgments await independent realism and evidence review."})


if __name__ == "__main__":
    followir()
    technical()
