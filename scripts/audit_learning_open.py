"""Source-review selected retrieved alternatives without changing the frozen run labels."""

from src.optimization_retrieval import corpus
from src.pilot import load, write


DECISIONS = [
    ("within-ml-01", "https://github.com/scikit-learn/scikit-learn/blob/25dee604bae18205b01548348388baf7a1cdfe0e/sklearn/ensemble/_forest.py#L1174",
     "verified_positive", ("random forest classifier", "impurity-based feature importance"),
     "The pinned RandomForestClassifier meets both requirements. The original single positive was not exhaustive."),
    ("within-ml-02", "https://github.com/scikit-learn/scikit-learn/blob/25dee604bae18205b01548348388baf7a1cdfe0e/sklearn/ensemble/_gb.py#L1126",
     "verified_positive", ("Gradient Boosting for classification", "impurity-based feature importance", "Controls the random seed"),
     "The pinned GradientBoostingClassifier has the required output type, impurity importance and seed control."),
    ("within-ml-03", "https://github.com/scikit-learn/scikit-learn/blob/25dee604bae18205b01548348388baf7a1cdfe0e/sklearn/ensemble/_forest.py#L1174",
     "verified_positive", ("random forest classifier", "native support for missing values"),
     "The pinned forest is a classifier with documented native missing-value support."),
    ("within-ml-04", "https://github.com/scikit-learn/scikit-learn/blob/25dee604bae18205b01548348388baf7a1cdfe0e/sklearn/ensemble/_forest.py#L1174",
     "verified_partial", ("random forest classifier", "native support for missing values"),
     "The forest meets the classification and missing-value requirements. Its constructor does not expose a categorical-feature declaration."),
    ("b3eb1e6b80b9", "https://kubernetes.io/docs/concepts/workloads/controllers/replicationcontroller",
     "ambiguous_scope", ("ReplicationController ensures", "rolling update"),
     "This controller maintains replicas. The source points toward a rolling update rather than documenting the same controller's native rollout strategy."),
    ("3727e82ee113", "https://v1-35.docs.kubernetes.io/docs/concepts/workloads/controllers/statefulset",
     "incompatible", ("Stable, unique network identifiers", "rolling updates"),
     "The pinned source emphasizes stable pod identity, which conflicts with a requirement for interchangeable replicas."),
    ("47f028997e6a", "https://kubernetes.io/docs/concepts/workloads/controllers/replicationcontroller",
     "verified_partial", ("ReplicationController ensures", "rolling update"),
     "The source covers replica count but does not document a maximum-extra-pods rollout setting on the legacy controller."),
    ("python-argparse", "https://docs.python.org/3/library/optparse.html",
     "insufficient_indexed_evidence", ("more opinionated alternative to optparse", "OptionParser"),
     "This page documents a different parser API and points to argparse without showing the requested mandatory subparsers."),
    ("release-image", "https://docs.docker.com/dhi/how-to/use",
     "verified_positive", ("build stages", "COPY --from", "compilers"),
     "The example uses separate build and runtime images and copies the compiled app into the latter."),
    ("matrix-limit", "https://docs.github.com/en/actions/using-jobs/using-a-matrix-for-your-jobs",
     "verified_positive", ("strategy.matrix", "strategy.max-parallel"),
     "This alternate URL documents both matrix generation and the parallelism cap."),
    ("matrix-limit", "https://docs.github.com/en/actions/using-workflows/workflow-syntax-for-github-actions",
     "verified_positive", ("strategy.matrix", "strategy.max-parallel"),
     "The workflow syntax reference has both controls in the same job strategy."),
    ("per-iteration-var", "https://go.dev/doc/faq",
     "verified_positive", ("addressed in Go 1.22", "each iteration"),
     "The FAQ gives the version of the change and explains the prior shared loop variable."),
    ("per-iteration-var", "https://go.dev/doc/go1.21",
     "verified_partial", ("LoopvarExperiment", "language change"),
     "The preceding release points to the opt-in experiment, which is distinct from the Go 1.22 language change."),
    ("ttl-read", "https://redis.io/docs/latest/commands/ttl",
     "incompatible", ("TTL in seconds", "returns -2"),
     "It differentiates a missing key, but TTL itself reports seconds. A link to PTTL does not change its own return unit."),
    ("ttl-read", "https://redis.io/docs/latest/commands/pexpiretime",
     "incompatible", ("absolute Unix expiration timestamp", "if the key does not exist"),
     "The return value uses milliseconds and differentiates missing keys, but it is an absolute time, not the remaining TTL."),
    ("ttl-write", "https://redis.io/docs/latest/commands/pexpireat",
     "incompatible", ("Unix time", "milliseconds"),
     "This command sets an actual wall-clock expiration time, rather than a duration relative to now."),
    ("wal-readers", "https://www.sqlite.org/c3ref/wal_checkpoint_v2.html",
     "verified_partial", ("database readers or writers", "checkpoint"),
     "The interface documents concurrent checkpoint behavior, while the WAL guide explains enabling WAL for reader/writer concurrency."),
    ("cancel-query", "https://go.dev/doc/database",
     "insufficient_indexed_evidence", ("deadline", "Canceling in-progress operations"),
     "The indexed overview describes deadline propagation and links to a subpage. No actual QueryContext call is shown in this parent."),
    ("matrix-experiment", "https://docs.github.com/en/actions/using-workflows/workflow-syntax-for-github-actions",
     "verified_positive", ("jobs.<job_id>.strategy.fail-fast", "jobs.<job_id>.continue-on-error"),
     "The job syntax describes conditional continuation and cancellation of other matrix jobs."),
    ("reusable-workflow", "https://docs.github.com/en/actions/using-workflows/workflow-syntax-for-github-actions",
     "verified_positive", ("on.workflow_call", "on.workflow_call.inputs"),
     "This alternate source documents callable workflow jobs with declared inputs."),
    ("upload-build", "https://docs.github.com/en/actions/tutorials/build-and-test-code/python",
     "verified_partial", ("upload-artifact", "archive test results"),
     "The tutorial covers upload of test results. The indexed sections do not explain choosing a retention period."),
    ("config-file-updates", "https://kubernetes.io/docs/concepts/configuration/configmap",
     "verified_positive", ("mounted as data volumes", "eventually updated"),
     "The recommendation describes mounted ConfigMaps and explains updates, with a subPath exception."),
    ("unready-eviction", "https://kubernetes.io/docs/tasks/administer-cluster/safely-drain-node",
     "verified_positive", ("AlwaysAllow Unhealthy Pod Eviction", "respecting the PodDisruptionBudget"),
     "The drain guide describes allowing unhealthy pod eviction while respecting an existing disruption budget."),
    ("host-files", "https://kubernetes.io/docs/concepts/storage/volumes",
     "ambiguous_scope", ("hostPath volume mounts", "This manifest mounts /data/foo"),
     "The dialogue does not name Docker. A Kubernetes hostPath solution may be relevant under the stated constraints."),
    ("repeat-parameterized", "https://www.sqlite.org/cintro.html",
     "ambiguous_scope", ("sqlite3_prepare_v2", "sqlite3_bind", "sqlite3_finalize"),
     "The dialogue does not name Go. SQLite's C interface is a viable approach in a different language context."),
]


def main():
    parents, corpus_hashes = corpus()
    retrieval = load("experiments/learning/retrieval.json")
    if retrieval["corpus_sha256"] != corpus_hashes:
        raise ValueError("Review sources differ from the retrieval snapshot")
    predictions = {row["id"]: row for row in retrieval["predictions"]}
    output = []
    for sid, url, decision, anchors, explanation in DECISIONS:
        row = predictions[sid]
        if url not in row["urls"] or row["state_by_url"][url] != "unjudged":
            raise ValueError(f"{url} was not an unjudged top-50 alternative for {sid}")
        sections = [next((r["id"] for r in parents[url] if anchor.casefold() in r["text"].casefold()), None)
                    for anchor in anchors]
        if not all(sections):
            raise ValueError(f"Indexed evidence missing for {sid}: {url}")
        output.append({"id": sid, "url": url, "retrieval_rank": row["urls"].index(url) + 1,
                       "judgment": decision, "evidence_sections": sections, "explanation": explanation})
    write("experiments/learning/open_source_spot_review.json", {"scope": "Targeted source review by the experiment author. Frozen benchmark labels were not changed.",
                                                                "corpus_sha256": corpus_hashes, "cases": output})


if __name__ == "__main__":
    main()
