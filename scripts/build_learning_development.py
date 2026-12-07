"""Author development requests before model scoring and verify anchors in the frozen corpus."""

import hashlib
import re
from collections import Counter

from src.optimization_retrieval import corpus
from src.pilot import load, write
from src.scaling_retrieval import version_alias
from src.accuracy_train import inputs

# The requirement turns are authored requests. Anchors identify evidence in the indexed
# snapshot, rather than words the model is required to predict.
TASKS = {
    "docker": [
        ("release-image", "docs.docker.com/build/building/multi-stage", ("from", "copy --from"),
         "The Go build needs a compiler and its whole toolchain, but release images keep growing.",
         "Keep compilation in a separate build stage.", "Ship only the compiled binary in a different final stage."),
        ("debug-target", "docs.docker.com/build/building/multi-stage", ("target", "debug"),
         "The release image is fine. I only need to reproduce a failure during the intermediate build.",
         "Let me build up to a named intermediate stage.", "Leave the later production stage out of this local build."),
        ("remote-context", "docs.docker.com/build/concepts/context", ("git", "context"),
         "Our Dockerfile depends on files in a repo that the builder has not cloned.",
         "Use a remote Git source as the build context.", "Make the repository files available to COPY during the build."),
        ("filtered-context", "docs.docker.com/build/concepts/context", ("dockerignore", "exclude"),
         "I said we could move generated fixtures out of the repository. Keep them where they are.",
         "Exclude the fixture directory when transmitting the build context.", "Keep that exclusion under version control next to the build definition."),
        ("volatile-scratch", "docs.docker.com/engine/storage/tmpfs", ("memory", "removed"),
         "An intermediate file holds a derived report. The report can be regenerated.",
         "Mount the writable working directory in host memory.", "Drop the files when the container stops."),
        ("host-files", "docs.docker.com/engine/storage/bind-mounts", ("host", "read-only"),
         "I already have the fixture files in a specific host directory. The container reads them for a test.",
         "Mount that exact directory inside the container.", "Prevent writes back to my host checkout."),
        ("image-preseed", "docs.docker.com/storage/volumes", ("volume", "pre-populat"),
         "The image already ships starter files at a data path and I want them on a persistent disk.",
         "Connect an initially empty managed volume there.", "Keep the starter contents present on the first run of the service."),
        ("mount-ownership", "docs.docker.com/reference/compose-file/volumes", ("external", "name"),
         "The platform team created a shared volume before this Compose project existed.",
         "Reference that pre-existing volume without asking Compose to create it.", "Set the actual lookup name independently of our local service name."),
    ],
    "github-actions": [
        ("matrix-limit", "docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/run-job-variations", ("matrix", "max-parallel"),
         "Our CI must test a combination of three operating systems and two language versions.",
         "Use the workflow configuration to expand the combinations.", "Cap how many variants can run at once because they share a test service."),
        ("matrix-experiment", "docs.github.com/en/actions/using-jobs/using-a-matrix-for-your-jobs", ("fail-fast", "continue-on-error"),
         "The beta runtime is allowed to fail. The stable versions still have to pass.",
         "Mark only experimental matrix entries as allowed to fail.", "Retain early cancellation when a required matrix entry fails."),
        ("job-output", "docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/pass-job-outputs", ("outputs", "needs"),
         "The compile job computes a release name, then publishes it for a second GitHub Actions job.",
         "Pass the value through job-level outputs.", "Make the consuming job wait for the producer and read its output."),
        ("reusable-workflow", "docs.github.com/en/actions/how-tos/reuse-automations/reuse-workflows", ("workflow_call", "inputs"),
         "We have the same multi-job build in different repositories. A shared step is too small.",
         "Move the jobs into a workflow another workflow can call.", "Make the release target a declared input that the caller supplies."),
        ("upload-build", "docs.github.com/en/actions/using-workflows/storing-workflow-data-as-artifacts", ("upload-artifact", "retention"),
         "Please keep each integration log available to the QA team after CI finishes.",
         "Upload the log as an artifact from the workflow run.", "Specify how long the artifact is retained for inspection."),
        ("dispatch-parameters", "docs.github.com/en/actions/managing-workflow-runs/manually-running-a-workflow", ("workflow_dispatch", "inputs"),
         "We previously wanted a scheduled validation. Now operations need to start it explicitly from GitHub.",
         "Enable the manual workflow event.", "Let the operator provide a parameter when launching the run."),
        ("workflow-runner", "docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/use-in-a-workflow", ("runs-on", "labels"),
         "The render job needs our own build machine and must select the one with appropriate hardware.",
         "Use a workflow job to select a self-hosted runner.", "Filter that runner by its assigned labels."),
    ],
    "go-versions": [
        ("per-iteration-var", "go.dev/doc/go1.22", ("iteration", "loop variables"),
         "Our closures keep the loop variable, and older builds reused one variable across iterations.",
         "Identify the Go release that gave each loop iteration its own variable.", "We need the version-specific semantics for our language upgrade."),
        ("range-integer", "go.dev/doc/go1.22", ("range", "integers"),
         "We are allowed to depend on Go 1.22 for this service, and I need five numbered repetitions.",
         "Use the new range form over an integer.", "Find the versioned language notes for that iteration feature."),
        ("range-iterator", "go.dev/doc/go1.23", ("range", "iterator"),
         "The helper yields values on demand and there is no slice to range over.",
         "Explain the Go 1.23 syntax for a range loop over an iterator function.", "Use the release-specific reference because the older worker image cannot compile it."),
        ("builtin-minmax", "go.dev/doc/go1.21", ("min", "max"),
         "This is a Go 1.21 binary and we keep importing packages merely to get the smaller of two numbers.",
         "Find the release that added the built-in minimum and maximum.", "Use the language built-ins on ordered inputs."),
    ],
    "go-database": [
        ("cancel-query", "go.dev/doc/database/cancel-operations", ("withtimeout", "querycontext"),
         "The report handler returns after its HTTP request is canceled, but the query keeps going.",
         "Give the database operation a deadline derived from its context.", "Use a database query method that accepts that context."),
        ("tx-rollback", "go.dev/doc/database/execute-transactions", ("commit", "rollback"),
         "We debit an inventory count and insert an order. I don't want either half committed alone.",
         "Run both statements using the same transaction handle.", "Roll it back on errors and commit only after both statements succeed."),
        ("idle-connections", "go.dev/doc/database/manage-connections", ("setmaxopenconns", "setmaxidleconns"),
         "The pool is creating too many database connections under load, then leaves plenty lingering.",
         "Put a hard cap on open database connections.", "Set a separate limit on how many idle connections are retained."),
        ("repeat-parameterized", "go.dev/doc/database/prepared-statements", ("prepare", "close"),
         "The same statement gets used with many account IDs in a loop.",
         "Prepare it once and reuse it with bound parameters.", "Give us the cleanup call for the prepared statement."),
        ("rows-errors", "go.dev/doc/database/querying", ("rows.close", "rows.err"),
         "The query returns many records and we stream them into a small buffer.",
         "Close the rows resource when the function finishes.", "Check for an error from iteration even after the loop ends."),
        ("zero-or-one", "go.dev/doc/database/querying", ("queryrow", "errnorows"),
         "Our lookup is by a unique key. The record may not exist.",
         "Use a single-row query API.", "Ensure a missing row is distinguished from a successful scan."),
    ],
    "redis-stream-free": [
        ("ttl-read", "redis.io/docs/latest/commands/pttl", ("millisecond", "-2"),
         "The dashboard needs to show how long a Redis key has before expiring.",
         "Read the remaining time in milliseconds without changing it.", "Distinguish a missing key from a key without an expiry."),
        ("ttl-write", "redis.io/docs/latest/commands/pexpire", ("millisecond", "gt"),
         "The initial TTL was too short. We need to change the server-side expiry.",
         "Set a relative expiration in milliseconds.", "Only extend the existing expiry when the new time is greater."),
        ("read-slice", "redis.io/docs/latest/commands/lrange", ("negative", "inclusive"),
         "The Redis list stores events in order and I need the tail for a report.",
         "Allow negative indexes relative to the end of the list.", "Use an inclusive end index while reading without removing items."),
        ("pop-count", "redis.io/docs/latest/commands/lpop", ("count", "first"),
         "The last script copied elements but left them in the work queue. Now the consumer must remove them.",
         "Remove entries starting from the head of a Redis list.", "Allow a count so a single invocation can return several removed entries."),
        ("keys-at-once", "redis.io/docs/latest/commands/mget", ("nil", "keys"),
         "We already know the Redis keys for the selected rows and just need their string values.",
         "Read multiple keys in the same command.", "Preserve a missing-value slot in the reply for a nonexistent key."),
        ("bit-read", "redis.io/docs/latest/commands/bitfield_ro", ("get", "read-only"),
         "We packed small numeric counters into a Redis string, so reading the whole object is wasteful.",
         "Extract a fixed-width integer from a bit offset.", "Use the read-only form because the read runs against a replica."),
    ],
    "sqlite-transactions": [
        ("wal-readers", "www.sqlite.org/wal.html", ("readers", "checkpoint"),
         "Our desktop tool performs updates while another window reads the same database.",
         "Use a mode that lets readers and a writer proceed concurrently.", "Explain when the accumulated log gets checkpointed."),
        ("sqlite-timeout", "www.sqlite.org/c3ref/busy_timeout.html", ("milliseconds", "sqlite_busy"),
         "When a second connection has the database locked, we currently fail immediately.",
         "Install SQLite's built-in busy timeout in milliseconds.", "Show what result occurs when the wait expires."),
        ("sqlite-fk", "www.sqlite.org/foreignkeys.html", ("pragma foreign_keys", "connection"),
         "The imported schema has references but our test inserts unexpected orphan rows.",
         "Enable foreign key enforcement for each fresh connection.", "Check it using SQLite's own pragma."),
        ("sqlite-upsert", "www.sqlite.org/lang_upsert.html", ("on conflict", "excluded"),
         "A record may already exist when we import its latest score.",
         "Update the existing row in the same insert statement on a uniqueness conflict.", "Use the rejected candidate row's score as the replacement value."),
        ("sqlite-partial", "www.sqlite.org/partialindex.html", ("where", "unique"),
         "Old records should have no effect on uniqueness for names in current records.",
         "Build the index over only rows that meet a predicate.", "Enforce uniqueness among the indexed rows."),
        ("sqlite-windows", "www.sqlite.org/windowfunctions.html", ("partition by", "row_number"),
         "The export lists all observations and we need a sequence number per sensor.",
         "Avoid collapsing the lines into grouped results.", "Restart the row numbering within each sensor partition."),
        ("foreign-key-deferred", "www.sqlite.org/foreignkeys.html", ("deferrable initially deferred", "commit"),
         "The import loads the child before the corresponding parent within one transaction.",
         "Declare the foreign key as deferred.", "Check its validity when the transaction commits."),
    ],
    "kubernetes-specialized": [
        ("job-deadline", "kubernetes.io/docs/concepts/workloads/controllers/job", ("activedeadlineseconds", "backofflimit"),
         "A Kubernetes batch attempt should have a fixed total runtime even when it retries.",
         "Set a deadline on the whole Job.", "Document its relationship to the retry limit."),
        ("cron-overlap", "kubernetes.io/docs/concepts/workloads/controllers/cron-jobs", ("concurrencypolicy", "startingdeadlineseconds"),
         "The scheduled maintenance must not start a second run while a first run is active.",
         "Configure overlap handling for one CronJob.", "Also set how late a scheduled execution may start."),
        ("config-file-updates", "kubernetes.io/docs/tutorials/configuration/updating-configuration-via-a-configmap", ("configmap", "volume"),
         "Our team wanted the settings in environment variables. The app can read a mounted file instead.",
         "Expose the configuration values through a Kubernetes-mounted file.", "Use the mechanism that can refresh the file after the configuration object changes."),
        ("traffic-backends", "kubernetes.io/docs/concepts/services-networking/endpoint-slices", ("endpointslice", "address"),
         "The controller watches service backend addresses, and a service can have more than one address family.",
         "Watch the Kubernetes object that groups backend endpoints.", "Use its address type to distinguish IP address families."),
        ("unready-eviction", "v1-35.docs.kubernetes.io/docs/concepts/workloads/pods/disruptions", ("unhealthy", "eviction"),
         "The drain waits on pods that are already unhealthy. We still have an availability policy for healthy pods.",
         "Configure the budget to evict unhealthy pods during maintenance.", "Keep the availability budget for ordinary voluntary disruptions."),
        ("volume-reclaim", "kubernetes.io/docs/concepts/storage/persistent-volumes", ("reclaim", "retain"),
         "The report database is backed by a volume and the claim may be deleted in testing.",
         "Preserve the stored data after the claim is removed.", "Specify that decision on the persistent volume reclamation policy."),
        ("separate-egress", "kubernetes.io/docs/concepts/services-networking/network-policies", ("egress", "podselector"),
         "The analytics pods need a narrower network policy after deployment.",
         "Select only those pods with a label-based selector.", "Limit outbound connections without relying on an incoming rule."),
    ],
    "python-runtime": [
        ("python-argparse", "docs.python.org/3/library/argparse.html", ("add_subparsers", "required"),
         "The command line tool now has an import mode and a report mode, each with its own flags.",
         "Give each mode a separate argument parser.", "Make the user select a mode explicitly."),
        ("python-dataclass", "docs.python.org/3/library/dataclasses.html", ("default_factory", "frozen"),
         "Each data record should start with a new empty collection. We also want to restrict assignment to its fields.",
         "Use a separate factory per instance for the collection.", "Ask the data class decorator to reject field reassignment."),
        ("python-cache", "docs.python.org/3/library/functools.html", ("lru_cache", "cache_clear"),
         "The helper is called repeatedly with the same hashable inputs. We cannot keep every old result forever.",
         "Cache recent results with a configurable capacity.", "Provide a way to clear the cached entries after a refresh."),
        ("python-path", "docs.python.org/3/library/pathlib.html", ("parents", "resolve"),
         "We use filesystem objects rather than slicing strings. Paths may contain symbolic links.",
         "Resolve the path to a canonical absolute location.", "Walk the ancestors of that resolved path."),
        ("python-logging", "docs.python.org/3/library/logging.handlers.html", ("rotatingfilehandler", "backupcount"),
         "The process can write a lot of logs overnight. I only want a few backups on disk.",
         "Rotate the log when it reaches a configured size.", "Limit the number of retained backup files."),
        ("python-itertools", "docs.python.org/3/library/itertools.html", ("islice", "iterator"),
         "The records are generated lazily and there are too many to convert to a list.",
         "Take a slice-like subsequence from the iterator.", "Let us specify start, stop and optionally a step without collecting all inputs."),
    ],
}

NO_ANSWER = [
    ("volatile-host-file", "docker", "A Linux tmpfs mount stores data in memory and is removed when the container stops. A bind mount instead uses a host path.",
     "Lee: Use one Docker mount type for this directory. It has to be memory-backed and disappear on container stop.\nDana: It must also persist writes into this existing host directory across stops. We cannot add a second mount.",
     "docs.docker.com/engine/storage/tmpfs"),
    ("redis-opposed-expiry", "redis-stream-free", "The same proposed TTL cannot be strictly greater and strictly less than the same existing TTL at the moment of update.",
     "Dana: Update the Redis key only if the new TTL is strictly longer than its current TTL.\nJo: The very same successful update must only set a strictly shorter TTL. No intermediate change.",
     "redis.io/docs/latest/commands/pexpire"),
    ("go-tx-atomic-partial", "go-database", "A single committed transaction applies its statements as a unit. Rolling it back cannot also commit one of the included statements.",
     "Dana: Both writes must belong to one database transaction and roll back together on any error.\nLee: On an error in the second write the first must still be committed in that very same transaction. No second transaction or savepoint.",
     "go.dev/doc/database/execute-transactions"),
]


def folded(text):
    return " ".join(re.sub(r"[^\w]+", " ", text.casefold()).split())


def main():
    parents, hashes = corpus()
    _, prior_docs, _ = inputs(True)
    policy = load("data/raw/learning_expanded_v1.json")
    prior_docs.update(load("data/raw/learning_expanded_documents.json"))
    training_urls = {version_alias(prior_docs[doc]["url"].split("#")[0])
                     for case in policy["train"] for doc in case["candidate_ids"]}
    by_alias = {version_alias(url): url for url in parents}
    cases, rejected = [], []
    for family, rows in TASKS.items():
        for sid, host_path, anchors, context, first, second in rows:
            url = "https://" + host_path
            pages = [url] if host_path.startswith("v1-") else [url, by_alias.get(url)]
            matches = []
            for candidate in dict.fromkeys(pages):
                if candidate not in parents or version_alias(candidate) in training_urls:
                    continue
                pieces = [(r["id"], folded(r["text"])) for r in parents[candidate]]
                evidence = [next((part for part, text in pieces if folded(key) in text), None) for key in anchors]
                if all(evidence):
                    matches.append({"url": candidate, "sections": evidence})
            if not matches:
                rejected.append({"id": sid, "source": url, "expected_anchors": anchors})
                continue
            cases.append({"id": sid, "family": family, "queries": [f"Maya: {context}\nJo: {first}\nDana: {second}"],
                          "requirements": [first, second], "positive_ids": [m["url"] for m in matches],
                          "evidence": matches, "scope": "source_checked_open_reference"})
    for sid, family, reason, observed, reference in NO_ANSWER:
        reference = "https://" + reference
        if reference not in parents:
            raise ValueError(f"Missing no-answer source {reference}")
        cases.append({"id": sid, "family": family, "queries": [observed], "requirements": [],
                      "positive_ids": [], "incompatibility": reason, "reference": reference, "scope": "logical_no_answer"})
    output = {"status": "Predeclared development references. Unjudged documents have no relevance label.",
              "corpus_sha256": hashes, "counts": Counter(row["family"] for row in cases),
              "source_disjoint_from_technical_training": True, "rejected": rejected, "cases": cases}
    output["cases_sha256"] = hashlib.sha256(repr(cases).encode()).hexdigest()
    write("data/learning/development_open.json", output)
    print("open authored", len(cases), "rejected", len(rejected))
    for item in rejected:
        print(item)


if __name__ == "__main__":
    main()
