"""Author paired requirement reversals and scoped impossibility cases over real documents."""

from src.completion import DATA, OUT, technical_assets
from src.completion_eval import DIAGNOSTICS
from src.evidence_context import choose_context
from src.optimization_retrieval import corpus
from src.pilot import load, write
from src.qwen_research import representation
from src.scaling_retrieval import version_alias

DOCKER = "https://docs.docker.com/"
REDIS = "https://redis.io/docs/latest/commands/"
GO = "https://go.dev/doc/"
SQLITE = "https://www.sqlite.org/"
GITHUB = "https://docs.github.com/en/actions/"
PYTHON = "https://docs.python.org/3/library/"

# Each pair retains the same candidates and presentation. The second speaker changes one essential requirement.
PAIRS = [
    ("container-storage", "For this Docker container, use one mount for a working directory.",
     (DOCKER+"engine/storage/tmpfs", ("memory", "removed"),
      "Keep its data in RAM and discard it when the container stops.",
      "The contents can vanish at shutdown, but the working directory should be memory-backed."),
     (DOCKER+"engine/storage/bind-mounts", ("host", "read-only"),
      "Connect it to the existing directory on the host so the host retains the data."),
     [DOCKER+"storage/volumes"],
     "Make this very mount keep its authoritative contents only in memory and also preserve those contents across stops in the existing host directory."),
    ("redis-expiry", "Read timing information for one Redis key. Return it in milliseconds with one direct command.",
     (REDIS+"pttl", ("milliseconds", "-2"),
      "Give me the remaining duration relative to the current time.",
      "Measure how long until the key expires, in milliseconds from now."),
     (REDIS+"pexpiretime", ("absolute", "milliseconds"),
      "Give me the absolute Unix time at which this key will expire."),
     [REDIS+"ttl", REDIS+"pexpire"],
     "The same single unwrapped integer must denote the absolute UTC expiry timestamp and the time remaining relative to now."),
    ("sqlite-conflict", "A SQLite table has a unique key. Handle collisions directly in the insert.",
     (SQLITE+"lang_upsert.html", ("do update", "excluded"),
      "On collision update the existing row with the would-be inserted value and keep its row identity.",
      "On a duplicate preserve the existing row and update it from the incoming row."),
     (SQLITE+"lang_conflict.html", ("replace", "deletes"),
      "On collision delete the conflicting row and perform the new insert."),
     [SQLITE+"foreignkeys.html"],
     "On the same collision, preserve the original row identity and also delete that exact original row before replacing it."),
    ("go-driver", "Use a Go database/sql interface for these reads. Keep the call-site resource handling correct.",
     (GO+"database/prepared-statements", ("prepare", "close"),
      "Prepare a reusable statement and clean it up after repeated executions.",
      "Set up the repeated statement just once and close it when the batch is done."),
     (GO+"database/cancel-operations", ("querycontext", "withtimeout"),
      "The query must carry the HTTP request context and inherit its cancellation and timeout."),
     [GO+"database/querying", GO+"database/manage-connections"],
     None),
    ("workflow-trigger", "I need a GitHub Actions validation workflow. Choose one invocation style with typed inputs.",
     (GITHUB+"managing-workflow-runs/manually-running-a-workflow", ("workflow_dispatch", "inputs"),
      "A person should launch it on demand from the repository UI.",
      "It should be runnable by an operator, with inputs chosen at launch."),
     (GITHUB+"how-tos/reuse-automations/reuse-workflows", ("workflow_call", "inputs"),
      "Another workflow should call it as a reusable workflow and pass values."),
     [GITHUB+"using-workflows/events-that-trigger-workflows"],
     None),
    ("python-parser", "We need one documented stdlib API for a Python CLI and have two candidate modules in the design.",
     (PYTHON+"argparse.html", ("add_subparsers", "required"),
      "Require a named subcommand and assign that subcommand its own set of arguments.",
      "The application must have mandatory subcommands, each with separate flags."),
     (PYTHON+"optparse.html", ("optionparser", "add_option"),
      "Keep the exact legacy OptionParser interface so existing code using add_option can remain unchanged."),
     [PYTHON+"getopt.html"],
     "Keep exactly the legacy OptionParser interface and require native argparse subparsers in that same parser object without an adapter."),
]


def main():
    parents, hashes = corpus()
    dataset, docs = technical_assets()
    training = {version_alias(docs[doc]["url"].split("#")[0]) for case in dataset["train"]
                for doc in case["candidate_ids"]}
    contrast, compatibility, protocols, rejected = [], [], [], []
    for family, topic, first, second, distractors, impossible in PAIRS:
        a, aa, q1, paraphrase = first
        b, bb, q2 = second
        ids = [url for url in [a, b, *distractors] if url in parents]
        if not {a, b} <= set(ids) or {version_alias(a), version_alias(b)} & training:
            rejected.append(family)
            continue
        evidence = {}
        for url, anchors in ((a, aa), (b, bb)):
            evidence[url] = [next((r["id"] for r in parents[url] if term.casefold() in r["text"].casefold()), None)
                             for term in anchors]
        if any(not all(bits) for bits in evidence.values()):
            rejected.append(family)
            continue

        # The reranker sees the same passage for a source in every direction of this pair.
        neutral = f"Dana: {topic}"
        texts = [choose_context({"title": parents[url][0]["title"], "text": "\n\n".join(r["text"] for r in parents[url])},
                                neutral, diversified=True, budget=2100) for url in ids]
        alternatives = (("a", q1, a), ("b", q2, b), ("paraphrase", paraphrase, a))
        for suffix, request, positive in alternatives:
            query = f"Dana: {topic}\nNoa: {request}"
            rendered, = representation(query, "consolidated")
            row = {"id": f"{family}-{suffix}", "family": family, "split": "contrast", "query": rendered,
                   "answerable": True, "positives": [positive], "ids": ids, "texts": texts,
                   "states": {url: {"state": "positive" if url == positive else
                                    "incompatible" if impossible and url in {a, b}
                                    else "unjudged", "coverage": 1. if url == positive else None} for url in ids}}
            contrast.append(row)
            if impossible and suffix != "paraphrase":
                compatibility.append({**row, "split": "compatibility"})
        if impossible:
            rendered, = representation(f"Dana: {topic}\nJo: {impossible}", "consolidated")
            compatibility.append({"id": f"{family}-impossible", "family": family, "split": "compatibility", "query": rendered,
                                  "answerable": False, "positives": [], "ids": ids, "texts": texts,
                                  "states": {url: {"state": "incompatible", "coverage": None} for url in ids}})
        protocols.append({"family": family, "background": topic, "original": q1, "reversal": q2,
                          "paraphrase": paraphrase, "no_answer": impossible, "sources": evidence})

    former = load("data/raw/learning_evaluation_plan.json")
    impossible = [row for row in former["fixed"] if not row["answerable"]]
    for row in impossible:
        compatibility.append({**row, "split": "compatibility"})
        matching = [r for r in former["fixed"] if r["family"] == row["family"] and r["answerable"]]
        for candidate in matching[:2]:
            if candidate["id"] not in {r["id"] for r in compatibility}:
                compatibility.append({**candidate, "split": "compatibility"})
    write(DIAGNOSTICS, {"corpus_sha256": hashes, "contrast": contrast, "compatibility": compatibility})
    write(DATA / "diagnostic_protocol.json", {"status": "Authored fixed-pool diagnostic. Independent human judgments pending.",
                                               "cases": protocols, "rejected": rejected})
    write(OUT / "diagnostics_manifest.json", {"reversal_pairs": len(contrast)//3, "compatibility_cases": len(compatibility),
                                              "no_answer": sum(not r["answerable"] for r in compatibility)})
    print(len(contrast)//3, len(compatibility), rejected)


if __name__ == "__main__":
    main()
