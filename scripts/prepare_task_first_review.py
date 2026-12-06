"""Prepare unjudged task-first development drafts and retrieval shortlists."""

import json
from collections import Counter, defaultdict

from src.pilot import ROOT, load, write
from src.qwen_research import representation
from src.scaling_retrieval import OUT, SectionBM25, page_key, parent_ranking

TASKS = (
    ("numpy", "Maya: Our archive arrives as two arrays of sample rows from different instruments.\n"
     "Sam: Join them along an existing row axis. The remaining dimensions match.\n"
     "Maya: I suggested inferring the output dtype earlier, but the receiving buffer is already allocated so the shape must work with that buffer."),
    ("numpy", "Dana: We have duplicate coordinates in a table and need the distinct rows, not distinct scalar values.\n"
     "Amir: Keep a way to map every original row back to its group. Leave original order out of scope."),
    ("python", "Lee: We run short background jobs through an executor and must stop queued work during shutdown.\n"
     "Jo: Let jobs already running finish. The shutdown option should cancel work that has not started.\n"
     "Lee: The service runs Python 3.11."),
    ("python", "Noa: A consumer is reading bytes from an asyncio stream.\n"
     "Maya: We can wait for a delimiter, but if it is missing the application needs a bounded read and a recoverable error."),
    ("kubernetes", "Lior: The nightly importer must not overlap a previous occurrence.\n"
     "Dana: The business schedule follows a named local timezone, even if the control plane clock is UTC.\n"
     "Lior: I mentioned terminating the older run before; skip the new one instead. Keep missed-run behavior explicit."),
    ("kubernetes", "Dana: The batch worker processes numbered shards and should be able to identify its own shard.\n"
     "Noa: Treat several retries of one shard independently from the retries for another shard. Can we find the version where that policy is supported?"),
    ("postgresql", "Ari: Our reporting query sorts by a mixed direction on two columns.\n"
     "Sam: Match the order without sorting in memory. We also need the NULL position to be explicit for the secondary column."),
    ("postgresql", "Noa: We import append-only measurements with timestamp values roughly following physical order.\n"
     "Dana: The index must remain compact. Require pruning of ranges by inspecting stored summaries, with control over how many pages each summary covers."),
    ("docker", "Jo: We build the same service for two CPU architectures and publish one image name.\n"
     "Maya: Keep secret credentials out of build arguments and image layers. The build needs a temporary secret only for dependency download."),
    ("django", "Sam: Two requests may try to update the same reservation row at once.\n"
     "Ari: We want to lock the selected row inside a transaction. If another transaction holds the lock, fail immediately. Please document database backend differences."),
    ("sqlite", "Lior: Audit records contain an array of items inside JSON.\n"
     "Dana: We need a row per immediate array element and its key or index. Do not recursively expand elements nested below that array."),
    ("redis", "Jo: The queue workers share a group, and some suppliers append to multiple streams.\n"
     "Sam: Block while there are no new deliveries and cap the work returned to one worker. Retain the consumer identity for recovery."),
)


def main():
    with (ROOT / "data/raw/broad_devbase_sections.jsonl").open(encoding="utf-8") as stream:
        sections = {row["id"]: row for row in map(json.loads, stream)}
    official = ROOT / "data/raw/official_supplement_sections.jsonl"
    if official.exists():
        with official.open(encoding="utf-8") as stream:
            sections.update({row["id"]: row for row in map(json.loads, stream)})
    rows = []
    for i, (source, dialogue) in enumerate(TASKS, 1):
        candidates = {d: row for d, row in sections.items() if row["source"] == source}
        index = SectionBM25({d: row["title"] + "\n" + row["text"] for d, row in candidates.items()})
        query, = representation(dialogue, "consolidated")
        retrieved = parent_ranking(index.score(query), candidates, 10)
        rows.append({"id": f"development-draft-{i:02}", "domain": source, "conversation": dialogue,
                     "candidate_urls": [candidates[d]["url"] for d in retrieved],
                     "review": {"essential_requirements": None, "candidate_judgments": None, "revised_turns": None}})
    write("data/scaling/blind_task_first_development.json", {"cases": rows,
          "status": "Project-generated development drafts awaiting review. Outside all scored datasets."})
    indexed_urls = {page_key(row["url"]) for row in sections.values()}
    original = load("data/next_milestone/scenario_proposals.json")["cases"]
    availability = defaultdict(Counter)
    for row in original:
        counts = availability[row["source"]]
        urls = {page_key(ref["url"]) for ref in row["candidate_refs"]}
        counts["proposals"] += 1
        counts["candidate_urls"] += len(urls)
        counts["mapped_candidate_urls"] += len(urls & indexed_urls)
        counts["every_candidate_mapped"] += urls <= indexed_urls
        counts["at_least_four_mapped"] += len(urls & indexed_urls) >= 4
    write(OUT / "proposal_coverage.json", {"count": len(original), "by_source": availability,
          "status": "Canonical URL coverage only. No candidate relevance inferred."})


if __name__ == "__main__":
    main()
