"""Inspect the official MultiConIR v2 retrieval schema without downloading its corpus."""

import json
from urllib.request import urlopen

from scripts.audit import viewer
from src.milestone import OUT
from src.pilot import write

DATASET = "Lux1997/MultiConIR_v2"
REVISION = "8091a3be52f21b61ea61b0185875baffa0da7246"


def main():
    sources = viewer("splits", dataset=DATASET)["splits"]
    parts = {}
    for split in ("corpus", "queries", "qrels"):
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/Books/{split}.jsonl"
        with urlopen(url, timeout=20) as response:
            rows = [json.loads(response.readline()) for _ in range(3)]
        parts[split] = {
            "fields": list(rows[0]),
            "examples": [{key: value if isinstance(value, (int, float)) else str(value)[:100]
                          for key, value in row.items()} for row in rows],
        }
    write(OUT / "multiconir_sample.json", {"dataset": DATASET, "revision_at_inspection": REVISION,
          "domains": sorted({s["config"] for s in sources}), "books": parts,
          "role": "External multi-condition ranking diagnostic. No multiparty technical labels."})


if __name__ == "__main__":
    main()
