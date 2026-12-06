# Corpus audit

The complete Dev Knowledge Base census and tokenizer-budget evidence audit extend the sampled statistics below. [Revised corpus results](review_response.md)

## Dev Knowledge Base

The viewer reports **426,107 train** and **1,000 test** rows. A fixed-seed sample drew ten non-overlapping windows of 30 rows per split. Equal window counts overrepresent test relative to the release. These frequencies characterize the sample. The nine source fields are title, source, URL, category, language, content, chunk ID, chunk length and last updated. [Dataset card](https://huggingface.co/datasets/nuhmanpk/dev-knowledge-base) · [Raw audit statistics and examples](../experiments/audit/devbase.json)

| Sample measurement | Value |
|---|---:|
| Rows and unique URLs | 600 and 502 |
| Sources and categories | 64 and 11 |
| URLs present in both sampled splits | 42 |
| Multi-row URL groups and groups with internal chunk ID gaps | 59 and 56 |
| Normalized exact duplicate excess rows | 24 |
| Same-source nonidentical trigram sets with Jaccard ≥ 0.85 | 9 pairs |
| Characters min, median, 95th percentile, max | 155, 800, 800, 800 |
| Code-like regex matches | 124 |

Internal gaps are expected in a row sample. Test selected complete URL groups against the upstream pages before relying on reconstruction. Timestamps fell within about 54 minutes on March 23, 2026 and cannot identify upstream versions. The code-like count is a proxy that includes prose containing code. For example, a Redis time-series excerpt starts mid-TSInfo example. An incidental pgvector mention came from another product's content.

| Technology | Content matches | Source or hostname matches |
|---|---:|---:|
| Random Forest | 0 | 0 |
| Scikit-learn | 7 | 4 |
| XGBoost | 4 | 4 |
| LightGBM | 0 | 0 |
| PostgreSQL | 15 | 5 |
| pgvector | 1 | 0 |
| Redis | 18 | 34 |
| Qdrant | 6 | 7 |
| Transformers | 1 | 17 |
| Ollama | 3 | 0 |
| vLLM | 3 | 0 |

A zero means the sample was silent. The dataset card lists LightGBM, Ollama and vLLM as sources. Its MIT license label describes the aggregate. Maintain an upstream attribution, terms and version ledger before ingestion or redistribution. The pilot includes the original [scikit-learn BSD notice](../data/notices/scikit-learn.txt) and [pgvector PostgreSQL License](../data/notices/pgvector.txt).

## Representation experiment

The 24-document seed contains official estimator docstrings and pgvector README sections from pinned commits. Across 18 positive scenario–document pairs, the full parent preserved all selected evidence in 18, a single 800-character chunk in 4, a single paragraph-based section in 7, the best two BM25-ranked parent sections in 13, and the first 2,000 characters in 6. Single chunk and section numbers are upper bounds using the window that retains the most evidence. The top-two calculation uses the discussion alone. The 800-character chunks were simulated on the official source text. The full parent has no token limit in this diagnostic. [Representation data](../experiments/audit/representations.json)

**Initial corpus decision.** Index versioned sections with parent IDs. Aggregate candidates by parent and rerank with supporting context under measured token budgets. Check that the selected evidence supports one compatible configuration. Keep Dev Knowledge Base for source discovery and a later reconstruction comparison.

![FreshStack coverage and seed-corpus evidence retention](corpus_coverage.png)

## FreshStack

The audit read all five pinned query Parquet files and a Godot corpus record. Query records include IDs, question and answer text, metadata and nuggets with relevant and non-relevant corpus IDs. Corpus records contain an ID, text and metadata with byte offsets and a URL. The sampled Godot item is a repository license chunk. Completeness below uses the intersection of observed positive judgments across all nuggets. [Official release](https://huggingface.co/datasets/freshstack/queries-oct-2024) · [Audit data](../experiments/audit/freshstack.json)

| Topic | Queries | Nuggets | A chunk covers all nuggets | A chunk covers exactly one fewer |
|---|---:|---:|---:|---:|
| Angular | 129 | 417 | 77 | 86 |
| Godot | 99 | 325 | 61 | 52 |
| LangChain | 203 | 639 | 128 | 140 |
| Laravel | 184 | 552 | 115 | 119 |
| YOLO | 57 | 198 | 30 | 39 |
| **Total** | **672** | **2,131** | **411** | **436** |

The coverage columns can overlap. Of 672 questions, 581 had a positive chunk for one nugget explicitly judged non-relevant for another. That judgment does not establish contradiction. Set coverage is informative for the 261 questions without a known complete chunk. Preserve the official split for transfer, exclude overlapping source families from training, and keep the CC BY-SA 4.0 attribution and relevant original terms.

## ProCIS

HTTP range reads recovered records from train, dev, future-dev, test and Wikipedia using 601,958 bytes of a 5.37 GB archive. Each conversation contains a post, ordered thread and target Wikipedia article names. The test introduces graded article judgments and evidence comments. Wikipedia rows contain IDs, contents and article names. The train sample includes a duplicate-links discussion linked to Levenshtein distance. The first test example concerns Michael Jackson. This deterministic prefix sample cannot estimate how often participants express complementary requirements. [Audit data](../experiments/audit/procis.json) · [Official schema and warning](https://github.com/algoprog/ProCIS)

The official npDCG code discounts retrieval by position and delay from the earliest relevant turn and normalizes against ideal ranking. The original classifier included the triggering comment during training. CollectiveIR's [prefix helper](../src/procis.py) stops before the target and withholds relevance metadata. The public checkpoints are listed upstream and runtime compatibility remains unverified. [Official metrics](https://github.com/algoprog/ProCIS/blob/9b8bd6754eb9a8a20cbc7b2b6720fb16256dbec3/metrics.py) · [Leakage fix](https://github.com/algoprog/ProCIS/commit/e06ee5205298d25bd90dce5ae22176146a405fba)

Start the original augmentation study with a few hundred seeded eligible threads, grouped by Reddit root and article family, with a common Wikipedia pool and equal training budgets. Use the official relevance task and a separately judged collective-coverage challenge set.
