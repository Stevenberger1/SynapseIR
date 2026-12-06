# SynapseIR first controlled training experiment

**Decision: expand and review the corpus before scaling.** The three DeBERTa arms ran successfully, and their saved adapters reproduced all development scores. Conventional training improved partial-pair accuracy on this provisional set, while its Full Satisfaction@1 and nDCG fell. Balanced selection did not improve on coverage-aware training at rank one. Six training scenarios produced different choices under the two partial-negative samplers.

## Acquired data and its role

| Resource | Executed acquisition and use |
|---|---|
| Dev Knowledge Base | Read the pinned Parquet snapshot on the university worker. Reconstructed and deduplicated 418 versioned URL groups for an actual retrieval index: 58 scikit-learn, 180 PostgreSQL, and 180 Kubernetes. The upstream full census remains separate. A page version is recorded where its URL identifies one; the dataset revision and crawl timestamps are preserved for all rows. |
| Official profiles | Used the 24 pinned development seed documents, acquired BaggingClassifier at the pinned scikit-learn revision, and acquired six Kubernetes workload pages at the pinned 1.35 revision. Identifiers, license and required evidence offsets are retained. |
| ProCIS | Range-read real records from all four splits and the Wikipedia collection. Prepared a separate prefix-safe lexical baseline and matched augmentation examples. |
| MultiConIR and FreshStack | Streamed real examples of the MultiConIR v2 corpus, query and qrels schemas. FreshStack's prior official nugget-coverage audit remains the external evidence for sampler feasibility. Neither external benchmark entered the technical training pairs. |

[Dev Knowledge Base card](https://huggingface.co/datasets/nuhmanpk/dev-knowledge-base) · [Dev Knowledge Base manifest](../data/milestone/devbase_manifest.json) · [Pinned official sources](../data/milestone/source_documents.json) · [MultiConIR sample](../experiments/milestone/multiconir_sample.json) · [FreshStack audit](../experiments/audit/freshstack.json)

The technical training pairs use the official-source profiles. Dev Knowledge Base served as the broader retrieval index, with its other pages left unjudged. Across the 38 development queries, BM25 retrieved **92.1% of the known positives at rank 10** with 424 indexed parents, including the six official workload documents. Recall at 3, 5 and 50 was 73.7%, 81.6% and 100%, respectively. This experiment measures known-positive recall, and relevant background documents may exist. [Retrieval results](../experiments/milestone/devbase_retrieval.json)

## Dataset and interventions

The deterministic capability builder selected **57 training scenarios** across scikit-learn and pgvector and **38 provisional development scenarios** across five Kubernetes workload topics. Training scenarios have two seeded dialogue presentations and 33 have multiple known positives. Kubernetes candidate families never enter the technical training pools. Candidate documents are grouped before generating variants. Development scenarios reuse six documents and closely related requirement combinations, so the 38 outcomes are correlated. The final-test manifest is empty.

The ranking models used document context selected lexically from the discussion, without access to evidence offsets. Only **12/38** known positive case–document pairs retained all anchored evidence in those selected windows even before pair tokenization. That is a concrete limitation of the setup. The full-document BM25 baseline and fixed-passage BGE index see different document representations.

| Training control | Ordinary N1 | Coverage-aware N2 | Balanced N3 |
|---|---:|---:|---:|
| Updates | 38 | 38 | 38 |
| Ordered training pairs | 114 | 114 | 114 |
| Mean lexical score of selected negatives | 11.12 | 10.09 | 9.85 |
| Mean source-document word count | 1,006 | 982 | 964 |
| Time for updates, seconds | 7.50 | 7.37 | 7.44 |
| Peak allocated training memory, MiB | 6,096 | 6,094 | 6,094 |

All conditions used the same seed, initial scores, positives, dialogue variants, order, loss and steps. Two scenarios failed the lexical-score or length caliper. N2 and N3 match the missing-count and contradiction-count quotas within each case. Their realized lexical score and document lengths still differ slightly. N1 and N2 differed on 34 of 114 actual training pairs. N2 and N3 differed on **8 of 114**. The imbalance simulation independently reproduced the method's behavior: N2 omitted R1 in 273/400 selections, and N3 omitted each requirement exactly 100/400 times. The simulation deliberately provides selectable alternatives.

[Dataset](../data/milestone/scenarios.json) · [Split manifest](../data/milestone/splits.json) · [Blind review packet](../data/milestone/review_packet.json) · [Failure and co-occurrence statistics](../experiments/milestone/dataset_statistics.json) · [Simulation](../experiments/milestone/sampling_simulation.json)

## Ranking results

Full results on the identical six-document development pools. Pairwise accuracy is macro-averaged across the 21 cases with a known full and partial candidate. nDCG uses the six ranks that exist in each pool. The DeBERTa initial head is randomly initialized from the same seed for each condition, so its absolute performance is a starting-point diagnostic.

| Method | Full Satisfaction@1 | Partial-pair accuracy | nDCG@10 | Coverage@1 |
|---|---:|---:|---:|---:|
| BM25 | 19/38 | .667 | .794 | .618 |
| BGE | 14/38 | .817 | .738 | .412 |
| Qwen3-Reranker-0.6B | 31/38 | .810 | .925 | .864 |
| DeBERTa before training | 7/38 | .460 | .587 | .254 |
| DeBERTa, ordinary N1 | 6/38 | .516 | .573 | .259 |
| DeBERTa, coverage-aware N2 | 4/38 | .500 | .544 | .215 |
| DeBERTa, balanced N3 | 4/38 | .452 | .538 | .206 |

Prompted Qwen3-4B ran on a bounded, round-robin **10-case slice** covering all five topics. On those same cases, Full Satisfaction@1 was 8/10 for each Qwen model, 6/10 for BM25 and BGE, 2/10 for initial DeBERTa, and 0/10 for each trained DeBERTa arm. Prompted Qwen3-4B had nDCG .919, compared with .937 for the specialized Qwen reranker on that slice. Only two slice cases supported partial-pair accuracy. Qwen3-4B's generation and ranking run took 36.0 seconds and peaked at 7,794 MiB allocated. BGE took 1.83 seconds and Qwen3-Reranker 9.79 seconds on the 38 cases including load.

For example, balanced DeBERTa moved StatefulSet above DaemonSet for the request to run one monitor per eligible node and start one on join, losing both requirements. It also placed ReplicaSet above Job on a request for retry, parallel batch pods and successful completion. Three adapters were saved under `data/raw/milestone_adapters/` and each independently reloaded to reproduce all 228 development scores exactly. GPU verification ran on one RTX 3080 on the university worker.

[BM25 predictions](../experiments/milestone/bm25.json) · [BGE predictions](../experiments/milestone/bge.json) · [Qwen reranker predictions](../experiments/milestone/qwen-reranker.json) · [Prompted Qwen predictions](../experiments/milestone/qwen-4b.json) · [DeBERTa predictions and training schedules](../experiments/milestone/deberta.json) · [Adapter checksum and reload results](../experiments/milestone/deberta_adapters.json)

## Dialogue and review

Qwen3-4B generated four corresponding development dialogues. Two named a positive solution and failed the automatic leakage check. The two eligible dialogues retained a BM25 full match at rank one, as did their deterministic counterparts. An independent NLI model marked 8/8 requirements entailed in the deterministic text and 6/8 in the generated text across all four cases. Its remaining outputs were one neutral and one contradiction. Those are screening results. The generated dialogues remain outside the training dataset pending review.

[Generated dialogues](../experiments/milestone/qwen-4b.json) · [Independent NLI screen](../experiments/milestone/dialogue_nli.json)

## Separate ProCIS experiment

Read 2,000 train, 300 development, 300 future-development and 100 test conversations, plus the first 18,000 Wikipedia rows by HTTP range. The slice transferred 16.2 MB of the archive. The retained 924-article partial index yielded **408 weak training prefixes** and **46 test posts with matching judged articles**. Prefix-only BM25, scoring on the restricted judgments and always emitting a shortlist, reached **0.0633 npDCG@5**. This partial-index result uses a different candidate and trigger protocol from the official full-index benchmark.

Prepared 28 executable pairs per ProCIS arm with 24 shared original prefixes and four intervention slots. Matching fixes the source post families, positive article, negative article and pair counts. P1 uses the remaining original prefixes, P2 uses an ordinary combined request, and P3 distributes the same evidence-backed needs across two speakers. The official test article titles were excluded from preparation. These are small acquisition and preparation results. The separate P1/P2/P3 learning comparison remains open. [ProCIS repository](https://github.com/algoprog/ProCIS) · [Slice and predictions](../experiments/milestone/procis_slice.json) · [Matched arms](../experiments/milestone/procis_matched_arms.json)

## Next milestone

Increase the number of distinct candidate and scenario families with independently failing requirements. Audit unjudged and partially supported documents before using them as negatives. Improve passage coverage, then test matching under a trained retrieval score and review smaller score and length differences. Have independent annotators judge the development packet and construct a separate final test of 75–100 human-authored cases. Freeze it before further experimental model or prompt selection. The present results favor expanding the corpus and supervision before additional DeBERTa training or replication on Qwen.
