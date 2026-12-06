# SynapseIR data and evidence milestone

**Decision: adjudicate labels and improve evidence coverage before another learned comparison.** The wider section selector makes more evidence visible, and the corpus now supports broader candidate discovery. Neither change establishes a training improvement. The next training comparison and ProCIS learning run remain deferred under the task's requested ordering.

## Complete Dev Knowledge Base download and expanded index

The worker has the complete pinned snapshot at revision `6071ea28a64745a46a7f4572dd9a9ad1dba48aac`. Both read-through SHA-256 digests match Hugging Face's LFS object IDs. The files contain **426,107 train rows and 1,000 test rows**, totaling 180,107,389 bytes. The earlier 418-parent index used an explicit per-source cap of 180 and selections from only three source collections. The original full census counted 21,470 literal URLs and 773 URLs shared across upstream splits. [Dataset and file metadata](https://huggingface.co/datasets/nuhmanpk/dev-knowledge-base/tree/6071ea28a64745a46a7f4572dd9a9ad1dba48aac/data) · [Original census](../experiments/audit/devbase_census.json)

The next pass restricted intake to documentation URLs on the corresponding project domains. It reunited contiguous ordered chunks, rejected conflicting or gapped URL groups and exact duplicates, then split the reconstructed text at available paragraph or sentence boundaries. Across the six selected collections it found **1,313 unique eligible parents and 23,302 available sections**, and indexed **12,000 sections from 862 parents**. Flattened source pages make some sections approximate. Raw text stays in `data/raw/next_devbase_sections.jsonl`, and counts and fingerprints are committed. [Index manifest and runtime inputs](../experiments/next_milestone/devbase_expansion.json)

| Source | Indexed sections |
|---|---:|
| Kubernetes | 3,665 |
| Redis | 3,666 |
| PostgreSQL | 2,834 |
| scikit-learn | 1,245 |
| Qdrant | 561 |
| Transformers | 29 |

## Passage representation and Qwen failures

All inputs below preserve the original candidate pools. Evidence visibility uses the Qwen tokenizer's actual offsets after prompt and token-budget truncation. The automatic selectors see only source documents and the observed conversation. The oracle inserts gold evidence anchors for both positive and negative candidates where available, without supplying a label or scope decision.

| Qwen3-Reranker condition | Cases | Complete positive evidence | Full Satisfaction@1 | nDCG@10 | Scoring time |
|---|---:|---:|---:|---:|---:|
| Previous lexical windows, 1,024 tokens | 38 | 12/38 | 31/38 | .925 | 6.27 s |
| Coherent sections, 1,024 tokens | 38 | 10/38 | 30/38 | .923 | 7.31 s |
| Diversified section selection, 1,024 tokens | 38 | 15/38 | 31/38 | .935 | 7.46 s |
| Wider diversified sections, 4,096 tokens | 38 | 21/38 | 31/38 | .935 | 21.78 s |
| Long document prefix, 8,192 tokens | 7 prior failures | 2/7 | 3/7 | .834 | 10.43 s |
| Gold evidence diagnostic, 1,024 tokens | 7 prior failures | 7/7 | 2/7 | .728 | .90 s |
| Consolidated observed turns with diversified sections | 7 prior failures | 3/7 | 5/7 | .893 | 1.30 s |
| Observed-request decomposition with RRF | 7 prior failures | Separate subqueries | 4/7 | .812 | 2.95 s |

On those same seven failures, direct scoring of the diversified sections recovered 3/7. Consolidation therefore recovered two additional cases at the aggregate level under the same selected context, although individual case outcomes changed in both directions. The failure-only query runs establish hypotheses for a fresh development set. They cannot estimate impact on the full distribution. The 4,096-token representation favors exposure at about 3.5 times the previous scoring cost. Keep it for high-recall review and diagnostics, and retain the 1,024-token diversified version as the lower-cost comparison. [All Qwen predictions](../experiments/next_milestone/context_qwen.json) · [Wider context predictions](../experiments/next_milestone/context_qwen-wide.json) · [Stage-aware decomposition source](https://aclanthology.org/2026.findings-emnlp.1644/)

| Original failure | Preferred document | Missing anchor text in the original positive input | Recovery in at least one diagnostic |
|---|---|---|---|
| Replicas + rollout | ReplicaSet | Rollout | Consolidation and decomposition |
| Replicas + surge | ReplicaSet | Both requirements | Diversified sections and consolidation |
| Rollback + surge | StatefulSet | Rollback | Long document prefix |
| Replicas + rollout + surge | StatefulSet | Replicas and surge | Diversified sections, consolidation and decomposition |
| Replicas + rollback + surge | StatefulSet | All three | Long document prefix |
| Ordered scaling + rollout | Deployment | Both requirements | Consolidation and decomposition |
| Batch completion + parallelism | Deployment | Both requirements | Context changes and gold evidence |

The original positive was missing at least one recorded span in **all seven failures**. Gold evidence recovered only two, so the current data does not isolate a pure collective-reasoning failure. Source review uncovered a real annotation omission: the StatefulSet documentation demonstrates rollback to a specified revision. Adding that evidence provisionally changes coverage and partial-pair metrics while preserving Qwen Full Satisfaction@1 at **31/38**, because the remaining essential conditions still distinguish the complete solutions. The previous experiment's labels and outputs remain intact. [Source correction and rescoring](../experiments/next_milestone/qwen_source_reaudit.json)

## Existing labels and negative mining

The blind packet covers all **57 training and 38 development cases** with **357 distinct document–requirement cells**. An independent pretrained NLI model screened all 357 cells using retrieval-selected excerpts and without seeing the curated labels. It agreed on **214/357** overall, including **67/89** curated supported, **147/263** curated unknown and **0/5** curated contradicted cells. In 100 unknown cells it predicted support. Those disagreements can reflect source evidence, interpretation, extraction or model error. Only **36/145** known positive scenario–document pairs across training and development retained all cited evidence in the previous passage inputs. Adjacent conditions such as retry limits and solver compatibility need explicit adjudication. [Blind packet](../data/next_milestone/blind_review.json) · [Independent model screen](../experiments/next_milestone/independent_label_screen.json)

The old data had only one feasible failure pattern under matching quotas in **32/57** scenarios. Only **6/57** changed the selected failure masks, producing **8/114** changed training pairs. The expanded index produced **240 task-first proposals** with distinct URL shortlists from six technologies. Five sources supply six candidates per proposal. The selected Transformers subset could supply only four distinct URLs. No proposal was assigned a positive, near-miss or contradiction label, or put in a split. This raises candidate coverage without forcing a larger contrast from unverified documents. [Failure co-occurrence audit](../experiments/next_milestone/sampling_cooccurrence.json) · [Scenario proposal queue](../data/next_milestone/scenario_proposals.json)

## Within-domain and pretrained encoder diagnostics

The same-domain development packet contains 12 scikit-learn cases on six previously unused documents from the AdaBoost, histogram gradient boosting and MLP source files. The historical trained adapters were evaluated as-is. Both datasets remain provisional and use small, correlated pools.

| Method | Unseen Kubernetes development | Held-out scikit-learn families |
|---|---:|---:|
| BM25 | 19/38 | 6/12 |
| Qwen3-Reranker, previous windows | 31/38 | 12/12 |
| DeBERTa before training | 7/38 | 2/12 |
| Conventional DeBERTa adapter | 6/38 | 2/12 |
| Coverage-aware DeBERTa adapter | 4/38 | 0/12 |
| Balanced DeBERTa adapter | 4/38 | 0/12 |

A **pretrained BGE encoder reranker** achieved **28/38** and nDCG **.888** on the original windows, compared with the randomly initialized DeBERTa scoring head's 7/38. Its nDCG fell to .771 with the diversified layout at 512 tokens. The same-domain adapter results give no indication that domain shift alone caused the prior rank-one decline. The pretrained encoder and Qwen are defensible starting checkpoints for future matched training once the data is reviewed. [Within-domain cases](../data/next_milestone/within_domain_cases.json) · [Checkpoint predictions](../experiments/next_milestone/within_domain_checkpoints.json) · [Pretrained encoder comparison](../experiments/next_milestone/context_encoder.json)

![Loss by update for the previously executed DeBERTa training arms](next_milestone_training_curves.png)

## Work gated on review

| Gate | Status |
|---|---|
| Corpus availability and section indexing | Verified on the complete pinned snapshot. |
| Model-input evidence coverage | Improved to 21/38 complete positive inputs. Seventeen still miss at least one anchor. |
| Independent capability and scope labels | Blind and model reviews are ready. Human agreement and adjudication remain open. |
| Distinct matched training conditions | Historical contrast is measured. New candidates still need document-level labels and difficulty matching. |
| Same-domain and unseen-domain development | Both were scored with saved checkpoints. |
| Independent final evaluation | Freeze validation is implemented. The independently authored and reviewed set is pending. |

The next dataset needs independently adjudicated joint-satisfaction labels, a wider representation that preserves sufficient evidence, and candidate pools where requirements fail independently under comparable retrieval difficulty. The 240 proposals are a review queue; the count of newly validated scenarios is still pending. The final test remains uncreated. Use the [human review and freeze protocol](next_milestone_review_protocol.md) to collect and freeze independent conversations before more model or prompt selection.

No new adapters or ProCIS training were run this turn. The previous matched Wikipedia augmentation arms can be reused after the main pipeline's validation, with ordinary relevance and collective satisfaction reported independently. The historical checkpoint and prediction files are preserved. [Prepared ProCIS arms](../experiments/milestone/procis_matched_arms.json) · [Original before-and-after training results](synapseir_milestone.md)
