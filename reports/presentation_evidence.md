# SynapseIR presentation evidence

Use this packet with the [midterm outline](midterm_outline.md), [final outline](final_outline.md) and [course checklist](presentation_course_checklist.md). The presentation evidence is complete for the archived development study. Human validation and the paper remain separate deliverables.

## Latest matched retrieval and ranking comparison

The unit is one of 101 answerable conversations from the same 104-case frozen open development cohort. Known Hit@20 is the number of conversations with at least one archived full reference in the shortlist. Known Full@1 counts an archived full reference first. Unknown recommendations remain unresolved. All rerankers receive the same RRF top 20 and the same archived passages. A ranking stage can change which source comes first while leaving shortlist membership unchanged. The legacy BM25 and dense rankings are recovered from their original runs. On the newer conversations, BM25 and dense ranking were reconstructed from the archived sections and pinned index. Every reconstructed top-20 fusion order matched the frozen RRF ledger.

| Pipeline | Known Hit@20 | Known Full@1 | Paired wins / losses vs RRF | 95% family-bootstrap difference |
| --- | ---: | ---: | ---: | ---: |
| Section BM25 | 76/101 | 23/101 | 2 / 17 | -28.4 to -4.4 pp |
| Qwen Embedding 0.6B | 89/101 | 31/101 | 8 / 15 | -18.3 to +5.2 pp |
| BM25 + Qwen Embedding + RRF | 91/101 | 38/101 | Reference | Reference |
| RRF + BGE cross-encoder | 91/101 | 33/101 | 15 / 20 | -30.8 to +7.8 pp |
| RRF + zero-shot Qwen3-0.6B chat model | 91/101 | 18/101 | 9 / 29 | -37.9 to -9.2 pp |
| RRF + pretrained Qwen Reranker 0.6B | 91/101 | 45/101 | 24 / 17 | -14.0 to +21.4 pp |
| RRF + graded partial Qwen Reranker 0.6B | 91/101 | 44/101 | 22 / 16 | -10.1 to +20.6 pp |
| RRF + pretrained Qwen Reranker 4B | 91/101 | 57/101 | 31 / 12 | -6.3 to +32.8 pp |
| RRF + ordinary Qwen Reranker 4B, seed 42 | 91/101 | 59/101 | 33 / 12 | -4.5 to +35.1 pp |

The specialized pretrained 4B model improves the matched point estimate by 19 first ranks over RRF. The family-level uncertainty is wide. The two-case known-reference difference from ordinary adaptation becomes a possible zero-to-one-case gain after source review. BGE was held out of the earlier open comparison and was scored here with the archived model pin. The chat baseline was zero-shot, with thinking disabled, a 512-token limit and a margin between grouped Yes and No token variants. It used no training examples. DeBERTa's earlier pair fit is a verification diagnostic with a different input and cohort. Use the BGE result for the matched encoder comparison. [New matched results and case-level ranks](../experiments/final_checks/presentation_baselines.json) | [Earlier DeBERTa verification](follow_up_verification.md) | [Comparative validation and alternative-label bounds](comparative_validation.md)

![Matched retrieval and reranking results](figures/presentation_open_baselines.png)

## EDA and split checks

The technical training snapshot contains 300 cases and 437 unique candidate document IDs and canonical URLs. The frozen open development cohort has 104 cases, 54 distinct known-reference URLs, and three designated no-answer cases. The open corpus snapshot contains 3,250 parent URLs and 52,245 sections. The fixed development study separately contains 77 expanded and 50 legacy cases. A public benchmark, a fixed development set and an independent held-out test serve different purposes. The independent technical split remains pending.

| Training feature | Count |
| --- | --- |
| Speakers per conversation | 3 for 196 cases, 4 for 86, 5 for 18 |
| Structured requirements per conversation | 2 for 173 cases, 3 for 109, 4 for 18 |
| Recorded domains | 14, led by SciPy 75, NumPy 40 and ML 35 |
| Requirement cells across concrete candidate exposures | 3,359 supported, 2,279 contradicted, 1,661 unknown |
| Candidate exposures | 593 full, 1,084 partial with a contradiction, 502 contradictory with zero support, and 722 unresolved without a decisive contradiction |
| Train/open normalized primary conversation overlap | 0 exact matches, with zero repeated primary conversations within each split |
| Train candidate/open known-reference URL overlap | 0 canonical URL matches in the measured inventories |
| Training document text duplicates | One additional document ID shares an existing normalized text |

The open conversations have three speakers in 78 cases, four in 23 and two in three. The 101 answerable cases list two requirements in 78 cases and three in 23. The three no-answer cases express constraints in their turns and lack entries in the structured requirement field. String and canonical URL checks catch exact overlap. The held-out coordinator still needs to check semantic equivalents, mirrors and common product families. The train/open family histograms are available in the JSON. Training coverage favors several scientific Python domains, so evaluate with per-family results and cluster intervals. Repeated candidate exposures are the unit of the supervision chart. They are distinct from unique source documents.

| Raw component before model prompt assembly | Median tokens | 90th percentile | Maximum |
| --- | ---: | ---: | ---: |
| Training conversation | 53 | 77 | 102 |
| Open development conversation | 49 | 69 | 79 |
| Unique training document ID | 1,140 | 2,472 | 6,901 |
| Open top-20 passage exposure | 328 | 375 | 622 |

Lengths use the pinned Qwen3-0.6B tokenizer and exclude prompt tokens. Of 437 training documents, 336 exceed 512 raw tokens. Only four of the 2,080 selected open passage exposures exceed 512 by themselves. Prompt assembly can still truncate evidence. This motivated section-level scoring and passage selection. Keep unknown labels separate from contradictions when constructing negatives. [EDA data and digest](../experiments/final_checks/presentation_eda.json) | [Training eligibility audit](../experiments/completion/eligibility.json)

![Speakers, requirements, labels and training domains](figures/presentation_eda_structure.png)

![Empirical token-length distributions](figures/presentation_eda_lengths.png)

## Verified related work

| Study | Method and data | Published metric and result | Limitation and design takeaway |
| --- | --- | --- | --- |
| ProCIS: A Benchmark for Proactive Retrieval in Conversations (2024) | Retrieve Wikipedia articles for Reddit conversations and evaluate proactive timing with a DeBERTa trigger. | Table 4 reports npDCG@20 of 0.0337 for BM25, 0.1792 for ANCE, and 0.1944 for ColBERT under the classifier setting. | Conversation relevance and timing provide a useful precedent. Technical configuration compatibility needs separate evidence. SynapseIR's diagnostic uses observed prefixes and treats target-turn relevance separately. [Primary paper](https://arxiv.org/html/2405.06460) |
| FollowIR: Evaluating and Teaching Information Retrieval Models to Follow Instructions (NAACL 2025, preprint 2024) | Repurposes TREC assessor narratives and trains a Mistral-derived instruction-aware reranker. | Table 2 reports average p-MRR of +10.1 for Mistral-7B-Instruct and +12.2 for FollowIR-7B. The separate InstructIR test reports 35.3 and 71.5 on Robustness@10. | The main pairwise measure emphasizes rank changes under edited written instructions. Use the controlled-change idea to test changed requirements within a conversation. [Primary paper](https://aclanthology.org/2025.naacl-long.597/) |
| FreshStack: Building Realistic Benchmarks for Evaluating Retrieval on Technical Documents (2025) | Stack Overflow questions and technical GitHub corpora across five topics. Support judgments are at the nugget level. | Table 4 reports alpha-nDCG@10 for fusion and fusion plus reranker at 0.426 and 0.319 on Laravel, and 0.265 and 0.340 on Godot. The impact varies by topic. | Nugget judgments support technical coverage analysis. A single applicable configuration can require evidence beyond coverage scores. Use it as an external diagnostic. [Primary paper](https://arxiv.org/html/2504.13128) |
| MultiConIR: Towards Multi-Condition Information Retrieval (Findings of EMNLP 2025) | Five domains with controlled document variants and a graded ladder based on how many conditions they satisfy. | Table 2 reports GPT-4o Win Rate of 95.49% at one condition and 85.26% at ten. Its experiments also probe graded relevance monotonicity and format invariance. | Edited document variants enable controlled evaluation. SynapseIR investigates which requirements actual unchanged technical documents miss under matched training comparisons. [Primary paper](https://aclanthology.org/2025.findings-emnlp.726/) |

These references support a narrow gap. The project tests requirement-sensitive supervision on unchanged technical sources under conversational input, with explicit configuration scope and a fixed-evidence review protocol. Claim the controlled evaluation and its empirical findings. A strong advantage of balanced sampling and a general novelty claim about hard negatives remain unsupported. [Broader literature notes](literature_review.md)

## Representative archived inputs and outputs

Inputs below are shortened from actual development conversations. They are research examples, including constructed technical conversations, rather than independently authored final-test data.

| Case | Request and observed output | Interpretation |
| --- | --- | --- |
| Full recommendation, `remote-context` | Use a remote Git repository as the build context and make its files available to COPY. RRF and ordinary 4B both put the Docker build-context documentation first. | Show a successful pipeline trace with the exact source link. |
| Reference absent, `47f028997e6a` | Keep interchangeable Kubernetes service pods running and configure extra pods during updates. The known versioned Deployment reference is absent from the top 20. Ordinary 4B ranks ReplicationController first. | The reranker has no opportunity to place the known reference first. Other candidates' relevance requires review. |
| Partial ranked over reference, `wal-readers` | Support concurrent readers and a writer, and explain checkpoint timing. Ordinary 4B puts SQLite PRAGMA first, with the WAL guide third. | The provisional source audit credits the PRAGMA page with partial support. The known full guide was available. |
| Missing passage evidence, `3727e82ee113` | Retain interchangeable replicas and roll back to a particular revision. The Deployment candidate exposes zero of two archived anchors at 512 tokens and one at 1,024. The compact trained model still ranks StatefulSet first. | Direct visibility failure. Restoring one anchor alone did not fix this case. |
| Valid alternative, `02ddfcfaf92e` | Run one daemon pod on each eligible node and add it when a node joins. The ordinary 4B model ranks the canonical DaemonSet page first and the known versioned page second. | The canonical page is provisionally full, while exact-reference scoring only credits the versioned URL. |
| Incompatible requirement, `redis-opposed-expiry` | One update must set a TTL strictly longer and strictly shorter than its existing TTL. The model ranks PEXPIRE first. | GT and LT describe separate alternatives. The registered diagnostic threshold accepted a contradictory case. |

In the 4B pretrained open run, 10 of 101 answerable cases lacked a known reference at depth 20. Of the other 91, 57 ranked a known reference first and 34 did not. This is an exact-reference partition. The ordinary-seed-42 provisional audit separately finds 84 supported first choices, four unresolved, and 13 outside full support under the available labels. These counts use different evidence levels. The context probe found 14/67 visible evidence anchors at 512 and 23/67 at 1,024. These anchor counts cannot establish a cause for every misrank. [Case ranks](../experiments/final_checks/presentation_baselines.json) | [Provisional source audit](../data/final_checks/open_source_review_round2.json) | [Context visibility artifact](../experiments/completion/context_visibility.json)

Run an offline replay on the presentation machine using `python -m scripts.presentation_baselines demo --case remote-context`. Switch to `--case wal-readers` for a failure. The replay reads the frozen predictions and works without model weights. [Replay code](../scripts/presentation_baselines.py)
