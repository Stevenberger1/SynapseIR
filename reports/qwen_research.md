# SynapseIR Qwen adaptation and data expansion

The pretrained Qwen3-Reranker-0.6B placed a fully satisfying document first in **42/50** provisional development cases on the original conversations and **45/50** after consolidating the observed turns. None of four matched adapters improved the original-conversation rank-one result. The model-mined adapter combined with consolidation reached **46/50** at seed 42 and **48/50** at seed 7. The gains depend on the query presentation and the provisional labels. Models and conversation presentations used the same judged candidate pools. [Paired outcomes](../experiments/qwen_milestone/paired_comparisons.json)

## Data and judgments

The cohort grew from 57 to **83 distinct requirement sets** across scikit-learn (35), pgvector (22), Redis Streams (22) and PostgreSQL index types (4). It uses 39 candidate documents and 361 distinct document–requirement cells. The 50 development cases include 38 unseen Kubernetes cases and 12 held-out scikit-learn cases. The builder checks for overlapping document IDs and content hashes. Each scenario preserves observed speakers, requirements, the joint-sufficiency judgment, source anchors and all known positives. Unknown and contradicted requirements remain separate. The Redis documentation and PostgreSQL 17.0 source revisions are pinned. [Data audit](../experiments/qwen_milestone/dataset_audit.json) · [Source profiles](../configs/qwen_profiles.json) · [Blind review packet](../data/qwen_milestone/review_packet.json)

| Generation method | Admitted cases | At least two partial failure patterns | Multiple positives | A negative outranked all positives |
|---|---:|---:|---:|---:|
| Positive-document-first, carried forward | 57 | 48 | 33 | 22 |
| Candidate-set-first, new | 24 | 24 | 2 | 17 |
| Task-first, new | 2 | 0 | 2 | 1 |

Candidate-set-first produced the most usable new training cases. Its filter kept 24 of 153 combinations with a positive, at least two partial candidates and distinct failure patterns. The source mix and the admission rule may both account for the higher frequency of model failures. Two of three source-backed task-first scenarios were usable, so task-first realism and yield need more independently authored tasks. Positive-document-first produced more scenarios with multiple valid positives. Independent realism ratings and per-case annotation times remain unmeasured.

One PostgreSQL case asks for ordered range scans and direct equality lookup. B-tree documents both, while alternative index families cover part of the request. In Redis Streams, a blocking read, a group and consumer identity give competing partials with different failure patterns. The templates derive turns from the requirements. The source-backed labels await independent review of the wording, configurations and joint sufficiency.

All 240 proposals have distinct source, topic and requirement keys, and 40 have fewer than six candidate URLs. They remain unjudged. This expansion used primary documentation and retained the 12,000-section index. There are zero independently adjudicated cases and no frozen final set. [Proposals](../data/next_milestone/scenario_proposals.json) · [Review and freeze protocol](next_milestone_review_protocol.md)

The independent NLI screen agreed with 54 of 100 new distinct source-profile cells, including 21/28 supported, 33/71 unknown, and 0/1 contradicted. It predicted support for 34 unknown cells. These disagreements can reflect incomplete source profiles, missing scope in the selected premise, or NLI error. They are review targets. [NLI records and confusion counts](../experiments/qwen_milestone/nli_reference.json)

## Evidence and negatives

At 1,024 tokens, the model consumes discussion-selected excerpts from multiple document sections. The selector sees the observed conversation and source document. Visibility counts compare tokenizer-visible anchors in the original lexical windows and the selected sections. Unknown cells without an anchor are outside these denominators.

| Split and annotated document type | All anchors visible | Individual anchors visible |
|---|---:|---:|
| Train positives | 37/138 → 73/138 | 251/435 → 355/435 |
| Train negatives | 285/530 → 441/530 | 525/809 → 718/809 |
| Development positives | 18/52 → 23/52 | 70/129 → 92/129 |
| Development negatives | 39/115 → 54/115 | 61/152 → 88/152 |

The earlier 4,096-token diagnostic improved evidence visibility at higher cost. Full-prefix and gold-anchor tests recovered only some of seven historical failures. The current table counts scenario–document pairs, whereas the earlier 21/38 refers to Kubernetes cases. [Tokenizer audit](../experiments/qwen_milestone/evidence-first.json) · [Context and oracle diagnostics](next_milestone.md#passage-representation-and-qwen-failures)

Each train scenario supplies two negatives per arm. Q1 takes the highest lexical negatives. Q2 restricts that ranking to partials. Q3 maximizes the diversity of misses under Q2's exact coverage and contradiction strata and a mean pretrained rank distance of at most 1.5 positions. Q4 mines the top-ranked known negatives from the training pools. The data includes single-requirement near misses, explicit contradictions and joint-scope failures.

Of 83 pools, 72 have at least two distinct partial failure masks, but Q3 changes just **7 of 166 possible negative slots** across five cases. Q1 shares 141 slots with Q2 and 81 with Q4. Greedy seeded and inverse-frequency selection disagree with Q3 on three and five cases, respectively. Qwen ranked a negative ahead of every known positive in 40 training pools. The matching constraints still leave little room for a controlled Q2/Q3 contrast. [Distributions, co-occurrence and overlap](../experiments/qwen_milestone/mining_diagnostics.json) · [Candidate scores and selections](../experiments/qwen_milestone/mining-first.json)

## Training and inference protocol

Qwen used the pinned reranker and pairwise softplus loss on the difference between yes and no logits. The four primary arms share 42 optimizer updates, two pairs per update, and 84 pair exposures covering all 83 scenarios. Conversation variants and positives follow the same seeded schedule. Adapters use rank 8 on query and value projections, learning rate 0.0001, and bf16 frozen weights. The runs checked finite, nonzero adapter gradients and reloaded each adapter to reproduce training-pair margins. The RTX 3080 took about 21 seconds per adapter for updates, around four pairs per second at 4.69 GiB peak allocated training memory. [Training configuration and predictions](../experiments/qwen_milestone/Q4-first.json)

Consolidation joins the observed requests and topic into one query. The matched single-speaker presentation changes the speaker prefixes while preserving wording. Noise inserts two scheduling turns. The stage-aware comparator preserves the opening context, scores requests separately and fuses their ranks using reciprocal rank fusion. This run covers an observed-turn approximation of the published method. Its learned decomposition and ranking stages remain untested here. [Stage-aware decomposition research](https://aclanthology.org/2026.findings-emnlp.1644/)

## Fixed-pool ranking results

| Model and input | Full@1 | Kubernetes /38 | scikit-learn /12 | Partial accuracy | Coverage@1 | nDCG@10 | Contradiction@1 | Scoring time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q0, original turns | 42/50 | 30 | 12 | .876 | .883 | .937 | .04 | 12.8 s |
| Q0, consolidated | 45/50 | 33 | 12 | .975 | .917 | .964 | .00 | 11.2 s |
| Q0, one speaker | 42/50 | 30 | 12 | .899 | .883 | .943 | .04 | 11.5 s |
| Q0, added noise | 38/50 | 28 | 10 | .845 | .827 | .912 | .04 | 12.3 s |
| Q0, per-request decomposition and fusion | 40/50 | 31 | 9 | .856 | .867 | .930 | .00 | 27.6 s |
| Q1, conventional negatives | 42/50 | 30 | 12 | .884 | .883 | .939 | .04 | 13.4 s |
| Q2, partial-coverage negatives | 41/50 | 30 | 11 | .870 | .873 | .934 | .04 | 13.1 s |
| Q3, requirement-balanced negatives | 42/50 | 30 | 12 | .890 | .883 | .941 | .04 | 13.4 s |
| Q3, consolidated | 44/50 | 32 | 12 | .934 | .907 | .958 | .02 | 12.8 s |
| Q4, pretrained-model-mined negatives | 42/50 | 30 | 12 | .889 | .883 | .944 | .02 | 13.4 s |
| Q4, consolidated | 46/50 | 34 | 12 | .990 | .927 | .970 | .00 | 12.9 s |
| Q4, seed 7, original turns | 42/50 | 30 | 12 | .894 | .883 | .941 | .04 | See artifact |
| Q4, seed 7, consolidated | 48/50 | 36 | 12 | 1.000 | .960 | .983 | .00 | See artifact |
| Prompted Qwen3-4B | 39/50 | 27 | 12 | .924 | .830 | .926 | .00 | 73.2 s including load |

Partial accuracy has 33 eligible cases. Most direct Qwen runs score 300 pairs at about 22–27 pairs/s. Decomposition scores 738 pairs and regresses on four cases while recovering two. Noise loses four cases and recovers none. Qwen3-4B includes capitalization and spacing variants in the next-token yes/no scores and uses a peak of about 7.8 GiB. The Qwen3-Reranker pairing and per-topic bootstrap include recovered and introduced errors. Relative to Q0 consolidated, Q4 consolidated gains one and three cases across the two seeds. The benchmark is small and clustered, and its two seeds share the training and development pools. [Paired metrics and descriptive intervals](../experiments/qwen_milestone/paired_comparisons.json) · [Prompted 4B reference](../experiments/qwen_milestone/prompted_reference.json)

## Dataset size and the encoder comparison

The nested 50-case Q1 run and its 83-case counterpart share 84 pair exposures and 42 updates. Both reached 42/50, including 30/38 Kubernetes and 12/12 scikit-learn. At 50 and 83 cases respectively, partial accuracy was .899 and .884, coverage was .883 for both, and nDCG was .940 and .939. These two points give no evidence of improvement from 50 to 83 under this budget. They leave larger cohort sizes and additional exposure budgets open.

![Matched-budget learning curve at 50 and 83 scenarios](qwen_learning_curve.png)

DeBERTa's earlier one-pair check verified that its newly initialized scoring head received gradients and could fit a controlled pair. The larger earlier comparison still dropped from 7/38 to 4–6/38 on Kubernetes and ranged from 0/12 to 2/12 on held-out scikit-learn. Its short inputs discarded evidence, and both domains had sparse supervision with overlapping negative arms. The drop across domains makes domain shift an insufficient explanation. These experiments do not isolate random initialization, optimizer settings, overfitting or missing evidence as the single cause. [DeBERTa verification](follow_up_verification.md) · [Historical encoder and input diagnostics](next_milestone.md#within-domain-and-pretrained-encoder-diagnostics)

The pretrained BGE reranker used the Q1 pairs and 42-update schedule, with the same selected passages and the encoder's 512-token input. It improved from 25/50 to 26/50 and nDCG from .795 to .809, with sampled training margins rising from 1.00 to 1.29. BGE scored the fixed pool in about 1.6 seconds, with 0.84 GiB peak training memory and roughly 2.1 seconds measured update time. It remained well below Qwen. Its earlier 28/38 on different Kubernetes windows warrants treating passage layout as a confound in architecture comparisons. [Matched BGE experiment](../experiments/qwen_milestone/encoder_learning.json)

## Error analysis

The pretrained model's eight original-conversation errors were all in Kubernetes. It favored a ReplicaSet where a rollout was required and a Deployment where ordered scaling was essential. Consolidation recovered three and introduced none. The five remaining winners were StatefulSet pages. The earlier source audit found explicit StatefulSet rollback support in the rolling scope. The sensitivity analysis recomputes metrics using that correction while preserving the original predictions.

Q4 recovered the replicas, rollout and surge case on the original conversation and lost a rollback, rollout and surge case. Combined with consolidation, Q4 recovered one additional rollback and rollout case relative to pretrained consolidation at seed 42. Reapplying the source-backed StatefulSet rollback label leaves both seed-42 Q4 and pretrained consolidation at 34/38 Kubernetes, while seed 7 reaches 36/38. Q2 introduced a scikit-learn near miss where histogram gradient boosting satisfied the classifier requirement while lacking neural-network layers. [Per-case errors, recoveries and source sensitivity](../experiments/qwen_milestone/paired_comparisons.json)

Removing each case's known positives tests how reliably the score can signal no suitable document. With a zero logit-gap threshold, pretrained Qwen accepts the best remaining candidate in 25/50 original-turn pools and 42/50 consolidated pools. The seed-42 Q4 adapter accepts 14/50 and 41/50 respectively, while accepting 46/50 and 50/50 on the full pools. The mostly unchanged consolidated false-acceptance rate cautions against interpreting rank-one improvements as better abstention. These are derived pools with provisional labels. [Candidate-withholding diagnostic](../experiments/qwen_milestone/abstention_diagnostic.json)

## Open retrieval

The fixed pools include a known positive for each of the 50 cases. Running BM25 over the full 12,000-section snapshot with consolidated turns retrieves a known positive in the first ten distinct parents for **4/50** cases. Those four are also the only cases with a known positive page mapped into that snapshot. Augmenting the index with the 12 pinned evaluation sources makes a known positive available for all 50. Open retrieval then gives **37/50** at ten, **46/50** at twenty, and **47/50** at forty. The rank-one known-positive count rises from 1/50 to 3/50. These are known-positive hit rates using version-normalized Kubernetes paths. Unjudged pages may be relevant, and the test does not measure Qwen's precision after reranking the open pools. [Open-index rankings](../experiments/qwen_milestone/open_retrieval.json)

## Sasha's ProCIS experiment

The three arms use 28 matched positive–negative article slots and the same optimization schedule. P1 uses the original prefixes. P2 and P3 each replace four slots with ordinary and collective synthetic prefixes, respectively. The evaluation uses up to eight Wikipedia candidates for each of 14 officially judged prefixes and a separate four-case source-backed collective challenge. Training article titles are excluded from evaluation. A 280-token tail cap reserves document room within the 640-token input for long conversations. Fourteen distinct queries exceeded that cap.

| Arm | Ordinary relevance@1 | Ordinary nDCG@5 | Collective full@1 |
|---|---:|---:|---:|
| Pretrained Qwen | 4/14 | .578 | 4/4 |
| P1, original | 4/14 | .547 | 4/4 |
| P2, ordinary augmentation | 4/14 | .519 | 4/4 |
| P3, collective augmentation | 4/14 | .547 | 4/4 |

Training took about five seconds per arm at 3.35 GiB peak training memory. P3 matches P1 on ordinary relevance and beats P2 on nDCG in this slice. The collective challenge is already at ceiling before training. It cannot distinguish an augmentation benefit. The run completes the small matched learning comparison and motivates a more difficult, independently judged Wikipedia challenge. [Saved ProCIS results](../experiments/qwen_milestone/procis_learning.json) · [ProCIS benchmark](https://github.com/algoprog/ProCIS)

## Conclusions and next experiments

1. **Fine-tuning.** No direct adapter beat pretrained Qwen at rank one. Model-mined training combined with consolidation produced the highest development scores, at 46/50 and 48/50 across two seeds.
2. **Training size.** Fifty and 83 distinct scenarios tied at rank one for conventional negatives with the same 84 exposures. The effect of larger cohorts is unmeasured.
3. **Data generation.** Candidate-set-first produced 24 new admissible cases with distinct partial failure patterns. Preserve task-first authoring for realistic evaluation and use positive-document-first when broader positive sets matter.
4. **Negative selection.** Model-mined negatives are the leading adaptation arm for consolidated turns. The direct arms are tied or worse than the original model.
5. **Requirement balancing.** The balanced arm improved rank one by a single case over the partial arm and changed seven training slots. That contrast cannot establish an incremental benefit.
6. **Consolidation.** It improves the unadapted ranker by three cases and complements the model-mined adapter under both seeds. It also increases false acceptance in the candidate-withholding test.
7. **Model choice.** Carry forward pretrained Qwen3-Reranker-0.6B with consolidation as the development reference and the consolidated model-mined adapter as the challenger. Select a final architecture after independent evaluation.
8. **Limits.** The data remain provisional and template-based. Development has only 50 correlated cases, source edits can shift rank-one labels, the learning curve has two points, and the ProCIS challenge is at ceiling. A broader independent set, source coverage, realistic noise, counterfactuals and calibrated no-answer handling remain open.
9. **Scientific contribution.** Test whether preserving jointly relevant evidence and targeting a pretrained ranker's real errors complements query consolidation on multiparty retrieval. This milestone identifies candidate availability, joint scope and the interaction between query presentation and adaptation as measurable factors.
10. **Next tests.** Blindly adjudicate a task-first test and freeze it before further selection. Expand reviewed document families and matched failure contrasts. Measure pretrained and model-mined Qwen with identical open candidate retrieval, ask reviewers to label novel retrieved documents, and test longer or requirement-specific contexts and no-answer thresholds. Raise the ProCIS challenge above the pretrained ceiling before another augmentation comparison. The current evidence favors these data and input changes ahead of more elaborate ranking losses or a large hyperparameter grid.

The PC workspace holds all ten trained adapters. Saved artifact hashes were verified after transfer, and the temporary university-worker directory was removed. Reproduction commands are in the [README](../README.md).
