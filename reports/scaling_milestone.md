# SynapseIR scheduler, source coverage and open recommendation

The repaired schedule supplies the intended negative, conversation and positive coverage. With 84 exposures, model-mined Qwen scores **44/50, 45/50 and 45/50** after consolidation across three seeds. Pretrained consolidation scores **45/50**. Corpus coverage changed the open system more than the choice of adapter. The broader crawl supplied Kubernetes page-path matches, while adding complete versioned documentation families made all 50 pinned reference targets available.

## What the reviewer verified

The historical Q2/Q3 candidate pools differed in seven of 166 slots. The two saved schedules actually differed on three of 84 consumed pairs. The original Q4 experiment covered 31 distinct positive–negative document combinations. A small increase in provisional rank-one accuracy from the historical adapters could therefore coexist with a narrow intervention and limited document diversity.

The new schedule independently shuffles each scenario's variant, positive and negative-slot orders and then shuffles each layer of scenarios. Each full epoch visits both negatives and every available positive and wording variant, with the same indices and positive documents across arms. Eighty-three scenarios require 184 pair exposures because some pools contain more than two positives. The short budget still reaches all 83 scenarios and distributes both slot indices across cases. A shorter budget only covers a subset of second slots. Saved results include the actual positive and negative documents, scheduled indices, input presentation, losses, wall time, and GPU memory. [Realized interventions and paired comparisons](../experiments/scaling/realized_training.json)

Q5 restricts model-mined negatives to partial matches. It prioritizes mistakes that outscore the positives, then maximizes distinct failure coverage among pair sets with comparable model rank and coverage. Its difficulty and coverage match is measured against the top model-ranked partial pair. Ordinary Q4 can rank nonpartial negatives, so some Q4/Q5 differences also reflect the partial-match restriction. The result estimates the proposed policy as deployed. It cannot attribute all differences solely to diversity.

## Corpus and annotation

The API expansion reached **122 provisional training scenarios and 53 candidate documents**. It adds 26 NumPy ordering scenarios and 13 Python subprocess scenarios grounded in versioned docstrings and code, across two additional source families. Generation admitted combinations with complete positive evidence and two distinct partial failure patterns. These candidates alternate between capabilities such as ordering in place, returning permutation indices, preserving ties and ordering selected fields. The training expansion remains narrow relative to the target of hundreds of independent parents and families. The 240 previous proposals are still a discovery queue.

Twelve task-first development drafts cover eight domains and include revised requirements or conditions tied to a version or configuration. They have initial broad-corpus shortlists and blank review fields. They remain outside the scored set. A separate packet covers all 46 NLI disagreements, with reviewer-visible source URLs and no prior label or model answer.

The source review retains the PostgreSQL hash range contradiction, flags the BRIN ordering cell as contradicted in the PostgreSQL 17 ordering chapter, and confirms multi-stream support in the current Redis XREADGROUP syntax. The Redis result requires a pinned corresponding command reference before the historical narrative-only label is changed. The seeded runs keep the original data as their common control. StatefulSet rollback is rescored as supported in rolling configuration. Human adjudication and the independent final split remain pending. [API family manifest](../experiments/scaling/training_expansion.json) · [Task-first drafts](../data/scaling/blind_task_first_development.json) · [Blind NLI cases](../data/scaling/blind_nli_disagreements.json) · [Source decisions](../experiments/scaling/source_review.json)

## Open recommendation

The broad archive rebuild reunited contiguous chunks and deduplicated text within versioned parents. It produced **49,414 sections from 3,195 parents across 14 collections**. All 38 Kubernetes cases have a known-positive page-path alias. None of the 50 cases has an exact pinned positive in this crawl. Unjudged retrieved pages remain unknown. Page-path aliases permit a coverage diagnostic and carry no pinned relevance judgment.

The official supplement enumerates the entire Kubernetes workloads chapter and the scikit-learn ensemble and neural network module trees at pinned revisions without reading case judgments. It adds **55 parents and 2,831 sections**. Source selection addresses coverage gaps observed on development. The independently authored final set is still untouched. The supplemented index contains an exact known positive for every development case. Lexical retrieval with a consolidated query yields **21/50 at ten, 29/50 at twenty and 41/50 at fifty**. Neither ordinary nor per-request retrieval beats that lexical result. [Broad-index manifest](../experiments/scaling/broad_index.json) · [Official source manifest](../experiments/scaling/official_source_manifest.json) · [Exact open rankings](../experiments/scaling/lexical-consolidated-official.json)

Semantic methods re-score a common 40-parent lexical shortlist. These are controlled dense and hybrid comparisons within a shared candidate set. Full-corpus dense recall is a separate unmeasured quantity. The final rerankers score automatically selected passages from the retrieved parent pages. Open results report exact known-positive rank, version aliases, and unknown top results separately.

| Supplemented index and method | Exact hit at rank 1 | Exact hit at 10 | Exact hit at 20 | Unjudged at rank 1 |
|---|---:|---:|---:|---:|
| BM25, consolidated | 1 | 21 | 29 | 35 |
| BM25, consolidated with pinned-version preference | 3 | 23 | 30 | 47 |
| BGE on lexical shortlist | 4 | 10 | 24 | 46 |
| BM25 + BGE fusion | 1 | 15 | 33 | 47 |
| Qwen embeddings on lexical shortlist | 3 | 28 | 36 | 41 |
| BM25 + Qwen embedding fusion | 2 | 27 | 37 | 36 |
| Hybrid top ten + pretrained Qwen reranker | 13 | 27 | — | 15 |
| Hybrid top ten + repaired Q4 adapter | 13 | 27 | — | 16 |

Preferring pinned chapter pages over their unversioned crawl duplicates raises exact Hit@50 from 41/50 to 43/50. It also removes many top-ranked aliases, which raises the unjudged count. The same open reranking pools preserve 27 exact known positives at ten for both rerankers. Pretrained Qwen ranks 13 first, versus two in the hybrid order. The adapted reranker ties on that known-positive outcome. Including version aliases raises rank-one counts to 33 and 32, respectively. On the unsupplemented crawl, the corresponding counts were 28 and 29, with zero exact targets available. The unknown results still need adjudication before quoting end-to-end precision. [Pretrained open predictions](../experiments/scaling/open-q0-official.json) · [Adapted open predictions](../experiments/scaling/open-q4-official.json) · [Blind open prediction pool](../data/scaling/blind_open_predictions.json)

At depth ten, the pinned-version lexical index finds 23/38 Kubernetes targets and 0/12 scikit-learn targets. Hybrid search finds 22/38 and 5/12, respectively. Macro recall over exact known positives is .460 for the pinned lexical condition and .530 for the hybrid condition. Reranked exact rank one splits 9/38 and 4/12 for both Qwen checkpoints. The shared-pool Qwen embedding run takes about 14 seconds and 2.76 GiB allocated peak. Scoring the hybrid top ten with the reranker takes around half a minute with peak memory near 1.3 GiB.

## Fixed-pool learning

| Condition, seed 42 unless stated | Scenarios | Exposures | Original Full@1 | Consolidated Full@1 |
|---|---:|---:|---:|---:|
| Pretrained | — | — | 42/50 | 45/50 |
| Historical model-mined Q4 | 83 | 84 | 42/50 | 46/50 |
| Repaired Q4, matched exposure | 83 | 84 | 41/50 | 44/50 |
| Repaired Q4, seed 7 | 83 | 84 | 41/50 | 45/50 |
| Repaired Q4, seed 13 | 83 | 84 | 41/50 | 45/50 |
| Repaired Q4, mined on consolidated turns | 83 | 84 | 41/50 | 43/50 |
| Q1, conventional | 83 | 184 | 41/50 | 42/50 |
| Q2, partial | 83 | 184 | 41/50 | 40/50 |
| Q3, requirement-balanced | 83 | 184 | 41/50 | 40/50 |
| Q4, model-mined | 83 | 184 | 40/50 | 43/50 |
| Q5, model-mined and requirement-targeted | 83 | 184 | 40/50 | 42/50 |
| Q4, trained on consolidated turns | 83 | 184 | 42/50 | 43/50 |
| Q4, trained on mixed turns | 83 | 184 | 40/50 | 43/50 |
| Q4, original documents at fixed exposure | 83 | 168 | 39/50 | 42/50 |
| Q4, expanded documents at fixed exposure | 122 | 168 | 41/50 | 43/50 |

The matched-exposure repair uses variant 1 in 48 of 84 pairs and each slot in at least 33, with 43 distinct positive–negative document pairs instead of 31. Its consolidated score drops two cases relative to the historical seed-42 adapter and one relative to the pretrained consolidated ranker. Expanding coverage to 184 pairs lowers seed-42 consolidated Q4 by another case while the training margin increases. Q2 and Q3 now differ on all seven available changed slots across 184 exposures and tie. Q5 differs from Q4 at 27 consumed exposures. Its coverage strata match Q4 in 59/83 cases and its mean pretrained rank is 0.42 positions lower. Q5 loses one additional case with consolidation. On the 122-case pool the schedule uses 76 distinct document pairs. The study uses retained validation pools and paired topic bootstrap intervals for changes in Full@1. [Run-level losses, paired ranks and exposure counts](../experiments/scaling/realized_training.json)

On the consolidated pools, the repaired 84-exposure Q4 arm loses replicas-plus-surge and recovers none relative to pretrained Qwen. With 184 exposures it loses replicas-plus-rollout and rollback–rollout–surge. The Q5 adapter loses those two and rollout-plus-surge. These are closely related Kubernetes controllers. Small shifts among near misses can dominate the aggregate gain or loss. The 95% paired topic-bootstrap interval for the 84-exposure repair is approximately −5.6 to 0 percentage points. For the 184-exposure Q4 it is −11.1 to 0. These intervals describe this clustered development set.

With 168 matched exposures, the broader cohort gains two original-turn cases and one consolidated case. Consolidated nDCG@10 rises from .948 to .952, and the rank-one gain occurs in Kubernetes. This combines a broader cohort with fewer repeat observations of earlier scenarios. A fixed-epoch comparison across those cohort sizes is still open. Full-coverage arms take about 45–48 seconds of optimizer work at 4.69 GiB peak training memory.

Mining on consolidated queries changes 74 of the 166 available Q4 slots. Holding the 84-exposure training schedule and its original-conversation inputs fixed, those selections yield 43/50 after consolidation versus 44/50 for original-turn mining. Mining on the deployment representation is therefore an empirically different condition with a lower measured result in this trial.

With the StatefulSet rollback correction, pretrained consolidation reaches 46/50. The three repaired 84-exposure Q4 seeds reach 45/50, 45/50 and 46/50. The corrected judgments preserve the conclusion that fine-tuning has not shown a reliable gain.

![Q4 learning comparisons across exposure count and cohort breadth](scaling_learning_curves.png)

## Conversation and context

Qwen3-0.6B produced parsable rewrite and requirement JSON for all 50 conversations. Retrieval labels and expected requirements were excluded from its prompt. On the identical fixed pools, rewriting scores **41/50** and concatenating the extracted requirements with the observed topic scores **42/50**, compared with **45/50** for deterministic consolidation. Lexical overlap with the source requirements remains low for model output and is only a wording proxy. The stage-aware comparison groups two or three conditions and sums raw Qwen scores while the upstream candidate pools remain fixed. It scores **39/50** using the generated inputs. This follows the paper's grouping and fusion more closely, with a smaller rewriting model and a template-built benchmark. [Generated text](../experiments/scaling/generated_queries.json) · [Stage-aware predictions](../experiments/scaling/conversation-stage-sum-original.json) · [Stage-aware decomposition research](https://aclanthology.org/2026.findings-emnlp.1644/)

In a rollout case with three essential requirements, the generated search query omits rollback even though the separate extraction retains it. The same extraction adds topic and release-availability wording as essential conditions. This illustrates both omissions and how topic information can turn into an extra requirement when extracting constraints. With automatic passage selection at 4,096 tokens, pretrained Qwen reaches **44/50** on both raw and consolidated input, taking about 59 seconds to score each presentation. The 1,024-token consolidated reference reaches 45/50 in 11.2 seconds. [Raw 4,096-token results](../experiments/qwen_milestone/Q0-multiparty-context-4096.json) · [Consolidated 4,096-token results](../experiments/qwen_milestone/Q0-consolidated-context-4096.json)

Adding a request for network access and then withdrawing it creates a controlled revision. The generated query obtains **38/50**. The model's extracted requirements obtain **44/50**. Both modes parse 47/50 generated records and use deterministic fallback for the rest. The withdrawn phrase still appears in 26 rewritten and 33 extracted inputs, including possible fallback repetitions and negations. That lexical count does not establish whether the model asserted the withdrawn condition. [Revised rewrites](../experiments/scaling/conversation-rewrite-revision.json) · [Revised extraction](../experiments/scaling/conversation-extract-revision.json)

| Pairs with annotated evidence | All anchors at 1,024 tokens | All anchors at 4,096 tokens | Individual anchors at 4,096 tokens |
|---|---:|---:|---:|
| Training positives | 73/138 | 138/138 | 435/435 |
| Training negatives | 441/530 | 530/530 | 809/809 |
| Development positives | 23/52 | 47/52 | 124/129 |
| Development negatives | 54/115 | 109/115 | 146/152 |

The coverage audit compares retained source spans with the actual tokenizer-visible text. Increasing both the selected-passage budget and input context substantially improves positive and negative evidence retention. A full-page-prefix run reached its short wall-clock cap before completing the 50-case comparison. The earlier seven-case prefix and gold-anchor diagnostics remain available. [4,096-token evidence audit](../experiments/qwen_milestone/evidence-context-4096.json) · [Historical prefix and oracle diagnostics](next_milestone.md#passage-representation-and-qwen-failures)

## Abstention

We calibrated a yes-minus-no threshold on other development topics and tested each held-out topic. For pretrained consolidation, the calibrated rule reduces false acceptance of the highest-scoring alternative after positive withholding from **42/50 to 13/50**. Correct accepts on full pools decrease from **45/50 to 40/50**. The consolidated-training Q4 arm gives 41 correct full-pool accepts and 12 withheld false accepts under the same calibration procedure. The withheld sets are derived from provisional pools. A natural no-answer test with adjudicated incompatibilities is still needed. [Topic-held-out calibration](../experiments/scaling/grouped_abstention.json)

## Expanded ProCIS study

The Wikipedia study now uses **69 distinct matched conversation slots per arm**, of which nine receive augmentation in P2 and P3. The same article pairs and budget are used across all arms. Training and evaluation share neither article candidates nor original conversation IDs. Evaluation comprises 42 official judged prefixes and 13 source-checked collective cases, including cases with three requirements and related candidate articles.

| Arm | Ordinary relevance@1 | Ordinary nDCG@5 | Collective Full@1 |
|---|---:|---:|---:|
| Pretrained Qwen | 18/42 | .679 | 13/13 |
| P1, original training | 16/42 | .646 | 13/13 |
| P2, ordinary synthetic augmentation | 15/42 | .613 | 13/13 |
| P3, collective synthetic augmentation | 16/42 | .631 | 13/13 |

The expanded collective set still sits at the pretrained ceiling. P3 matches P1 on ordinary rank one and trails it in nDCG, while both trail pretrained Qwen. The larger study ran in 81 seconds on the RTX 3080, with about 11–12 seconds of training per arm. Thirty-six unique queries used the fixed tail limit. A harder independently labeled collective benchmark and a separate proactive timing measurement are needed to evaluate Sasha's hypothesis. [Matched design](../experiments/scaling/procis_expanded_design.json) · [Saved ProCIS rankings](../experiments/scaling/procis_expanded_results.json)

## Research answers

1. **Document diversity.** The 122-case cohort improves one consolidated case over the 83-case cohort at a fixed budget. Both trials remain below the pretrained reference.
2. **Data and exposure.** More exposures from the same 83 scenarios did not improve seed-42 Q4. Separate fixed-epoch comparisons and larger independent document families remain necessary.
3. **Scheduler.** The repair fixes coverage and permits valid intervention counts. Rank-one accuracy fell at the original 84 exposures in the matched seed-42 comparison.
4. **Negatives.** Q4 leads the full-coverage learned arms on consolidated input. Q1–Q3 tie on original conversations at rank one.
5. **Q5.** The model-aware partial and diversity constraint changes 27 pairs and yields 42/50, one below ordinary Q4 on consolidated turns.
6. **Training input.** Original, consolidated and mixed training tie on consolidated evaluation at 43/50. Consolidated training helps two original-turn cases relative to the other two input conditions.
7. **Pretrained Qwen.** Deterministic consolidation remains the leading development reference for accuracy and compute. Keep the trained model as a challenger until its gain survives seeds and independent evaluation.
8. **Open retrieval.** Systematic versioned coverage restores availability. Qwen embeddings help recover otherwise missed scikit-learn candidates inside the lexical shortlist. Lexical retrieval with pinned-version preference has the strongest measured exact Hit@50.
9. **End-to-end.** The pipeline found an exact known positive at rank one in 13 cases. Independent judging of novel pages is necessary to measure how often the recommendations satisfy the full task.
10. **Abstention.** Topic-held-out score calibration reduces false acceptance at a measurable cost in correct acceptance. Natural no-answer tests and explicit scope validation remain open.
11. **ProCIS.** Collective augmentation shows no demonstrated improvement on the expanded slice. The challenge remains at ceiling.
12. **Contribution.** The strongest measurable direction is version-aware candidate coverage followed by retrieval, requirement-preserving consolidation and a confidence decision. Model-aware fine-tuning remains an empirical question. A scientifically defensible claim requires independently authored, adjudicated tasks and paired open-pool comparisons after the protocol is frozen.

Additional learning-rate and LoRA-rank search was deferred after the repaired 84-exposure model tied or trailed the pretrained reference across three seeds and full-coverage training fell further behind. Keep the historical BGE and DeBERTa comparisons for efficiency and initialization context. Full-corpus dense retrieval, substantially broader annotated training families, independently judged new open candidates, and a frozen human-authored final test remain outstanding. [Prior encoder comparison](qwen_research.md#dataset-size-and-the-encoder-comparison) · [Independent review protocol](next_milestone_review_protocol.md)

The expanded indexes and all 16 new adapter weights are on the PC. Their hashes matched the experiment manifests. The temporary RTX 3080 worker directory was removed after transfer and verification. [Reproduction commands](../README.md#reproduce-the-scaling-milestone)
