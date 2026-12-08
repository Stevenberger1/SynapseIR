# SynapseIR final-stage checks

The source audit changes the interpretation of the earlier top-20 result. Several apparent rank-one changes promoted a version alias or another valid reference. The selected 4B adapter now leads pretrained 4B by one source-supported answer, with one changed case still able to make it a tie. These are source checks. Independent human review remains open.

## Top-20 adjudication sensitivity

| Ranker | Known reference at 1 | Earlier source-supported at 1 | Including new source checks | Unresolved at 1 |
|---|---:|---:|---:|---:|
| Pretrained 0.6B | 45/101 | 50/101 | 53/101 | 43/101 |
| Adapted 0.6B | 44/101 | 48/101 | 50/101 | 46/101 |
| Pretrained 4B | 57/101 | 65/101 | 68/101 | 27/101 |
| Adapted 4B | 59/101 | 68/101 | 69/101 | 26/101 |

Ten entries in the 83-pair blind packet received targeted source checks. Five were valid references, one provided partial support, three were incompatible, and one still has insufficient evidence. They remain provisional. Among answerable queries, 4B changed its first recommendation on six cases. Four involved equivalent full sources and one changed between already resolved outcomes. The unresolved Python 3.7 release-note case is the only remaining source question that can change the paired 4B conclusion under the current labels. Its release overview mentions dataclasses and points to the library reference. Whether the overview itself earns credit for the requested configuration remains open. The conditional 4B difference is 0 to +1 of 101. For compact Qwen it is −9 to +6. The bounds cancel unresolved labels when the two compared systems chose the same document for the same conversation. They represent sensitivity to unresolved relevance, and contain no sampling adjustment. [Audit and paired bounds](../experiments/final_checks/open_audit.json) · [Targeted source notes](../data/final_checks/open_source_review.json) · [Blind packet](../data/completion/blind_open_completion.json)

The local worksheet at `data/raw/final_open_blind_evidence.json` contains the archived input excerpt for each of the 83 pairs, plus an empty evidence and verdict field. Reviewer copies should keep model ranks and the targeted source notes hidden.

## External evidence available now

| Cohort | Comparison | Rank one | Top five | nDCG@10 |
|---|---|---:|---:|---:|
| FreshStack, 36 published technical questions | BM25 | 8/36 | 36/36 | 0.649 |
| ProCIS, 16 genuine conversations | BM25, full observed prefix | 2/16 | 12/16 | 0.539 |
| Same ProCIS conversations | BM25, opener alone | 1/16 | 13/16 | 0.500 |

The FreshStack slice covers Godot, Laravel and YOLO and freezes 208 query-candidate exposures. Each pool contains a document supporting every published nugget and a partial document judged nonrelevant to at least one other nugget. This is a shared-pool reranking diagnostic. The publisher's nugget labels are model-generated. The original dataset's open retrieval benchmark uses a different protocol. [Dataset card](https://huggingface.co/datasets/freshstack/queries-oct-2024) · [Frozen pool manifest](../experiments/final_checks/freshstack_reservation.json) · [BM25 measurements](../experiments/final_checks/freshstack_bm25.json)

ProCIS uses prefixes from the released test conversations with two or more observed speakers. The target turn is withheld. The new cohort excludes post IDs used by the previous adapted-model evaluation. The document pools include known judged articles and lexical distractors. The article leads were fetched from Wikipedia and their revision IDs are recorded. The metric credits a published grade-2 article for the target turn. Other candidates can still be relevant. A one-case lexical gain from adding observed speakers does not establish joint satisfaction or a model improvement. A blind, pseudonymized packet with the actual prefixes and source revisions is saved locally at `data/raw/final_procis_blind_review.json`. [ProCIS release](https://github.com/algoprog/ProCIS) · [Cohort provenance and BM25 measurements](../experiments/final_checks/procis_natural.json)

## Local 4B comparison

On the RTX 4070, the partial-negative and hard-negative arms used the same 100 cases, 300 candidate exposures and 50 updates. Both used graded supervision. Scoring used the same Windows environment, candidate pools, batch size of four and 512-token inputs for all three models.

| 4B ranker | Expanded fixed pool | Legacy fixed pool |
|---|---:|---:|
| Pretrained | 54/71 | 47/50 |
| Graded hard negatives | 53/71 | 46/50 |
| Graded partial negatives | 53/71 | 48/50 |

The two trained models got the same 53 expanded cases correct. Partial-negative sampling improved two legacy cases against hard negatives, with no regressions on that cohort. Neither trained arm improved the expanded score relative to pretrained Qwen. This is a single-seed, fixed-pool comparison. The partial adapter has yet to run on the shared open pool.

The local watchdog sampled a peak of 56.8°C with an 80°C cutoff. Its first evaluation stopped at the timeout under Windows GPU memory pressure. The retry used a smaller batch and a per-process memory cap and completed. All seven monitored processes exited. After verifying the saved checkpoints and results, I removed the temporary Python environment, downloaded model and staged inputs. A fresh check found zero processes tied to the run and 11,381 MiB of free GPU memory at 38.3°C. [Local scores, timings and telemetry summary](../experiments/final_checks/local_4070_summary.json)

## Remaining model comparisons

The SSH gateway currently rejects the configured public key. The remaining GPU runs are prepared.

1. Score the graded partial 4B adapter on the original shared open pools.
2. Refit the ordinary 4B control with seeds 7 and 13. Preserve the exact seed-42 group membership and candidates. Vary initialization and update order, then score all three on the same open pools. Report seed-level outcomes and an adjudicated paired effect before claiming reproducibility.
3. Compare 512 and 1,024 tokens on the same 28 cases with trained compact, ordinary 4B and graded-partial 4B. Keep passages, passages' order and candidate pools fixed. Check evidence visibility and paired successes together before spending on full open reranking at the longer context.
4. Run the locked FreshStack and natural ProCIS pools with the pretrained and adapted Qwen models and BGE, alongside the measured lexical baselines. The ProCIS opener-only ablation tests whether observed turns add recommendation information. Keep its ordinary target-turn metric separate from human judgments of collective satisfaction.

The GPU runner shows each phase in dry-run mode and caps each job individually. Run the phases on one authorized worker GPU, with the existing local snapshots and model revisions staged. The verified local 4B partial adapter is available at `data/raw/completion_adapters/local-4070-partial-4b/50` and can be passed to the later evaluations. [Runner](../scripts/run_final_gpu.py)

Treat model and context choices as development decisions until the independent technical test is available. The remaining human steps are adjudicating the open pool, and collecting and freezing separately authored, document-family-disjoint multiparty cases. [Independent test intake](../data/final_checks/independent_test_intake.md)
