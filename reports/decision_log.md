# Decision log

The initial decisions below are preserved as recorded. [Revised decision and evidence](review_response.md)

**2026-12-06 · REVISE**

| Decision | Evidence and trade-off |
|---|---|
| Start with version-pinned official source documentation | Seed documents provide evidence for multiple technical requirements. Dev Knowledge Base shows shared URLs across upstream splits, fixed-size fragments and no source-version field. Official acquisition requires maintaining a source and license manifest. |
| Retrieve passages and retain parent context | An 800-character window preserves all audited evidence for 4/18 full-match pairs. Two query-ranked parent sections preserve it for 13/18. Bring additional context when space allows and measure both evidence recall and compute. |
| Keep ProCIS and FreshStack as distinct evaluations | ProCIS supplies external conversational retrieval with target-turn leakage addressed at the input boundary. FreshStack has useful nugget coverage on 672 published queries. Neither directly establishes technical group joint satisfaction. |
| Narrow the novelty claim | MultiConIR, SynH-Rank and NHNM already cover key components. Focus on comparing training-time requirement failure identity under matched strata on genuine technical candidates. |
| Defer the learned comparison | N2 and N3 selected the same documents in every seed scenario. Two scenarios had zero partial matches. Collect more distinct near misses and have them independently reviewed first. |
| Use document-first to bootstrap, with task-first holdouts | Document-first anchors improve traceability. Independently authored task-first evaluation reduces the risk of testing the generator’s phrasing. Current seed cannot estimate relative realism or cost. |
| Keep direct and decomposed Qwen on the same pools | Gold decomposition yields a higher seed Full Satisfaction@1 than direct Qwen, with a higher measured scoring cost. The extraction-dependent approach and generalization remain untested. |

Next milestone is 50–100 independently reviewed development cases and a wider versioned corpus across two or three domains. Audit feasibility by reporting the matched fraction, fraction of pools where N2 and N3 differ, coverage by missed requirement, duplicate rate and review agreement. Size the later study from observed effect and variance, taking the first controlled fine-tuning comparison on DeBERTa and repeating the primary comparison on Qwen if the intervention remains feasible. Keep additional BGE training and broad combinatorial sweeps secondary. Opening a frozen final test comes after agreement on the design and success criterion.

For Sasha, report that ranker errors and gold-decomposition gains already occur, and explain that the sampling manipulation has no support in the current narrow candidate pools. Preserve the ProCIS augmentation study with strict turn cutoffs and add a separate challenge set for collective requirements. Keep the milestone centered on data quality, intervention feasibility and compact learned ranking.
