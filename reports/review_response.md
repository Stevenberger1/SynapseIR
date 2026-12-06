# CollectiveIR implementation review

**Decision: REVISE.** FreshStack shows that balanced selection can change which candidates are chosen under matched failure counts. CollectiveIR's own development corpus still gives the two training conditions the same documents. The program can now run real LoRA updates, while label review and candidate acquisition remain the prerequisites for a learned comparison.

## What changed

| Review point | Outcome |
|---|---|
| Greedy sampler locks in the first BM25 choice | Confirmed. The revised sampler searches feasible subsets, maximizes the number of unmet requirements exposed, minimizes concentration, then uses total lexical score as a tie-breaker. It matches the coverage-aware subset's counts of missing and contradicted requirements. A regression case requires replacing the first baseline pick. Difficulty and length are recorded and can differ. |
| Missing classifier and sparse-input labels | Confirmed. Classifier is now essential in each scikit-learn scenario. The RandomForestRegressor evidence explicitly supports importance, parallel fitting and out-of-bag scoring and contradicts the classification requirement. The sparse-input scenario now asks for sparse input and labels LinearSVC accordingly. A claim about CSR specifically would require stricter evidence. The LinearSVC contradiction cites its documented OVR/Crammer–Singer multiclass strategies. |
| Joint satisfaction was vacuous | Confirmed on the original data. The paired solver cases use the official LogisticRegression compatibility table. SAGA with Elastic Net is a full match. L-BFGS plus Elastic Net has evidence for each isolated requirement in different scopes. The challenge has no known positive and is excluded from the Full@1 denominator. |
| Candidate review leaked label composition and omitted text | Confirmed. The new packet includes all 24 shuffled candidates and their full text for each case. Selection is independent of judgments. The seeded order is reproducible. Only send reviewers the unlabeled packet. |
| Empty rankings and four/five requirements crash | Confirmed the empty head lookup and the speaker list off-by-one. Both are covered by regression tests. The presentation renderer can use authored turns with repeated speakers, and canonical requirement text is separate from dialogue. |
| Recall@10 alone is uninformative on the seed | Agreed about low sensitivity. A perfect ten-item recall is an observation about this collection, with no inference about wider corpora. Revised outputs add known-positive recall at 1, 3 and 5. |
| No language model generation or causal speaker test | Added model-generated rewrites, subqueries, dialogues and prompted rankings with raw outputs. Matched speaker presentations change speaker attribution with identical words. The bound runs do not establish a speaker effect or an extraction method advantage. |
| Smoke lacked pretrained implementations and real LoRA | Confirmed. Both pinned checkpoints now run actual LoRA updates, tokenize real documents, use attention masks, check adapter gradients and reload adapters. Qwen scores the real yes/no tokens. |
| Dev Knowledge Base sample missed major structure | Confirmed. The initial 42 shared URLs were a sample count. The full census found 773. The audit now orders complete sampled URL groups and measures the resulting joins. |
| The uncapped parent result is circular | Agreed. The source of the evidence is a denominator, so the revised experiment measures evidence retention by tokenizer and token budget. |
| No frozen final test or human agreement | Still open. The entire current set was already used in development. Unseen, independently authored discussions and second annotators are required. NLI disagreement is measured separately. |
| Dependencies, logs, folder layout and Git | Added GPU dependency pins and preserved old and revised outputs separately. Revised reranker artifacts record input hashes, model revision, hardware and timing. A new directory tree, notebook, app or commit is orthogonal to the reviewed correctness issues. The project specification remains outside the implementation changes. |

## Measured results

The seed now has **11 development instances**, including two counterfactuals and ten with a known full match. BM25 multiparty Full@1 is 6/10. Mean recall of labeled positives is .71 at three, .925 at five and 1.00 at ten. The same corpus still fits in 24 documents. The figures describe the implementation, with no comparative claim beyond these development cases. [Revised lexical results](../experiments/revised/bm25.json)

| Nominal negative budget | Seed pools with enough partials | Seed selections changed | FreshStack pools with enough fully judged partials | FreshStack selections changed |
|---:|---:|---:|---:|---:|
| 2 | 10 | 0 | 269 | 78 |
| 4 | 6 | 0 | 184 | 70 |
| 6 | 6 | 0 | 137 | 52 |

The external analysis starts with 396 FreshStack queries containing two to five nuggets and a known complete chunk. Every missing nugget for an eligible partial chunk must have an explicit non-relevance judgment. Seeded document order isolates subset feasibility without a semantic-difficulty model. FreshStack's nugget labels do not encode configuration compatibility or a multiparty discussion. The different selections establish feasible contrasts on that dataset under the stated constraints. [Mining artifacts](../experiments/revised/mining_feasibility.json)

On five cases, Qwen3-Reranker at a 4,096-token limit ranked a known full match first in 2/4 answerable cases; the excluded case placed the incompatible solver document first. Dominant-speaker attribution did not change the five top document IDs. On a separate two-case run at 1,024 tokens, direct, generated, and reference-decomposition configurations found respectively 1/2, 2/2, and 0/2 full matches at rank one. One generated decomposition repeated discussion lines and omitted the OOB requirement. These short runs exercise the paths and expose failure cases. [Direct Qwen](../experiments/revised/qwen-reranker.json) · [Speaker attribution run](../experiments/revised/qwen-reranker-dominant.json) · [Decomposition](../experiments/revised/qwen-reranker-decomposition.json)

Two initial dialogue generations from the 0.6B chat model failed format validation. Two few-shot retries copied the demonstration instead of producing a new discussion. The raw artifacts remain available and were kept out of the evaluation labels. The 0.6B prompted ranker put a full match first for 0/2 cases. A stratified separate DeBERTa NLI screen agreed with 20/28 provisional cells, and with 0/4 curated contradictions. The screen uses excerpts and no joint-scope inference. [Prompted outputs](../experiments/revised/language_model.json) · [Retries](../experiments/revised/language_model_retry.json) · [NLI agreement](../experiments/revised/label_audit.json)

Qwen3-4B direct prompting ranked a full match first in 1/2 cases. BM25 using its rewrites did so in 2/2. The two-case run including model load, generation and scoring took 44.5 seconds and peaked at 8,004 MiB allocated on the RTX 3080. One 4B dialogue named the target Random Forest classifier and the other ended with an incomplete speaker turn. Across both models and the retry, **0/6 generated dialogues passed the initial format and answer-leakage gates**. This result favors improving the generator and checking a few outputs before requesting more generation compute. [4B outputs](../experiments/revised/language_model_4b.json) · [Dialogue audit](../experiments/revised/dialogue_audit.json)

| Checkpoint on one RTX 3080 | Real LoRA updates | Loss, before → after | Update time | Peak VRAM allocated |
|---|---:|---:|---:|---:|
| DeBERTa-v3-base, FP32 | 12 | .69294 → .69016 | .99 s | 2,573 MiB |
| Qwen3-Reranker-0.6B, BF16 | 12 | .72489 → 3.69e−7 | 1.34 s | 2,812 MiB |

Both runs reuse one positive/negative pair. Both inputs were truncated at 512 tokens. A BF16 DeBERTa attempt produced a nonfinite loss. The successful run used FP32 and explicitly initialized the scoring head and context pooler absent from the pretrained checkpoint. The timings exclude load and adapter serialization. [DeBERTa smoke](../experiments/revised/lora-deberta.json) · [Qwen smoke](../experiments/revised/lora-qwen-reranker.json)

The complete Dev Knowledge Base census found **427,107 rows, 21,470 literal URLs, 773 shared across splits, and 156,100 normalized duplicate excess rows**. Of 20,088 URLs with multiple distinct chunk IDs, only one had an internal gap. Sample reconstruction by concatenating chunks in order recovered split words such as LightGBM's `reference()` and XGBoost's `new_config`. Some pages are community, navigation or promotional content. The probes verify joins in the stored text. They cannot establish completeness or verify the text against every original upstream page. The census found 178 pgvector mentions and no pgvector-attributed URL, while LightGBM had four attributed rows. [Census and reconstruction probes](../experiments/audit/devbase_census.json)

At 512 document tokens, a prefix preserved all curated spans for **6/19** known positive pairs with either tokenizer. At 2,048 tokens, both preserved 12/19. The two query-ranked 256-token passages retained all evidence in **4/19** for BGE and **6/19** for Qwen's tokenizer. Budgets omit query and template overhead. This measures retention for the chosen evidence spans, not the whole page's sufficiency. [Token audit](../experiments/revised/token_budgets.json)

## Answers to the initialization questions

1. **Corpus.** Use pinned official repositories for main training data. Use FreshStack for external coverage checks and ProCIS for the distinct Wikipedia augmentation question.
2. **Coherent support.** The seed contains 19 positive scenario–document pairs with located evidence. Corpus-scale yield remains unmeasured.
3. **Representation.** Index coherent passages with source and parent IDs. Fetch more parent context when candidate evidence is distributed. Specific budgets need to be selected on development data.
4. **Generation strategy.** Start with document-first for traceable supervision and independently authored task-first for evaluation. Relative quality and cost have yet to be measured against independent judgments.
5. **Label reliability.** Evidence offsets and config scopes are checked. NLI agreed on 20/28 reviewed cells. Independent human agreement remains unknown.
6. **Genuine partials.** Six seed cases have four partials. FreshStack offers many fully judged partials, with a different relevance setup.
7. **Sampling.** Use subset optimization with matched strata as the primary balanced intervention. Measure actual difficulty and length shifts before training.
8. **Candidate recall.** The initial cutoff of ten approached saturation. No most-effective retriever is established for the intended corpus.
9. **Strongest ranker.** No defensible winner with the present sample. Rerankers can score well on individual cases and still miss essential deployment constraints.
10. **Failures.** A Qwen reranker preferred the incompatible LogisticRegression configuration and missed full candidates on the forest and vector deployment cases.
11. **Decomposition.** Generated decomposition and reference decomposition both run. Two compared cases and extraction omissions do not resolve the hypothesis.
12. **Research question.** The effect of selecting different failure identities remains testable, conditional on a larger matched candidate pool. [MultiConIR](https://aclanthology.org/2025.findings-emnlp.726/) · [SynH-Rank](https://arxiv.org/abs/2607.17139)
13. **Fine-tune.** Begin with DeBERTa and replicate the primary comparison on Qwen if matched pairs support the intervention. Keep BGE training secondary.
14. **Scale and compute.** Next aim for 50–100 independently reviewed development cases from two or three domains. Short-pair LoRA fits in roughly 2.6–2.8 GiB allocated. Estimate broader training after profiling realistic input lengths and batches.
15. **Mandatory work.** Keep independent review, exact documented support, a strong prompted baseline and stage-aware decomposition, the counterfactual diagnostics and a matched direct-training comparison. Additional model sweeps can wait.
16. **Communicate to Sasha.** Report that full-data duplicate and split-overlap checks changed the corpus decision, that near-miss balancing is feasible on published qrels, and that the current technical seed cannot yet support a trained comparison.
17. **Course requirements open.** Independent validation and frozen final evaluation, the controlled learned comparison, repeated seeds and a mini-paper. [Course requirements](https://www.apartsin.com/teaching/guides/project-requirements.html)
18. **Next milestone.** Grow and blind-review the candidate pools, report sampler divergence under difficulty and count controls, and freeze independent test families. The final test remains empty in the split manifest.
