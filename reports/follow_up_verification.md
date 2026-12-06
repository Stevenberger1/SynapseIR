# Reviewer follow-up verification

The implementation and previous experiments are preserved in local baseline commit `07f863d`. This follow-up uses the same development cases and preserves the original result files. The supplied `Project_Spec` is a separate untracked input.

## DeBERTa one-pair fit

The old smoke check accepted any increase in margin, including a change from about 0.0004 to 0.006. The new check requires a **final margin of at least 2.0**, finite LoRA gradients, a finite nonzero gradient on the scoring head's weight, and matching scores after adapter reload.

The run used the same classifier-versus-regressor pair. For this diagnostic, it supplied verbatim annotated source excerpts so that the support and contradiction were visible together. The original full documents would both truncate at 512 tokens. The evidence-bearing inputs were 211 and 213 tokens and neither truncated. DeBERTa's LoRA learning rate was 0.002 and its scoring head and pooler used 0.01.

| Measured on one RTX 3080 | Result |
|---|---:|
| Updates | 48 |
| Pair margin, before → after | −0.00057 → +75.87 |
| Pairwise loss, before → after | 0.69343 → 1.13 × 10⁻³³ |
| Largest absolute scoring-head weight gradient | 21.83 |
| Largest absolute LoRA gradient | 29.82 |
| Update time | 2.03 s |
| Peak allocated VRAM | 1,402 MiB |

An adapter reload reproduced the trained scores. These measurements establish that the pipeline can fit this development pair with visible evidence. The pair's input construction and learning rates are verification settings. [Fit artifact](../experiments/revised/lora-deberta-fit.json)

## Qwen3-4B dialogue and binary scoring

The dialogue generator now uses Qwen3-4B and a 512-token limit. The prompt specifies the speaker and colon format directly, keeps the decision unresolved, forbids proposing answers and avoids example dialogue. The run used four cases across scikit-learn and pgvector.

| Dialogue | Tokens | Format and answer-leakage checks | Author spot check |
|---|---:|---|---|
| Forest and out-of-bag scoring | 116 | Passed | “Distributed training” could imply a stronger infrastructure requirement than fitting with multiple workers. |
| Monotone classifier | 110 | Passed | Preserves classification, impurity importance, monotonicity and class weighting. |
| Build the vector index before loading rows | 105 | Passed | Treats the required pre-load timing as an open choice and introduces a possible future vector-format requirement. |
| Filtered vector search | 117 | Passed | Preserves post-scan filtering, continued scanning and strict HNSW ordering. |

All four outputs completed below the cap and passed the automated checks. The spot check flagged two for semantic review. None has an independent annotation or enters the labeled dataset. The GPU job also reranked the ten fixed `forest-oob` candidates. The whole process took 38.05 seconds and peaked at 8,004 MiB allocated. [Raw dialogues and ranking trace](../experiments/revised/language_model_qwen-4b_followup.json) · [Automated dialogue audit](../experiments/revised/dialogue_audit.json)

On the same prompting logits, the unconstrained top token was capitalized `Yes` or `No` for **all ten** candidates. The revised score aggregates exact single-token spellings across casing and optional leading space with log-sum-exp. The ordering on this case stayed the same: RandomForestRegressor first and RandomForestClassifier second. The grouped scores were +7.0 and +3.5 respectively. The regressor's leading token was `Yes`, so capitalization did not explain the error on this case. [Scoring trace](../experiments/revised/language_model_qwen-4b_followup.json)

## Data expansion gate

Keep the next collection focused on requirements that can fail independently on genuine documents. Before generating dialogue at scale, inspect which requirements fail together, collect diverse near misses, and have independent reviewers check the labels and configuration scopes. Freeze an independently authored final set before further research prompt or model selection. Fine-tuning comparisons still need a larger reviewed development set and a nonempty intervention under matched sampling.
