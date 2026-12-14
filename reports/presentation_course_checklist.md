# Course requirements and wrap-up checklist

This maps Sasha Apartsin's current thirteen core requirements, six graduate requirements and assessment dimensions to concrete evidence. Presentation outlines and notes are ready. The remaining rows require the team's human inputs or actual submission artifacts. [Official project requirements](https://www.apartsin.com/teaching/guides/project-requirements.html) | [Assessment criteria](https://www.apartsin.com/teaching/guides/project-assessment-criteria.html)

| Official requirement | Existing evidence | Remaining work |
| --- | --- | --- |
| 1. Domain understanding | Technical group decision examples and four-paper synthesis in the evidence packet | Rehearse why jointly applicable documentation differs from ordinary topic retrieval |
| 2. Significance and value | Developer decision-support use case and observed failure categories | Keep organizational time savings outside the measured claims |
| 3. Formulation | Ordered turns, candidate documents, joint satisfaction, separate retrieval and rejection endpoints | Show the input and output trace in both talks |
| 4. Novelty | Unchanged technical document negatives with requirement-level coverage and controlled comparisons | Present scope and empirical findings. Position balancing alongside the published precedence |
| 5. State-of-the-art research | ProCIS, FollowIR, FreshStack and MultiConIR primary-source comparison | Retain primary citations and show how each work changed the design |
| 6. Acquisition and generation | Pinned source archive, versioned technical labels and candidate audits | Complete the consent and source-family checks for genuine final cases |
| 7. EDA and baselines | Published dataset counts, token distributions, overlap checks and matched open table | Preserve units and explain each figure in the talk |
| 8. Multiple approaches | Classical, dense, fusion, BGE encoder, zero-shot chat, pretrained specialized Qwen, and LoRA-adapted Qwen on the same development cohort | Add held-out results only after real review and freeze |
| 9. Results presentation | Slide-level notes, figures, paired intervals and concrete success/failure examples | Assemble the submission decks using the outlines |
| 10. Repository and reproducibility | Pinned inputs and models, saved predictions, scripts, transfer checks and offline replay | Keep the submitted deck values aligned with the published JSON |
| 11. Rigor and iteration | Matched budgets, three ordinary 4B seeds, context and sampling diagnostics, source checks and split controls | Finish independent adjudication and report uncertainty |
| 12. Progress and feedback | Pilot corrections, verified trainer and audits, latest baseline gap filled, validation tool and protocols | Capture instructor feedback and team decisions |
| 13. Technical depth | Scope-aware labels, uncertainty-vs-contradiction, open-vs-fixed evaluations and rejection | Be prepared to defend evidence selection and comparison limits |
| Graduate 1. Substantial application | Multiparty technical retrieval with versioned documents, corpus-scale retrieval and controlled evaluations | Demonstrate the real saved ranking trace |
| Graduate 2. Deep related work | Verified four-paper comparison with methods, metrics and project implications | Keep paper-specific metric definitions when presenting numbers |
| Graduate 3. Research contribution | Requirement-level supervision and reproducible investigation of partial sampling under conversational input | Keep claims at the supported intervention and cohort |
| Graduate 4. Strong and varied models | BGE cross-encoder, Qwen embedding, prompted Qwen, specialized Qwen reranker and fine-tuned LoRA variants | Benchmark-specific state-of-the-art status was not established. Identify the recent strong evaluated method without a leadership claim |
| Graduate 5. Research-grade experiments | Ablations, seed replication, shared retrieval pool, external benchmarks, paired intervals and qualitative checks | Complete genuine human review and held-out experiment |
| Graduate 6. Academic report | Evidence bundle and structured methodology ready for writing | Write the course mini-paper after the presentation plan and evidence have been reviewed. Include abstract, motivation, prior work, methods, setup, results, discussion, limitations and conclusions |

The six assessment dimensions map as follows. Domain expertise is shown by the source-grounded cases. Solution-space depth is shown by the matched model table. Novelty and reuse are explained in the literature comparison. Rigor is evidenced by the archived plans, experimental controls and independent protocol. Presentation readiness comes from the figures, outlines and demonstration. Reasonable effort is supported by the completed audits, training interventions and replications. [Evidence packet](presentation_evidence.md) | [Full experimental record](final_checks.md)

## Prioritized completion plan

Timing below is dependency-based because official session dates and named owners were not provided. Assign real team members and calendar dates before presenting this slide.

| Priority | Responsible role | Latest useful milestone | Output | Risk and fallback |
| --- | --- | --- | --- | --- |
| 1. Blind relevance review | Independent reviewers A and B, then a distinct adjudicator | Start immediately and close before the final rehearsal | 87 paired decisions, agreement, adjudicated open bounds | Reviewer delay. Preserve provisional and unresolved counts in the deck |
| 2. Independent case collection | Independent case authors and coordinator | Before the registered scoring slot | Consented multiparty cases, multiple valid alternatives and source-family exclusions | Insufficient genuine cases. Keep the final technical result pending |
| 3. Sealed test | Coordinator and scoring operator | After authentic labels and freeze, before final results are locked | Registered 4B primary comparison and compact secondary comparisons with uncertainty | Missing checkpoint or cases. Recover the pinned artifacts or omit the held-out estimate |
| 4. End-to-end external protocol | Evaluation lead | After a suitable corpus and authentic qrels exist | A separately frozen end-to-end retrieval protocol | Current registration evaluates fixed-pool reranking. Preserve that endpoint and document the extension |
| 5. Submission | Presenters and repository owner | Final rehearsal and course submission | Consistent slides, repository, demonstration and research mini-paper | Awaiting independent results. Use the archived evidence with explicit status and limitations |

## Retrieved-negative experiment decision

The fixed/open gap alone cannot isolate whether constructed negatives differ from real retrieval mistakes. There are at least 10 known-reference shortlist misses, provisionally valid alternatives, unjudged candidates and passage-visibility failures. Training on retrieved negatives could affect the ranking errors, while these other mechanisms have separate causes. Prioritize adjudication. Revisit the hypothesis only if an error audit finds a substantial set of resolved, within-shortlist partial-match failures. A later study would use training-only conversations, verified retrieved negatives and a matched update and candidate budget outside the sealed test. No new training was started for this presentation package.

## Operational notes

The proposal specification and repository proposal coverage were available. A SynapseIR proposal deck was not located in the checked workspace or the local presentation directories searched. The midterm outline uses the specification and existing project history for the proposal-to-midterm comparison.

The two targeted missing reranking baselines and the dense query re-encoding ran on one university RTX 3080 at a time. The raw output and query-vector transfer were checksum verified and kept under `data/raw/wrap/` on the PC. Worker staging was removed. EDA, rank recovery, reporting and the replay ran on CPU. Public outputs contain derived metrics and ranked source pointers. Review files, held-out inputs and source passages remain private. [Reviewer workflow](independent_validation.md) | [Held-out protocol](../data/final_checks/independent_test_intake.md)
