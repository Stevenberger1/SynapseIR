# Independent technical final test

The final cases are pending collection from independent authors. Use genuine, consented technical discussions with at least two participants. Preserve the observed turns and anonymize personal and project information. Stop the transcript at the point where a recommendation is useful. Keep the candidate source and review packet private.

## Coordinator intake

Use one JSON file with `source_family_reviewed` and `cases`. Start with `{"source_family_reviewed": false, "cases": []}`. Set the confirmation to true after checking the candidate families against the development and training inventories. Each case has these fields.

| Field | Content |
| --- | --- |
| `id`, `author` | Opaque conversation ID and independent author ID |
| `conversation` | The anonymized text with each turn beginning with a speaker label followed by a colon |
| `real_conversation_and_permission_confirmed` | True when the coordinator has verified authenticity and permission |
| `requirements` | Two to five distinct individual requirements, phrased from the conversation |
| `candidates` | Two or more records with `source_url`, `source_family_url`, `version`, and the exact archived passage in `text` |
| `resampling_cluster` | Optional ID shared by related conversations for the bootstrap |
| `no_answer_reason` | For cases ultimately adjudicated as having no satisfactory option, give the reason in the frozen candidate universe |

Include plausible partial and conflicting candidates, and cases that have at least two valid alternatives. Include at least one case with three candidates so that multiple valid choices can coexist with a distractor. Check product and document lineage, version aliases and mirrors. The freeze validator checks known URL aliases, matching archived text, overlapping source families and duplicate conversations. Human review covers semantic duplication and equivalences the URL checks cannot detect.

Prepare reviewer files with the same procedure as the open judgments. Give each reviewer just their HTML file. The published protocol locks an existing pretrained 4B model and the ordinary seed-42 adapter as the primary pair, with both Qwen sizes and the declared adapters available as registered sensitivity comparisons. All arms use 512 tokens and the same coordinator-frozen candidate set. This is a fixed-pool evaluation. The existing open retrieval pipeline and depths are recorded separately. [Scoring registration](validation_registration.json)

```text
python -m scripts.research_review heldout --folder data/raw/validation/heldout --intake data/raw/independent_intake.json
python -m scripts.research_review adjudicate --folder data/raw/validation/heldout --a path/to/reviewer-a.json --b path/to/reviewer-b.json
python -m scripts.research_review finalize --folder data/raw/validation/heldout --a path/to/reviewer-a.json --b path/to/reviewer-b.json --decisions path/to/adjudicator.json
python -m scripts.freeze_reviewed_test data/raw/validation/heldout/independent_final.json data/raw/validation/heldout/freeze.json
python -m scripts.score_independent_test prepare data/raw/validation/heldout/independent_final.json data/raw/validation/heldout/freeze.json data/raw/validation/heldout/blind_plan.json
```

The coordinator keeps the adjudicated case file and review audit. Give the scoring operator the blinded plan and freeze manifest, with access to the registered checkpoint files. Run the scoring commands only after genuine review and freeze, using one authorized GPU. The launcher verifies the locked registration, the blind-plan digest and adapter file hashes. It uses an exclusive result tag in the plan folder.

```text
python -m scripts.validation_registration score --arm base-4b --plan data/raw/validation/heldout/blind_plan.json --freeze data/raw/validation/heldout/freeze.json
python -m scripts.validation_registration score --arm ordinary-4b --plan data/raw/validation/heldout/blind_plan.json --freeze data/raw/validation/heldout/freeze.json
```

Return the prediction files to the coordinator, who checks them against the registration and joins them to the sealed judgments.

```text
python -m scripts.score_independent_test evaluate data/raw/validation/heldout/independent_final.json data/raw/validation/heldout/freeze.json data/raw/validation/heldout/blind_plan.json --arm base-4b --predictions data/raw/validation/heldout/independent-base-4b-eval.json --output data/raw/validation/heldout/base-metrics.json
python -m scripts.score_independent_test evaluate data/raw/validation/heldout/independent_final.json data/raw/validation/heldout/freeze.json data/raw/validation/heldout/blind_plan.json --arm ordinary-4b --predictions data/raw/validation/heldout/independent-ordinary-4b-eval.json --baseline data/raw/validation/heldout/base-metrics.json --output data/raw/validation/heldout/ordinary-metrics.json
```

The primary endpoint is joint satisfaction at rank one on answerable cases. Report supported counts, bounds for unresolved choices, paired wins and losses, and the 95% cluster-bootstrap interval. The exact McNemar test assumes independent cases. Report no-answer false acceptance separately at the registered zero logit-margin threshold. Confirmed no-answer cases require a decisive adjudication of the frozen candidate universe. Keep FreshStack nugget coverage and ProCIS turn relevance as external diagnostics with their own endpoints. [Comparative validation report](../../reports/comparative_validation.md)
