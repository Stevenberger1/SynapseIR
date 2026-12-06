# Independent review and test freeze

Give reviewers the [blind capability packet](../data/next_milestone/blind_review.json) without the historical labels or model predictions. Two reviewers independently label the candidate–requirement cells and the joint configuration. For `supported` and `contradicted`, record a verbatim anchor and the applicable configuration, solver or version conditions. Use `unknown` where the document or selected context lacks enough evidence. Review whole documents for document labels and score passage visibility separately. Adjudicate scope disagreements before accepting a case.

Create the final test from independently authored conversations and unseen document families. Aim for 100–150 human-authored cases, with justified coverage across technologies and different requirement-failure patterns. The preparation and review teams must group near duplicates and related versions before declaring the split independent. Keep final labels inaccessible to anyone selecting prompts, training settings or representation variants. The project-generated [task-first drafts](../data/scaling/blind_task_first_development.json), [API cases](../data/scaling/blind_api_review.json) and [NLI disagreements](../data/scaling/blind_nli_disagreements.json) support development review.

The freeze validator accepts a reviewed JSON object with `annotated_source_families_reviewed` and `cases`. Each case includes `id`, `author`, `reviewers`, `adjudicator`, `conversation`, `requirements`, and `judgments`. Use reviewer pseudonyms. Each judgment provides `source_url`, `source_family_url`, `text`, `joint`, and a `requirements` mapping keyed by requirement ID. Each cell has a `label` and can include `evidence` and a list of compatible `scopes`. Source URLs and family URLs must identify the version and parent family where available. A jointly positive candidate needs support for every requirement and a compatible scope. Automated checks catch reused exact documents and conversations. Human review establishes semantic family and near-duplicate independence.

```text
python -m scripts.freeze_reviewed_test adjudicated_test.json final_test_manifest.json
```

The command validates provenance and writes a new manifest with a fingerprint of the adjudicated input. It refuses to overwrite an existing manifest. Current development and proposal artifacts contain no frozen test records.
