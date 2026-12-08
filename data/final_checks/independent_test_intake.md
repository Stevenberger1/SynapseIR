# Independent technical final test

Recruit authors to contribute genuine two-or-more-person technical discussions, with consent for any recordings or transcripts. Ask teams to work on an actual decision that needs documentation. Preserve natural turns, uncertainty and revisions. Capture the conversation only up to the point at which a recommendation would be useful. Replace names and project-specific identifiers before sharing. Record whether separate participants contributed distinct requirements. Keep this test separate from public diagnostic benchmarks.

Have an independent coordinator choose candidate sources from technology and document families absent from technical training and development. Store the source version, stable source URL, document-family URL and exact passage. Include candidates that satisfy different combinations of requirements. A disagreement or impossible request qualifies for the no-answer subset only after adjudication confirms that the agreed candidate universe contains no satisfactory source.

Use two independent reviewers with no access to model ranks or expected answers. They should record each requirement, the supporting or conflicting source span, and the scope or configuration in which it applies. For a positive recommendation, all essential requirements must hold together. The adjudicator records which verdict survives each disagreement and why.

Store the adjudicated inputs privately at `data/raw/independent_final.json`. Use a top-level `annotated_source_families_reviewed` boolean and a `cases` list. Each case needs an ID, independently identified author and reviewers, adjudicator, conversation, requirements and at least two candidate judgments. Each judgment needs the candidate and family URLs, passage text, per-requirement evidence and a Boolean joint verdict. The [freeze validator](../../scripts/freeze_reviewed_test.py) checks evidence spans, scope agreement, previously used sources and duplicate cases before creating the immutable manifest.

```text
python -m scripts.freeze_reviewed_test data/raw/independent_final.json data/raw/independent_final_freeze.json
```

Freeze the selected rankers, context limits and metrics before opening the final labels. Report rank-one joint satisfaction, opportunity-conditioned retrieval success and no-answer behavior separately. Keep ProCIS turn relevance and FreshStack nugget coverage as external checks with their original label meanings. [Review guidelines](../completion/review_guidelines.json)
