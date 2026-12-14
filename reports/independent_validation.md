# Run the independent review

The coordinator uses the PC with the frozen archive and model outputs. The two reviewers each receive one self-contained HTML file. The reviewer files work locally in a browser and include the conversation, individual requirements, archived passage, source URL and recorded provenance. Open **Read the archived source** for additional sections from the captured source. The handoff withholds previous judgments, model identities, scores and ranks. Keep the public result tables and coordinator files outside the reviewer handoff.

The original packet has 87 items. The nine-method follow-up adds a separate 276-item packet under `data/raw/validation/supplement/`. It uses the same reviewer and adjudication procedure and preserves the original handoff. The technical report carries the exact supplementary commands and relevance bounds. [Supplementary review and technical completion](technical_completion.md)

## Open review handoff

Run this once in the repository to build the 87-item handoff under `data/raw/validation`. The generator refuses to overwrite an existing handoff. To create a clean copy, use a fresh folder through `--folder`.

```text
python -m scripts.research_review open
```

Send `reviewer-a.html` to one reviewer and `reviewer-b.html` to the other. Each reviewer opens their copy, enters a distinct review ID and works independently. The item selector shows completed judgments. Browser storage remembers progress when available. **Save draft file** produces a portable checkpoint. **Resume draft** opens a saved checkpoint. **Export completed review** checks every item and downloads a JSON return.

Use the decision guide in the interface. Full satisfaction means one source supports all requirements together. Partial satisfaction means the source documents a narrower applicable option. Contradiction requires conflicting evidence or mutually exclusive scopes. Insufficient evidence leaves the result unresolved. Ambiguous requirements identify a material uncertainty in the requested scope. Cite a section or quote for positive and conflicting claims. For held-out cases, the evidence for each supported or contradicted requirement must be a verbatim span in the supplied passage.

## Adjudication and recomputation

Keep the two completed JSON files private. Run the first command to generate `agreement.json` and the adjudicator's HTML. The agreement file records pre-adjudication joint and requirement-level raw agreement, Cohen's kappa, confusion matrices and disagreements. Kappa can be undefined when both reviewers use only the same category. The adjudicator enters their own ID and resolves each disputed verdict or scope. They then confirm the agreements and export their decisions. Run the second command with all three returned files.

```text
python -m scripts.research_review adjudicate --a path/to/reviewer-a.json --b path/to/reviewer-b.json
python -m scripts.research_review finalize --a path/to/reviewer-a.json --b path/to/reviewer-b.json --decisions path/to/adjudicator.json
python -m scripts.consolidate_validation
```

The validated output is `data/raw/validation/open_human_adjudications.json`. The regenerated tables and machine-readable results are saved alongside it. The report separates known-reference scores, provisional source-supported scores, and bounds using only original references and independent adjudication. An unresolved choice still contributes to the upper bound. The checked-in comparative table preserves the pre-review snapshot. Keep reviewer files, adjudications, private transcripts and archived text under `data/raw`, which Git excludes.

[Independent test intake and scoring](../data/final_checks/independent_test_intake.md) | [Comparative results snapshot](comparative_validation.md)
