from scripts.live_demo import render
from scripts.open_review_coverage import paired


def test_shared_unknown_cancels_and_distinct_unknowns_widen_pair():
    left = {"same": ("same", "unknown"), "different": ("different", "reference")}
    right = {"same": ("same", "unknown"), "different": ("different", "unjudged")}
    verdict = lambda key: "positive" if key[1] == "reference" else "insufficient_evidence"
    assert paired(left, right, left.keys(), verdict) == ([-1, 0], {("different", "unjudged")})


def test_live_html_escapes_untrusted_conversation_and_archive_text():
    bad = "<script>alert(1)</script>"
    url = "https://example.org/docs"
    rankings = {key: [{"url": url, "title": bad, "score": 0.125}]
                for key in ("bm25", "semantic", "rrf", "pretrained", "adapted")}
    report = render({"conversation": bad, "consolidated_query": bad, "rankings": rankings, "passages": {url: bad}})
    assert bad not in report
    assert "&lt;script&gt;" in report
    assert "0.12500" in report
    assert all(heading in report for heading in ("BM25", "Qwen Embedding", "Pretrained reranker", "Adapted reranker"))

def test_supplement_can_extend_the_open_universe_without_polluting_an_older_report(tmp_path, monkeypatch):
    import json
    from scripts import open_review_coverage, summarize_completion

    root = tmp_path / "data/raw/validation"
    extra = root / "supplement"
    extra.mkdir(parents=True)
    monkeypatch.setattr(summarize_completion, "ROOT", tmp_path)
    monkeypatch.setattr(open_review_coverage, "pair_inventory", lambda: {("case", "new")})
    vote = {"case": "case", "reviewers": ["a", "b"], "adjudicator": "c", "evidence": "fixture"}
    (root / "open_human_adjudications.json").write_text(
        json.dumps({"judgments": [{**vote, "source_url": "original", "label": "fully_satisfies"}]}))
    (extra / "open_human_adjudications.json").write_text(
        json.dumps({"judgments": [{**vote, "source_url": "new", "label": "ambiguous_scope"}]}))
    loader = summarize_completion.independent_reviews
    assert loader({"case": {"urls": ["original"]}}) == {("case", "original"): "fully_satisfies"}
    assert loader({"case": {"urls": ["original", "new"]}})[("case", "new")] == "ambiguous_scope"
