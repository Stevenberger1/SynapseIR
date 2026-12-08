import json
import subprocess
import sys

import pytest

from scripts.research_review import agreement, build, join, validate_vote
from scripts import freeze_reviewed_test
from scripts.score_independent_test import fingerprint
from scripts.validation_registration import checked_registry, registration_hash


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def put(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def test_scopes_and_agreement():
    result = agreement(["supported", "contradicted"], ["supported", "supported"], ("supported", "contradicted"))
    assert result["observed"] == 0.5
    assert result["cohen_kappa"] == 0
    assert result["matrix"]["contradicted"]["supported"] == 1
    assert agreement(["supported"], ["supported"], ("supported",))["cohen_kappa"] is None
    item = {"id": "fixture", "requirements": ["x"], "passage": "contains this"}
    vote = {"label": "fully_satisfies", "evidence": "reason",
            "requirements": [{"label": "supported", "evidence": "made up"}]}
    with pytest.raises(ValueError, match="verbatim"):
        validate_vote(vote, item, strict_evidence=True)


def test_review_to_registered_metrics(tmp_path, monkeypatch):
    # All identities, passages and predictions in this fixture are artificial.
    intake_path = tmp_path / "intake.json"
    case = {"id": "fixture", "author": "fixture-author",
            "conversation": "Dana: I need function A.\nLee: It must also offer B.",
            "real_conversation_and_permission_confirmed": True, "requirements": ["A", "B"], "candidates": []}
    for key in ("a", "b", "c"):
        case["candidates"].append({"source_url": f"https://example.invalid/{key}/article",
                                   "source_family_url": f"https://example.invalid/{key}", "version": "fixture",
                                   "text": "Feature A and B are documented." if key != "c" else "Feature A; B is excluded."})
    put(intake_path, {"source_family_reviewed": True, "cases": [case]})
    build(tmp_path, "heldout", intake_path)
    coordinator = read(tmp_path / "coordinator.json")
    first = (tmp_path / "reviewer-a.html").read_text(encoding="utf-8")
    assert '"mapping"' not in first and "fixture-author" not in first
    assert "Source revision" in first and "Archived document passage" in first
    assert len(coordinator["items"]) == 3
    a, b, z = (tmp_path / f"{x}.json" for x in ("return-a", "return-b", "return-z"))

    def ballot(item):
        if item["url"].endswith("/c/article"):
            return {"id": item["id"], "label": "incompatible", "evidence": "B is excluded.",
                    "requirements": [{"label": "supported", "evidence": "Feature A"},
                                     {"label": "contradicted", "evidence": "B is excluded."}]}
        return {"id": item["id"], "label": "fully_satisfies", "evidence": "Both jointly available.",
                "requirements": [{"label": "supported", "evidence": "Feature A"},
                                 {"label": "supported", "evidence": "B are documented."}]}

    av = [ballot(item) for item in coordinator["items"]]
    bv = [ballot(item) for item in coordinator["items"]]
    changed = next(vote for vote in bv if vote["label"] == "fully_satisfies")
    changed["requirements"][0]["scope"] = "scope from reviewer B"
    put(a, {"role": "A", "reviewer": "fixture-a", "packet": coordinator["packet"], "votes": av})
    put(b, {"role": "B", "reviewer": "fixture-b", "packet": coordinator["packet"], "votes": bv})
    join(tmp_path, a, b, None)
    audit = read(tmp_path / "agreement.json")
    assert audit["overall"]["observed"] == 1
    assert [r["id"] for r in audit["disagreements"]] == [changed["id"]]
    put(z, {"role": "adjudicator", "reviewer": "fixture-z", "packet": coordinator["packet"], "confirmed": True,
            "votes": [vote for vote in av if vote["id"] == changed["id"]]})
    join(tmp_path, a, b, z)

    sealed, freeze, plan, pred, metrics = (
        tmp_path / name for name in ("independent_final.json", "freeze.json", "plan.json", "pred.json", "metrics.json"))

    def run(module, *args):
        return subprocess.run([sys.executable, "-m", module, *map(str, args)], text=True, capture_output=True)

    old_load = freeze_reviewed_test.load
    monkeypatch.setattr(freeze_reviewed_test, "inputs", lambda extended: ({"train": [], "evaluation": {}}, {}, []))
    monkeypatch.setattr(freeze_reviewed_test, "load", lambda path: []
                        if str(path) == "data/raw/accuracy_authored_documents.json" else old_load(path))
    with monkeypatch.context() as context:
        context.setattr(sys, "argv", ["freeze_reviewed_test", str(sealed), str(freeze)])
        freeze_reviewed_test.main()
    result = run("scripts.score_independent_test", "prepare", sealed, freeze, plan)
    assert result.returncode == 0, result.stderr
    assert read(freeze)["blind_plan_sha256"] == fingerprint(plan)
    assert read(plan)["fixed"][0]["positives"] == []
    scores = {url: (2 if "/a/" in url else 1) for url in read(plan)["fixed"][0]["ids"]}
    reg = checked_registry()
    arm = reg["arms"]["base-4b"]
    payload = {"plan_sha256": fingerprint(plan), "registration_sha256": registration_hash(),
               "adapter_sha256": None, "adapter_config_sha256": None, "revision": arm["revision"],
               "config": {"scope": "fixed", "context": 1024, "batch": 4, "offset": 0,
                          "limit": 0, "model": arm["model"], "adapter": None},
               "predictions": [{"id": "fixture", "scores": scores}]}
    put(pred, payload)
    check = ("evaluate", sealed, freeze, plan, "--arm", "base-4b", "--predictions", pred, "--output", metrics)
    result = run("scripts.score_independent_test", *check)
    assert result.returncode and "frozen arm" in result.stderr
    payload["config"]["context"] = 512
    put(pred, payload)
    result = run("scripts.score_independent_test", *check)
    assert result.returncode == 0, result.stderr
    final = read(metrics)
    assert final["metrics"]["known_full_at_1"] == 1
    assert final["answerable_rank_one_correct_bounds"] == [1, 1]
