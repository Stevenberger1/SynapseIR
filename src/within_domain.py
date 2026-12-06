"""Score unseen scikit-learn families using the existing checkpoints."""

import argparse
import time

from .context_experiment import NEXT
from .milestone import DATA, template, visible_passage
from .milestone_models import scores_artifact
from .pilot import BM25, ROOT, annotation, load, write
from .pretrained import RANK_INSTRUCTION, qwen_batch, yes_no_ids

DOC_PATH = "data/next_milestone/within_domain_docs.json"
CASES_PATH = "data/next_milestone/within_domain_cases.json"
REQS = {
    "classifier": "Predict discrete labels with a classifier.",
    "importance": "Expose impurity-based feature importance on the fitted estimator.",
    "random_state": "Allow setting a random seed for repeatable training.",
    "missing": "Support missing feature values natively.",
    "categories": "Specify categorical input features.",
    "weights": "Permit user-specified weights for classes.",
    "early": "Stop training early based on held-out validation performance.",
    "warm": "Reuse the previous fitted solution in a subsequent fit.",
    "layers": "Specify the widths of the hidden layers.",
}
COMBINATIONS = (
    ("classifier", "importance"), ("classifier", "importance", "random_state"),
    ("classifier", "missing"), ("classifier", "missing", "categories"), ("classifier", "weights", "missing"),
    ("classifier", "weights", "categories"), ("classifier", "weights", "early"),
    ("classifier", "layers"), ("classifier", "layers", "early"), ("classifier", "layers", "warm"),
    ("classifier", "early", "warm"), ("classifier", "early", "random_state"),
)


def make_cases():
    docs = load(DOC_PATH)
    old = [*load("data/processed/documents.json"), *load(DATA / "source_documents.json")]
    if {d["url"].partition("#")[0] for d in docs} & {d["url"].partition("#")[0] for d in old}:
        raise ValueError("An earlier source family entered within-domain development")
    if {d["sha256"] for d in docs} & {d["sha256"] for d in old}:
        raise ValueError("An earlier document's exact content entered development")
    coverage = {key: {} for key in REQS}
    for doc in docs:
        name = doc["id"]
        intro = doc["text"].splitlines()[0]
        coverage["classifier"][name] = intro if name.endswith("Classifier") else ["contradicted", intro]
        coverage["random_state"][name] = "random_state : int, RandomState instance"
        if name.startswith("AdaBoost"):
            coverage["importance"][name] = "feature_importances_ : ndarray"
        if name.startswith("Hist"):
            coverage["missing"][name] = "This estimator has native support for missing values (NaNs)."
            coverage["categories"][name] = "categorical_features : array-like"
            coverage["early"][name] = ["supported", "validation_fraction : int or float or None", "early_stopping=True,validation_fraction>0"]
            coverage["warm"][name] = "warm_start : bool, default=False"
        if name == "HistGradientBoostingClassifier":
            coverage["weights"][name] = "class_weight : dict or 'balanced'"
        if name.startswith("MLP"):
            coverage["layers"][name] = "hidden_layer_sizes : array-like of shape"
            coverage["early"][name] = ["supported", "early_stopping : bool, default=False", "early_stopping=True,solver=adam|sgd"]
            coverage["warm"][name] = "warm_start : bool, default=False"
    topic = "We need a documented scikit-learn estimator for a new tabular prediction workflow."
    cases = []
    for i, needs in enumerate(COMBINATIONS, 1):
        judgments = {d["id"]: {**annotation(needs, d, coverage), "same_domain": True} for d in docs}
        sid = f"within-ml-{i:02d}"
        cases.append({"id": sid, "requirements": list(needs), "topic": topic,
                      "queries": [template(topic, needs, REQS, f"42:{sid}")],
                      "candidate_ids": [d["id"] for d in docs],
                      "positive_ids": [d for d, j in judgments.items() if j["joint"]],
                      "judgments": judgments, "label_origin": "provisional source profiles"})
    write(CASES_PATH, {"cases": cases, "requirements": REQS, "test": []})
    index = BM25({d["id"]: d["title"] + "\n" + d["text"] for d in docs})
    write(NEXT / "within_domain_bm25.json", scores_artifact(cases, [index.score(s["queries"][0]) for s in cases]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-checkpoints", action="store_true")
    args = parser.parse_args()
    if not args.score_checkpoints:
        make_cases()
        return

    import torch
    import transformers as tr
    from peft import PeftModel

    if torch.cuda.device_count() != 1:
        parser.error("Expose one GPU")
    start = time.perf_counter()
    cases = load(CASES_PATH)["cases"]
    docs = {d["id"]: d for d in load(DOC_PATH)}
    pinned = load("configs/models.json")
    inputs = [(s["queries"][0], [visible_passage(docs[d], s["queries"][0]) for d in s["candidate_ids"]]) for s in cases]
    predictions = {}
    name, rev = pinned["qwen-reranker"]
    tok = tr.AutoTokenizer.from_pretrained(name, revision=rev, padding_side="left")
    qwen = tr.AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=torch.float16).cuda().eval()
    yes, no = yes_no_ids(tok)
    with torch.inference_mode():
        rows = []
        for case, (query, text) in zip(cases, inputs, strict=True):
            encoded, _ = qwen_batch(tok, query, text, 1024, RANK_INSTRUCTION)
            logits = qwen(**encoded.to("cuda"), logits_to_keep=1, use_cache=False).logits[:, -1].float()
            rows.append(dict(zip(case["candidate_ids"], (logits[:, yes] - logits[:, no]).tolist(), strict=True)))
        predictions["qwen"] = scores_artifact(cases, rows)
    del qwen, logits, encoded
    torch.cuda.empty_cache()
    name, rev = pinned["deberta"]
    tok = tr.AutoTokenizer.from_pretrained(name, revision=rev)
    for mode in ("initial", "N1", "N2", "N3"):
        torch.manual_seed(42)
        base = tr.AutoModelForSequenceClassification.from_pretrained(name, revision=rev, num_labels=1,
                                                                   dtype=torch.float32).cuda()
        base.classifier.reset_parameters()
        base.pooler.dense.reset_parameters()
        model = base if mode == "initial" else PeftModel.from_pretrained(base, ROOT / "data/raw/milestone_adapters" / mode)
        model.eval()
        rows = []
        with torch.inference_mode():
            for case, (query, text) in zip(cases, inputs, strict=True):
                items = tok([query] * len(text), text, truncation="only_second", max_length=512, padding=True,
                            return_tensors="pt").to("cuda")
                scores = model(**items).logits[:, 0].float().tolist()
                rows.append(dict(zip(case["candidate_ids"], scores, strict=True)))
        predictions[mode] = scores_artifact(cases, rows)
        del model, base, items
    write(NEXT / "within_domain_checkpoints.json", {"conditions": predictions,
          "runtime_seconds": time.perf_counter() - start, "gpu": torch.cuda.get_device_name()})


if __name__ == "__main__":
    main()
