"""Screen generated conversations with an independent NLI model."""

from collections import Counter

from .milestone import DATA, OUT
from .pilot import load, write


def main():
    import torch
    import transformers as tr

    torch.set_num_threads(2)
    model_id, revision = load("configs/models.json")["deberta-nli"]
    tokenizer = tr.AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = tr.AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision).eval()
    data = load(DATA / "scenarios.json")
    cases = {s["id"]: s for s in data["development"]}
    rows, counts = [], Counter()
    for row in load(OUT / "qwen-4b.json")["dialogues"]:
        case = cases[row["scenario"]]
        requirements = [data["requirements"][r] for r in case["requirements"]]
        evidence = []
        for version, text in (("template", case["queries"][0]), ("generated", row["generated"])):
            hypotheses = ["The participants require the solution to " + requirement[0].lower() + requirement[1:]
                          for requirement in requirements]
            inputs = tokenizer([text] * len(hypotheses), hypotheses, truncation="only_first",
                               max_length=512, padding=True, return_tensors="pt")
            with torch.inference_mode():
                probabilities = model(**inputs).logits.softmax(dim=-1)
            for hypothesis, distribution in zip(hypotheses, probabilities.tolist(), strict=True):
                scores = {model.config.id2label[i].casefold(): score for i, score in enumerate(distribution)}
                label = max(scores, key=scores.get)
                counts[f"{version}:{label}"] += 1
                evidence.append({"version": version, "hypothesis": hypothesis, "label": label, "scores": scores})
        rows.append({"scenario": case["id"], "automatic_issues": row["issues"], "nli": evidence})
    write(OUT / "dialogue_nli.json", {"model": model_id, "revision": revision, "counts": counts,
          "method": "Independent model screening, including rejected dialogues. Requires independent human review.",
          "results": rows})


if __name__ == "__main__":
    main()
