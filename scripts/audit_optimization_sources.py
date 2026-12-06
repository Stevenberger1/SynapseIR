"""Record source splits and field shapes without distributing benchmark payloads."""

import json
from itertools import islice
from urllib.request import urlopen

from src.optimization_data import OUT
from src.pilot import load, write


def get(url):
    with urlopen(url, timeout=15) as response:
        return json.load(response)


def shape(value):
    if isinstance(value, dict):
        return {key: type(v).__name__ for key,v in value.items()}
    return type(value).__name__


def main():
    hf = "https://huggingface.co/api/datasets/"
    fresh = get("https://datasets-server.huggingface.co/splits?dataset=freshstack%2Fqueries-oct-2024")
    dev = get(hf + "nuhmanpk/dev-knowledge-base")
    multi = get(hf + "Lux1997/MultiConIR_v2")
    linked_train = "https://storage.googleapis.com/gresearch/quest/train.jsonl"
    with urlopen(linked_train, timeout=15) as stream:
        quest = [json.loads(line) for line in islice(stream, 8)]
    wikipedia = load("experiments/audit/procis.json")
    archive = get("https://archive.org/metadata/procis")
    synthetic = load("experiments/milestone/multiconir_sample.json")
    fresh_profile = load("experiments/audit/freshstack.json")
    write(f"{OUT}/sources.json", {
        "dev_knowledge": {"source": "https://huggingface.co/datasets/nuhmanpk/dev-knowledge-base",
            "dataset_license": dev["cardData"]["license"], "upstream_document_terms_apply": True,
            "features": dev["cardData"]["dataset_info"]["features"], "splits": dev["cardData"]["dataset_info"]["splits"]},
        "freshstack": {"source": "https://github.com/fresh-stack/freshstack",
            "license": "CC-BY-SA-4.0 for published datasets", "query_splits": fresh["splits"],
            "corpus_fields": fresh_profile["corpus_fields"],
            "sample_query_fields": {key: val["query_fields"] for key,val in fresh_profile["topics"].items()},
            "use": "Methodology and reserved benchmark audit only."},
        "multiconir": {"source": "https://huggingface.co/datasets/Lux1997/MultiConIR_v2",
            "license_metadata": multi.get("cardData", {}).get("license"),
            "domains": synthetic["domains"], "fields": {key: value["fields"] for key,value in synthetic["books"].items()},
            "use": "Preserve benchmark separation; reproduce the perturbation methodology on original probes."},
        "quest": {"source": "https://github.com/google-research/language/blob/master/language/quest/README.md",
            "official_split_sampled": linked_train, "rows_inspected": len(quest),
            "schema": shape(quest[0]), "metadata_schema": shape(quest[0]["metadata"]),
            "documents_per_sample": [len(row["docs"]) for row in quest],
            "license_note": "Repository Apache-2.0 statement covers code and models. Training-data reuse was not assumed.",
            "inspection_only": True},
        "procis": {"source": "https://github.com/algoprog/ProCIS", "archive": "https://archive.org/details/procis",
            "archive_license_url": archive.get("metadata", {}).get("licenseurl"),
            "fields_by_split": {key: value["fields"] for key,value in wikipedia["examples"].items()},
            "historical_training_and_evaluation_protocol": "Distinct official splits; Wikipedia probes are kept separate; raw dialogue stays local."},
        "community_sources": {
            "stack_overflow": "Use revision-specific Creative Commons terms and attribution; the prototypes publish task paraphrases and provenance.",
            "github_discussions": "Check the discussion's contribution terms before importing text; public visibility alone supplies no dataset reuse decision.",
            "github_example": {"url": "https://github.com/pandas-dev/pandas/issues/39122",
                               "role": "Version-sensitive requirement about whether empty inputs affect the concatenated dtype. Use release documentation and executable examples to label it; no discussion text imported."},
            "ms_marco": "Separate noncommercial research terms; generic retrieval supervision, no requirement-cell judgments.",
            "coder": "Constraint polarity and topical/compatibility separation motivate probes; no outside training labels consumed."
        }})


if __name__ == "__main__":
    main()
