"""Prepare a source-checked collective challenge separate from the technical study."""

from urllib.parse import quote

from src.pilot import BM25, load, order, write

TASKS = (
    ("orbit-length", "measurement", "astronomical unit", ("earth to the sun", "149597870700 metres"),
     "We need an encyclopedia reference for the constants in our orbital simulator.",
     "Explain the length unit historically based on the Earth–Sun distance and give its current exact definition in metres."),
    ("atomic-timescale", "measurement", "international atomic time", ("atomic coordinate time", "coordinated universal time"),
     "We need an encyclopedia reference for the constants in our orbital simulator. The distances are already sourced.",
     "Find the international atomic timescale that underlies civil Coordinated Universal Time."),
    ("appeal-function", "courts", "appellate court", ("appeal of a trial court", "jurisdictions"),
     "One group member is describing how courts fit into a legal system.",
     "Explain the general court type that reviews decisions from lower courts without limiting us to one country."),
    ("final-federal", "courts", "supreme court of the united states", ("highest federal court", "appellate jurisdiction"),
     "One group member is describing how courts fit into a legal system.",
     "Use a reference on the particular US court with final federal authority and explain its appellate jurisdiction."),
    ("energy-laws", "energy", "thermodynamics", ("heat and temperature", "four laws"),
     "Our glossary needs an article explaining how energy is transferred in physical systems.",
     "Explain the field relating heat, temperature and work, and identify the laws governing them."),
    ("energy-cell", "energy", "electrochemical cell", ("chemical reactions", "electrical energy"),
     "Our glossary needs an article explaining how energy is transferred in physical systems.",
     "Describe the device that converts between chemical reactions and electrical energy, including the reverse direction."),
    ("resource-economy", "angola", "economy of angola", ("gdp", "oil"),
     "For a class we need a source about one aspect of Angola. The infrastructure and economy teams have different requests.",
     "Explain economic growth and the country's reliance on oil. Leave the transport inventory to the other team."),
)

NO_ANSWER = (
    ("opposed-measurement", "measurement", "Astronomical unit", "The same quantity cannot have length and time dimensions under both fixed definitions.",
     "We need one and the same unit. It must measure orbital distance in metres and be a time interval defined in seconds, with both definitions applying without conversion."),
    ("court-opposed", "courts", "Supreme court of the United States", "The jurisdiction requirement and its exclusion are incompatible for the same article.",
     "Find one court that has final federal appellate jurisdiction in the United States, but is barred from exercising any US federal appellate jurisdiction."),
)


def main():
    wiki = load("data/raw/procis_milestone.json")["wikipedia"]
    pool = load("data/raw/accuracy_procis_candidates.json")
    excluded = {doc.casefold() for group in pool for key in ("positives", "unjudged_lexical_candidates") for doc in group[key]}
    prior = load("data/raw/procis_expanded_evaluation.json")
    for subset in ("ordinary_prefixes", "collective_challenge"):
        for row in prior[subset]:
            for key in ("candidate_titles", "positive_titles", "candidates", "positives"):
                excluded.update(item.casefold() for item in row.get(key, []) if isinstance(item, str))
    old = load("data/optimization/wikipedia_challenge.json")["cases"]
    excluded.update(d.removeprefix("wiki:").casefold() for row in old for d in row["candidate_ids"])
    index = BM25({title: passage for title, passage in wiki.items() if title not in excluded})
    records = []
    for sid, family, positive, evidence, context, change in TASKS:
        if positive in excluded or not all(anchor in wiki[positive].casefold() for anchor in evidence):
            raise ValueError(f"No independent evidence for {sid}: {positive}")
        query = f"Lee: {context}\nNoa: {change}"
        shortlist = [doc for doc in order(index.score(query)) if doc != positive][:7]
        records.append({"id": sid, "family": family, "conversation": query, "candidate_titles": sorted([positive, *shortlist]),
                        "positive_titles": [positive], "evidence": list(evidence)})
    for sid, family, closest, reason, query in NO_ANSWER:
        title = closest.casefold()
        if title in excluded:
            raise ValueError(f"Overlapping evidence source for {sid}")
        shortlist = [doc for doc in order(index.score(query)) if doc != title][:7]
        records.append({"id": sid, "family": family, "conversation": f"Dana: We need one article for both conditions.\nJo: {query}",
                        "candidate_titles": sorted([title, *shortlist]), "positive_titles": [], "incompatibility": reason})
    write("data/learning/procis_development.json", {"status": "Source-checked reference positives; retrieved alternatives await independent adjudication.",
          "cases": records, "excluded_training_and_previous_evaluation_titles": len(excluded)})
    write("data/learning/blind_procis_review.json", {"cases": [
        {"id": r["id"], "conversation": r["conversation"],
         "candidate_urls": ["https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_")) for title in r["candidate_titles"]]}
        for r in records], "status": "Review each requirement and whether a single article covers them together."})
    print("ProCIS development cases", len(records))


if __name__ == "__main__":
    main()
