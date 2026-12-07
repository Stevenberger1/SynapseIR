"""Prepare matched 180-slot ProCIS arms and an enlarged source-checked challenge."""

import re
from collections import Counter
from urllib.parse import quote

from src.completion import DATA, OUT
from src.completion_eval import DIAGNOSTICS
from src.pilot import BM25, load, order, tokens, write

NEW = [
    ("wave-phase", "phase velocity", ("phase of the wave", "wavelength"),
     "Dana: We need a reference about waves to settle whether the motion of crests and information are the same.\n"
     "Jo: Focus on how a fixed point of phase travels and how to compute its speed from wavelength and period."),
    ("relativity-limit", "faster-than-light", ("propagation of information", "causality"),
     "Dana: The fiction group claims a signal can arrive outside the light cone.\n"
     "Jo: Find a general reference on superluminal information transfer and explain the problem of causal ordering."),
    ("isolated-atoms", "atomic physics", ("isolated system of electrons", "atomic nucleus"),
     "Dana: We are identifying a field for a proposal about the behavior of isolated atoms.\n"
     "Jo: Cover systems consisting of a nucleus and electrons, including the structure of the electron arrangement."),
    ("agency-mandate", "international atomic energy agency", ("peaceful use", "military purpose"),
     "Dana: Our briefing needs an international body dealing with atomic energy.\n"
     "Jo: The mandate should promote peaceful uses while trying to prevent military diversion."),
    ("food-production", "agriculture", ("cultivation", "fiber"),
     "Dana: Define the practice of cultivating or raising organisms.\n"
     "Jo: Our definition should account for plants and animals and for outputs besides food, including fibers."),
    ("study-farming", "agricultural science", ("multidisciplinary", "economic and social sciences"),
     "Dana: We need the field of study behind food production.\n"
     "Jo: Include how it draws on natural science, social science and economics. We don't want just the definition of farming."),
    ("ampere-current", "ampere", ("base unit of electric current", "international system of units"),
     "Dana: The lab has mixed up quantity and unit in its glossary.\n"
     "Jo: Find the SI base unit measuring current, including its conventional symbol."),
    ("polar-treaty", "antarctic treaty system", ("south of 60", "scientific"),
     "Dana: We need the treaty framework for the polar continent without a native human population.\n"
     "Jo: The same reference should identify the southern latitude boundary and the role of scientific research."),
    ("study-farming-revised", "agricultural science", ("multidisciplinary", "economic and social sciences"),
     "Dana: I initially asked for the source on raising plants and animals for food and fiber.\n"
     "Jo: Drop that definition from the brief. Our question is how the academic field draws on economics and social science as well as natural science."),
    ("measurement-revised", "astronomical unit", ("now defined", "149597870700"),
     "Dana: The note was going to explain the time standard that underlies civilian clocks.\n"
     "Jo: Keep that for another note. This one must explain the fixed metric definition replacing a distance based on Earth's orbit."),
    ("generic-treaty-revised", "treaty", ("agreement under international law", "sovereign states"),
     "Dana: I mentioned a specific agreement covering land south of a fixed latitude.\n"
     "Jo: Do not restrict the answer to that agreement. We need the general legal category of agreements entered by sovereign states and international organizations."),
    ("atomic-subject-revised", "atomic physics", ("isolated system of electrons", "atomic nucleus"),
     "Dana: The draft names an international agency that promotes peaceful uses.\n"
     "Jo: That organization belongs in an appendix. For this reference, explain the discipline concerned with a nucleus and its electrons as an isolated system."),
    ("wave-signal-revised", "faster-than-light", ("propagation of information", "causality"),
     "Dana: Our first example calculated how fast a wave crest moves from its wavelength and period.\n"
     "Jo: We need a source for a different issue. Address propagation of information beyond the relativistic light limit and the resulting causality problem."),
]

NEARBY = {"study-farming-revised": "agriculture", "measurement-revised": "international atomic time",
          "generic-treaty-revised": "antarctic treaty system", "atomic-subject-revised": "international atomic energy agency",
          "wave-signal-revised": "phase velocity"}


def main():
    wiki = load("data/raw/procis_milestone.json")["wikipedia"]
    slots = load("data/raw/accuracy_procis_candidates.json")
    prior = load("data/raw/procis_expanded_evaluation.json")
    seen = {d for row in slots for key in ("positives", "unjudged_lexical_candidates") for d in row[key]}
    safe = {d: text for d, text in wiki.items() if d not in seen}
    index = BM25({k: v[:6000] for k, v in safe.items()})
    old = load("data/learning/procis_development.json")["cases"]
    cases = [dict(row) for row in old]
    rejected = []
    for ident, title, anchors, query in NEW:
        if title not in safe or any(needle not in safe[title].casefold() for needle in anchors):
            rejected.append(ident)
            continue
        candidates = [d for d in order(index.score(query)) if d != title][:7]
        if ident in NEARBY and NEARBY[ident] in safe and NEARBY[ident] not in candidates:
            candidates[-1] = NEARBY[ident]
        cases.append({"id": ident, "family": ident, "conversation": query, "candidate_titles": sorted([title, *candidates]),
                      "positive_titles": [title], "evidence": list(anchors)})

    arms = {name: [] for name in ("original", "ordinary", "collective")}
    modified = []
    for row in slots:
        good, bad = row["positives"][0], row["unjudged_lexical_candidates"][0]
        label = re.compile(r"\b" + re.escape(good) + r"\b", flags=re.I)
        claims = []
        first_words = set()
        for statement in re.split(r"(?<=[.!?])\s+", wiki[good][:2200]):
            if not 65 <= len(statement) <= 255:
                continue
            clean = label.sub("the subject", statement)
            unique = {w for w in tokens(clean) if len(w) >= 5}
            if len(unique) < 4 or first_words and len(first_words & unique) / len(first_words | unique) > .35:
                continue
            claims.append(clean)
            first_words = unique
            if len(claims) == 2:
                break
        if len(claims) == 2 and len(modified) < 60:
            modified.append(row["id"])
            ordinary = f"Lee: I need a reference that covers these two points. {claims[0]} {claims[1]}"
            collective = f"Lee: I need a reference that covers these two points. {claims[0]}\nDana: {claims[1]}"
        else:
            ordinary = collective = row["query"]
        for key, query in (("original", row["query"]), ("ordinary", ordinary), ("collective", collective)):
            arms[key].append({"id": row["id"], "query": query, "ids": [good, bad],
                              "texts": [d.title() + "\n\n" + wiki[d][:2350] for d in (good, bad)]})
    def packed(ident, scope, query, ids, positives):
        return {"id": ident, "split": scope, "family": scope, "query": query,
                "answerable": bool(positives), "ids": ids, "positives": positives,
                "texts": [t.title() + "\n\n" + wiki[t][:2200] for t in ids],
                "states": {title: {"state": "positive" if title in positives else "unjudged",
                                   "coverage": 1. if title in positives else None} for title in ids}}

    collective = [packed(row["id"], "collective", row["conversation"], row["candidate_titles"], row["positive_titles"])
                  for row in cases]
    ordinary = [packed(row["id"], "ordinary", row["query"], row["candidates"], list(row["qrels"]))
                for row in prior["ordinary_prefixes"]]
    if any(seen.intersection(r["ids"]) for r in collective + ordinary):
        raise ValueError("ProCIS training and evaluation article pools overlap")
    diagnostics = load(DIAGNOSTICS)
    diagnostics["procis"] = ordinary + collective
    write(DIAGNOSTICS, diagnostics)
    write("data/raw/completion_procis_arms.json", arms)
    review_cases = [
        {"id": r["id"], "conversation": r["conversation"], "urls": [
            "https://en.wikipedia.org/wiki/" + quote(t.replace(" ", "_")) for t in sorted(r["candidate_titles"])]}
        for r in cases]
    write(DATA / "blind_procis_completion.json", {"status": "Independent human review pending.",
                                                  "batches": [review_cases[i:i+6] for i in range(0, len(review_cases), 6)]})
    write(OUT / "procis_protocol.json", {"training": {k: len(v) for k, v in arms.items()}, "augmented_slots": len(modified),
                                          "development": dict(Counter(r["split"] for r in ordinary + collective)),
                                          "rejected": rejected, "evaluation_article_overlap": False})
    print(len(slots), len(modified), len(ordinary), len(collective), rejected)


if __name__ == "__main__":
    main()
