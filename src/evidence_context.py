"""Build context for reranking using only the observed query and source text."""

import re
from functools import lru_cache

from .pilot import BM25, order

SPEAKER = re.compile(r"^[^:\n]{1,40}:\s*")
TEMPLATE_PREFIX = re.compile(r"^(?:We need this capability\.|For my part, this is essential\.|Please include this\.)\s*")


def observed_queries(conversation):
    """Separate topic and utterances without consulting capability annotations."""
    turns = [TEMPLATE_PREFIX.sub("", SPEAKER.sub("", line)).strip() for line in conversation.splitlines() if line.strip()]
    if not turns:
        raise ValueError("A conversation must have at least one utterance")
    topic = turns[0]
    requests = [line for line in turns[1:] if line and line != "I will put the remaining agenda items in the meeting notes."]
    return topic, requests or [topic]


def coherent_passages(text, limit=850):
    """Keep headings and paragraph boundaries when possible, with a hard size limit."""
    if limit < 64:
        raise ValueError("Passage limit must allow a useful paragraph")
    passages = []
    heading = ""
    for match in re.finditer(r"\S.*?(?=\n[ \t]*\n|\Z)", text, flags=re.S):
        body = match[0].strip()
        if body.startswith("<!--") or body.startswith("{{< feature-state"):
            continue
        if re.match(r"^#{1,6} ", body):
            first, _, remainder = body.partition("\n")
            heading = first.strip("# ")
            body = remainder.strip()
        if not body:
            continue
        room = limit - min(len(heading), 120) - 2 if heading else limit
        while body:
            end = min(len(body), room)
            if end < len(body):
                cut = max(body.rfind("\n", 0, end), body.rfind(". ", 0, end) + 1, body.rfind(" ", 0, end))
                if cut > room // 2:
                    end = cut
            prefix = heading[:120] + "\n" if heading else ""
            passages.append(prefix + body[:end].strip())
            body = body[end:].lstrip()
    return list(dict.fromkeys(passages))


@lru_cache(maxsize=128)
def passage_index(text):
    passages = coherent_passages(text)
    return passages, BM25(dict(enumerate(passages))) if passages else None


def choose_context(doc, query, *, diversified=False, budget=2850):
    passages, index = passage_index(doc["text"])
    title = doc["title"]
    if not passages:
        return title
    _, requests = observed_queries(query)
    whole = index.score(query)
    if diversified:
        sources = [order(index.score(request)) for request in requests]
        prioritized = [ids[rank] for rank in range(4) for ids in sources if rank < len(ids)]
        prioritized.extend(order(whole))
    else:
        prioritized = order(whole)
    picked = []
    room = budget - len(title)
    for i in dict.fromkeys(prioritized):
        passage = passages[i]
        if len(passage) + 2 <= room:
            picked.append(passage)
            room -= len(passage) + 2
    return "\n\n".join([title, *picked])


def normalized(text):
    return " ".join(text.split())


def visible_evidence(context, judgment):
    text = normalized(context)
    return {r: normalized(cell["evidence"]["text"]) in text
            for r, cell in judgment["cells"].items() if "evidence" in cell}


def oracle_context(doc, query, judgment):
    # Diagnostic only: no label names or requirement text are put in the input.
    spans = sorted({(c["evidence"]["start"], c["evidence"]["end"]) for c in judgment["cells"].values()
                    if "evidence" in c})
    return "\n\n".join([doc["title"], *[doc["text"][a:b] for a, b in spans],
                       choose_context(doc, query, diversified=True, budget=1600)])
