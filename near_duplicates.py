"""Find held-out questions that are too close to ones already in this repository.

Exact matching isn't enough: on 2027-01-01 a held-out question got through that
differed from a development question only by the word "SMILES".
"""
import re
from difflib import SequenceMatcher

REFUSE = 0.85  # effectively the same question
REVIEW = 0.60  # similar enough that a person should look


def words(query):
    """Lowercase words, without structures, punctuation or the word SMILES."""
    kept = [w for w in query.split() if not re.search(r"\w[=#(\[]|[=#\[\]@]", w)]
    found = re.findall(r"[a-z0-9]+", " ".join(kept).lower())
    return [w for w in found if w != "smiles"]


def similarity(a, b):
    a, b = words(a), words(b)
    if not a or not b:
        return 0.0
    shared = len(set(a) & set(b)) / len(set(a) | set(b))
    return max(shared, SequenceMatcher(None, a, b).ratio())


def closest(case, seen):
    """Return (similarity, seen case) for the nearest seen question."""
    return max(((similarity(case["query"], s["query"]), s) for s in seen), key=lambda p: p[0])
