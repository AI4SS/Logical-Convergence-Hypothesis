"""Matched prompts for complete worlds and incomplete evidence (Appendix E)."""

from .geometry import OPERATORS, WORLDS


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected nonempty prompt text.")
    return value.strip()


def world_prompts(worlds, claims):
    """Return 18 prompts in world-major order, with identical claims across worlds."""
    if set(worlds) != set(WORLDS) or set(claims) != set(OPERATORS):
        raise ValueError(f"Expected worlds {WORLDS} and claims {OPERATORS}.")
    return [
        f"World: {_text(worlds[w])}\nStatement: {_text(claims[v])}\n"
        "Is the statement True or False? Answer:"
        for w in WORLDS for v in OPERATORS
    ]


def evidence_triplet(premises, query, *, true, false, uncertain):
    """Fix eleven premises and a query. Vary premise twelve in T, F, N order."""
    if isinstance(premises, str) or len(premises) != 11:
        raise ValueError("Supply the eleven shared premises as a sequence.")
    fixed = "\n".join(_text(p) for p in premises)
    alternatives = tuple(map(_text, (true, false, uncertain)))
    if len(set(alternatives)) != 3:
        raise ValueError("The three alternative premises must differ.")
    return [
        f"Premises:\n{fixed}\n{premise}\nQuery: {_text(query)}\n"
        "Options:\nA) True\nB) False\nC) Uncertain\n"
        "Answer with one letter (A, B, or C). The correct option is:"
        for premise in alternatives
    ]
