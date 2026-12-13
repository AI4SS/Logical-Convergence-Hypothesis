"""Decision margins and logical subspaces (Section 4.2 and Appendix C)."""

import numpy as np

from .geometry import _real_array


def logical_basis(mu_true, mu_false, mu_uncertain):
    """Return a two-column orthonormal basis for the truth and uncertainty contrasts."""
    mu_true = _real_array(mu_true, "mu_true")
    mu_false = _real_array(mu_false, "mu_false")
    mu_uncertain = _real_array(mu_uncertain, "mu_uncertain")
    if (
        mu_true.ndim != 1
        or mu_true.size < 2
        or mu_true.shape != mu_false.shape
        or mu_true.shape != mu_uncertain.shape
    ):
        raise ValueError("Centroids must be vectors of the same length with at least two entries.")
    midpoint = mu_true / 2 + mu_false / 2
    contrasts = np.column_stack((mu_true - mu_false, mu_uncertain - midpoint))
    if np.linalg.matrix_rank(contrasts) < 2:
        raise ValueError("Truth and uncertainty contrasts must be linearly independent.")
    return np.linalg.qr(contrasts, mode="reduced")[0]


def patch_effects(clean_true, clean_other, forward, reverse, *, min_gap=0.05):
    """Return CIE and Drop as ratios of sums over pairs with clean gap above min_gap."""
    clean_true = _real_array(clean_true, "clean_true")
    clean_other = _real_array(clean_other, "clean_other")
    forward = _real_array(forward, "forward")
    reverse = _real_array(reverse, "reverse")
    if (
        clean_true.ndim != 1
        or clean_true.size == 0
        or clean_true.shape != clean_other.shape
        or clean_true.shape != forward.shape
        or clean_true.shape != reverse.shape
    ):
        raise ValueError("Decision margins must be nonempty arrays of the same length.")
    min_gap = _real_array(min_gap, "min_gap")
    if min_gap.ndim != 0 or min_gap < 0:
        raise ValueError("min_gap must be a nonnegative scalar.")
    gaps = clean_true - clean_other
    include = gaps > min_gap
    if not include.any():
        raise ValueError("At least one clean margin gap must exceed min_gap.")
    total_gap = gaps[include].sum()
    cie = (forward[include] - clean_other[include]).sum() / total_gap
    drop = (clean_true[include] - reverse[include]).sum() / total_gap
    return float(cie), float(drop)


def rank_heads(effects):
    """Rank (layer, head) keys by mean forward CIE on TF and TN discovery pairs.

    Each value is a pair of forward recoveries from patch_effects. Use only
    discovery triplets and freeze the chosen keys before evaluating held-out data.
    """
    scores = {}
    for head, pair in effects.items():
        pair = _real_array(pair, "effects")
        if pair.shape != (2,):
            raise ValueError("Supply one True/False and one True/Uncertain recovery.")
        scores[head] = float(pair.mean())
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def mediation(effect, frozen_effect):
    """Signed contribution of a downstream MLP relative to the active path."""
    values = _real_array([effect, frozen_effect], "effects")
    if values.shape != (2,) or values[0] == 0:
        raise ValueError("Expected scalar effects with nonzero active effect.")
    return float((values[0] - values[1]) / values[0])
