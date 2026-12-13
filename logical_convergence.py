"""NumPy measurements for world-grounded logical representations."""

import numpy as np


OPERATORS = ("A", "I", "Y", "O", "E", "U")
WORLDS = ("alpha", "beta", "gamma")
TRUTH = np.array(
    [
        [1, 1, 0, 0, 0, 1],
        [0, 0, 0, 1, 1, 1],
        [0, 1, 1, 1, 0, 0],
    ],
    dtype=float,
)
TRUTH.flags.writeable = False


def _real_array(values, name):
    values = np.asarray(values)
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real.")
    values = values.astype(float, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite.")
    return values


def _matrix(rows, name):
    rows = _real_array(rows, name)
    if rows.ndim != 2 or 0 in rows.shape:
        raise ValueError(f"{name} must be a nonempty two-dimensional matrix.")
    return rows


def _center(rows):
    # Shift before taking the mean so identical rows give exact zeros.
    shifted = rows - rows[:1]
    return shifted - shifted.mean(axis=0)


def world_center(states):
    """Average (N, 3, 6, D) states and center (3, 6, D) cells over worlds."""
    states = _real_array(states, "states")
    if states.ndim not in (3, 4) or states.shape[-3:-1] != TRUTH.shape or 0 in states.shape:
        raise ValueError("states must have shape (3, 6, D) or (N, 3, 6, D) with N, D > 0.")
    cell_means = states.mean(axis=0) if states.ndim == 4 else states
    return _center(cell_means)


def profiles(states):
    """Stack one row per operator, concatenating its centered world vectors."""
    return world_center(states).transpose(1, 0, 2).reshape(len(OPERATORS), -1)


def centered_gram(rows):
    """Return the linear Gram matrix of feature rows centered over samples."""
    centered = _center(_matrix(rows, "rows"))
    return centered @ centered.T


def _normalized_gram(rows):
    centered = _center(rows)
    scale = np.abs(centered).max()
    if scale == 0:
        raise ValueError("Linear CKA requires both centered Gram matrices to be nonzero.")
    centered /= scale
    gram = centered @ centered.T
    return gram / np.linalg.norm(gram)


def linear_cka(x, y):
    """Compare two feature matrices with the same number of paired rows."""
    x = _matrix(x, "x")
    y = _matrix(y, "y")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same number of rows.")
    similarity = np.sum(_normalized_gram(x) * _normalized_gram(y))
    return float(np.clip(similarity, 0, 1))


def hexagon_cka(states):
    """Compare operator profiles with the complete-world truth profiles."""
    return linear_cka(profiles(states), profiles(TRUTH[..., None]))


def _unit(vector, zero_message):
    scale = np.abs(vector).max()
    if scale == 0:
        raise ValueError(zero_message)
    scaled = vector / scale
    return scaled / np.linalg.norm(scaled)


def truth_axis(states):
    """Fit the unit direction from false to true world-centered cell means."""
    cells = world_center(states)
    true = TRUTH == 1
    contrast = cells[true].mean(axis=0) - cells[~true].mean(axis=0)
    return _unit(contrast, "The truth axis is undefined when true and false means coincide.")


def remove_axis(states, axis):
    """Normalize axis and return residual cells and the fraction of variance removed."""
    cells = world_center(states)
    axis = _real_array(axis, "axis")
    if axis.shape != (cells.shape[-1],):
        raise ValueError("axis must have one entry per feature.")
    axis = _unit(axis, "axis must be nonzero.")
    scale = np.abs(cells).max()
    if scale == 0:
        raise ValueError("The explained variance fraction requires nonzero centered cells.")
    scaled = cells / scale
    coordinates = scaled @ axis
    residual = scaled - coordinates[..., None] * axis
    energy = np.sum(scaled**2)
    # A roundoff-only residual has no geometry for scale-invariant CKA.
    tolerance = 8 * np.finfo(float).eps
    if np.sum(residual**2) <= tolerance**2 * energy:
        return np.zeros_like(cells), 1.0
    fraction = np.sum(coordinates**2) / energy
    return residual * scale, float(np.clip(fraction, 0, 1))


def pca2(rows):
    """Return two PCA scores per row, padding an unavailable component with zero."""
    centered = _center(_matrix(rows, "rows"))
    left, singular, _ = np.linalg.svd(centered, full_matrices=False)
    scores = left[:, :2] * singular[:2]
    return np.pad(scores, ((0, 0), (0, 2 - scores.shape[1])))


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
