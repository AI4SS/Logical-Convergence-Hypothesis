"""Array operations for selective logical calibration and cross-model steering."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _finite_array(values: ArrayLike, name: str, ndim: int) -> NDArray[np.float64]:
    array = np.asarray(values)
    if array.ndim != ndim or np.iscomplexobj(array):
        raise ValueError(f"{name} must be a real array with {ndim} dimensions")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def fit_gate(
    features: ArrayLike, labels: ArrayLike, *, penalty: float = 50.0
) -> tuple[NDArray[np.float64], float]:
    """Fit the binary uncertainty gate on pre-MLP training activations.

    Features have shape (n, d). Label indices 0, 1, and 2 denote True, False,
    and Uncertain. The returned weights and intercept act on the original
    features. This fit requires scikit-learn.
    """
    features = _finite_array(features, "features", 2)
    labels = np.asarray(labels)
    penalty = float(_finite_array(penalty, "penalty", 0))
    if features.shape[0] < 2 or features.shape[1] == 0:
        raise ValueError("features must contain at least two rows and one column")
    if labels.shape != (len(features),) or not np.isin(labels, [0, 1, 2]).all():
        raise ValueError("labels must contain one class index (0, 1, or 2) per row")
    if penalty <= 0:
        raise ValueError("penalty must be positive")

    uncertain = labels == 2
    if uncertain.all() or not uncertain.any():
        raise ValueError("gate training requires both uncertain and certain examples")

    from .readout import _fit_linear

    model, mean, scale = _fit_linear(features, uncertain, penalty)
    weights = model.coef_[0] / scale
    intercept = float(model.intercept_[0] - mean @ weights)
    return weights, intercept


def uncertainty_gate(
    features: ArrayLike, weights: ArrayLike, intercept: float
) -> NDArray[np.float64]:
    """Evaluate the fitted sigmoid on pre-MLP activations without labels."""
    features = _finite_array(features, "features", 2)
    weights = _finite_array(weights, "weights", 1)
    intercept = float(_finite_array(intercept, "intercept", 0))
    if features.shape[1] == 0 or features.shape[1] != len(weights):
        raise ValueError("weights must have one coefficient per feature column")

    logits = features @ weights + intercept
    return np.exp(-np.logaddexp(0.0, -logits))


def readout_basis(answer_weights: ArrayLike, norm_scale: ArrayLike) -> NDArray[np.float64]:
    """Return the orthonormal (d, 2) basis for calibrated A/B/C readout.

    The input rows are the unembedding weights for A (True), B (False), and
    C (Uncertain). The B–C and A–C differences are scaled by the final norm
    weights before forming the basis.
    """
    weights = _finite_array(answer_weights, "answer_weights", 2)
    scale = _finite_array(norm_scale, "norm_scale", 1)
    if len(scale) < 2 or weights.shape != (3, len(scale)):
        raise ValueError("answer_weights must have shape (3, d) and norm_scale (d,) with d >= 2")

    contrasts = np.stack((weights[1] - weights[2], weights[0] - weights[2]), axis=1)
    contrasts *= scale[:, None]
    contrasts /= np.maximum(np.linalg.norm(contrasts, axis=0), 1e-12)
    if np.linalg.matrix_rank(contrasts) < 2:
        raise ValueError("the two scaled readout differences must be linearly independent")
    basis, _ = np.linalg.qr(contrasts)
    return basis


def calibrate(
    residual: ArrayLike,
    mlp_update: ArrayLike,
    basis: ArrayLike,
    gate: ArrayLike,
    strength: float,
) -> NDArray[np.float64]:
    """Subtract the gated projection of the final MLP update.

    Each residual row already includes the MLP update and precedes the final
    normalization. The basis has shape (d, k) with orthonormal columns. The
    gate supplies one value in [0, 1] per residual row.
    """
    residual = _finite_array(residual, "residual", 2)
    mlp_update = _finite_array(mlp_update, "mlp_update", 2)
    basis = _finite_array(basis, "basis", 2)
    gate = _finite_array(gate, "gate", 1)
    strength = float(_finite_array(strength, "strength", 0))
    rows, width = residual.shape
    if mlp_update.shape != residual.shape:
        raise ValueError("mlp_update must have the same shape as residual")
    if basis.shape[0] != width or not 1 <= basis.shape[1] <= width:
        raise ValueError("basis must have shape (d, k) with 1 <= k <= d")
    if not np.allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-5):
        raise ValueError("basis must have orthonormal columns")
    if gate.shape != (rows,) or np.any((gate < 0) | (gate > 1)):
        raise ValueError("gate must contain one value in [0, 1] per row")

    projection = (mlp_update @ basis) @ basis.T
    return residual - (strength * gate[:, None]) * projection


def transfer_direction(
    source: ArrayLike, target: ArrayLike, direction: ArrayLike, *, penalty: float = 50.0
) -> NDArray[np.float64]:
    """Transfer a source direction as M.T @ direction using paired anchor rows.

    The ridge map M minimizes ||source @ M - target||² + penalty * ||M||².
    Anchors are used as supplied. The function solves in the smaller of the
    source-feature and anchor spaces without constructing M.
    """
    source = _finite_array(source, "source", 2)
    target = _finite_array(target, "target", 2)
    direction = _finite_array(direction, "direction", 1)
    penalty = float(_finite_array(penalty, "penalty", 0))
    rows, width = source.shape
    if rows == 0 or width == 0 or target.shape[0] != rows or target.shape[1] == 0:
        raise ValueError("source and target must have nonempty, paired anchor rows")
    if direction.shape != (width,):
        raise ValueError("direction must have one coefficient per source column")
    if penalty <= 0:
        raise ValueError("penalty must be positive")

    if rows < width:
        gram = source @ source.T + penalty * np.eye(rows)
        anchor_coefficients = np.linalg.solve(gram, source @ direction)
    else:
        gram = source.T @ source + penalty * np.eye(width)
        anchor_coefficients = source @ np.linalg.solve(gram, direction)
    return target.T @ anchor_coefficients
