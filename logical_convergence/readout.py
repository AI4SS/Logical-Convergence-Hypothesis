"""Behavioral and linear-readout diagnostics for True (0), False (1), Uncertain (2)."""

import numpy as np


def _class_vectors(**vectors):
    arrays = []
    for name, values in vectors.items():
        values = np.asarray(values)
        if (
            values.ndim != 1
            or values.dtype.kind not in "iuf"
            or not np.isin(values, (0, 1, 2)).all()
        ):
            raise ValueError(f"{name} must be a vector of class codes 0, 1, and 2.")
        arrays.append(values.astype(np.intp, copy=False))
    if any(array.size != arrays[0].size for array in arrays[1:]):
        raise ValueError("Class vectors must have the same length.")
    return arrays


def cohen_kappa(a, b):
    """Return kappa, or NaN when inputs are empty or both constant in the same class."""
    a, b = _class_vectors(a=a, b=b)
    if not a.size:
        return float("nan")
    a_rates = np.bincount(a, minlength=3) / a.size
    b_rates = np.bincount(b, minlength=3) / b.size
    expected = a_rates @ b_rates
    if expected == 1:
        return float("nan")
    return float(((a == b).mean() - expected) / (1 - expected))


def _feature_matrix(values, name):
    values = np.asarray(values)
    if values.ndim != 2 or 0 in values.shape or values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a nonempty real feature matrix.")
    values = values.astype(float, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite.")
    return values


def _fit_linear(train_features, train_labels, penalty):
    """Fit standardized logits and retain the training transform."""
    classes = np.unique(train_labels)

    from sklearn.linear_model import LogisticRegression

    mean = train_features.mean(axis=0)
    scale = np.maximum(train_features.std(axis=0, ddof=1), 1e-5)
    # Binary logistic stores the difference between two multinomial weights.
    if classes.size == 2:
        penalty /= 2
    classifier = LogisticRegression(solver="lbfgs", tol=1e-8, max_iter=1000)
    regularization = {"alpha": penalty} if "alpha" in classifier.get_params() else {"C": 1 / penalty}
    classifier.set_params(**regularization)
    classifier.fit((train_features - mean) / scale, train_labels)
    return classifier, mean, scale


def _predict_probe(train_features, train_labels, features, penalty):
    if np.unique(train_labels).size == 1:
        return np.full(features.shape[0], train_labels[0], dtype=np.intp)
    classifier, mean, scale = _fit_linear(train_features, train_labels, penalty)
    return classifier.predict((features - mean) / scale)


def heldout_probe(train_features, train_labels, features, *, penalty=20.0):
    """Fit on a fixed training set and predict rows of the held-out feature matrix.

    Standardization uses training means and sample deviations floored at 1e-5.
    The L2 penalty multiplies half the squared weight norm in the summed loss.
    A one-class training set predicts its sole observed class.
    """
    train_features = _feature_matrix(train_features, "train_features")
    features = _feature_matrix(features, "features")
    (train_labels,) = _class_vectors(train_labels=train_labels)
    if train_features.shape[0] != train_labels.size:
        raise ValueError("train_features must have one row per train label.")
    if train_features.shape[1] != features.shape[1]:
        raise ValueError("train_features and features must have the same number of columns.")
    penalty = float(penalty)
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("penalty must be finite and positive.")
    return _predict_probe(train_features, train_labels, features, penalty)


def grouped_probe(features, labels, groups, *, folds=5, seed=42):
    """Predict each row using an L2 logistic probe fitted on other groups.

    Supply a feature matrix and one sortable group ID per row. Groups are
    shuffled with the given seed and assigned to folds round-robin. Each fold
    fits its own centering and sample standard deviation (floored at 1e-5).
    The L2 penalty multiplies half the squared weight norm by 20 in the
    summed loss. A one-class training fold predicts its sole observed class.
    Predictions are returned as integer class codes in the original row order.
    """
    (labels,) = _class_vectors(labels=labels)
    features = _feature_matrix(features, "features")
    if features.shape[0] != labels.size:
        raise ValueError("features must have one row per label.")
    groups = np.asarray(groups, dtype=object)
    if groups.shape != labels.shape or np.any(groups != groups) or any(g is None for g in groups):
        raise ValueError("groups must have one nonmissing ID per label.")
    unique_groups, group_indices = np.unique(groups, return_inverse=True)
    if not isinstance(folds, (int, np.integer)) or not 2 <= folds <= unique_groups.size:
        raise ValueError("folds must be an integer between 2 and the number of groups.")

    permutation = np.random.default_rng(seed).permutation(unique_groups.size)
    group_folds = np.empty(unique_groups.size, dtype=np.intp)
    group_folds[permutation] = np.arange(unique_groups.size) % folds
    row_folds = group_folds[group_indices]
    predictions = np.empty(labels.size, dtype=np.intp)
    for fold in range(folds):
        test = row_folds == fold
        predictions[test] = _predict_probe(features[~test], labels[~test], features[test], 20.0)
    return predictions


def readout_gap(labels, probe, native):
    """Return probe recall minus native recall in class order, with NaN for absent gold classes."""
    labels, probe, native = _class_vectors(labels=labels, probe=probe, native=native)
    support = np.bincount(labels, minlength=3)
    probe_correct = np.bincount(labels[probe == labels], minlength=3)
    native_correct = np.bincount(labels[native == labels], minlength=3)
    return np.divide(probe_correct - native_correct, support, out=np.full(3, np.nan), where=support > 0)


def probe_rescue(labels, probe, native):
    """Return probe accuracy on gold Uncertain rows called False by native, or NaN if none."""
    labels, probe, native = _class_vectors(labels=labels, probe=probe, native=native)
    native_errors = (labels == 2) & (native == 1)
    if not native_errors.any():
        return float("nan")
    return float((probe[native_errors] == 2).mean())
