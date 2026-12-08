"""
Person 1: Dataset Preparation, Core Model, and Gradient Implementations
Covers: Section 6, Tasks 1-6

Strict library constraint: NumPy only (using functions from Section 8 reference).
"""

import numpy as np


def generate_dataset(n_per_class=200, seed=42):
    """Generate and shuffle the synthetic 2-class Gaussian dataset (Section 6).

    Parameters
    ----------
    n_per_class : int, optional
        Number of examples per class (default: 200).
    seed : int, optional
        Random seed for reproducibility (default: 42).

    Returns
    -------
    X : np.ndarray, shape (2 * n_per_class, 2)
        Feature matrix.
    y : np.ndarray, shape (2 * n_per_class,)
        Binary labels (0 or 1).
    """
    rng = np.random.default_rng(seed)

    # Generate class 0 centered at [-2, -2]
    class_0 = rng.normal(
        loc=[-2, -2],
        scale=1.2,
        size=(n_per_class, 2),
    )

    # Generate class 1 centered at [2, 2]
    class_1 = rng.normal(
        loc=[2, 2],
        scale=1.2,
        size=(n_per_class, 2),
    )

    # Combine features and labels
    X = np.vstack((class_0, class_1))
    y = np.concatenate((np.zeros(n_per_class), np.ones(n_per_class)))

    # Shuffle dataset
    indices = rng.permutation(len(y))
    X = X[indices]
    y = y[indices]

    return X, y


def split_and_normalize(X, y, train_ratio=0.8):
    """Split into train/test and standardize using training statistics only (Sections 6.1-6.2).

    Parameters
    ----------
    X : np.ndarray, shape (m, n)
        Feature matrix.
    y : np.ndarray, shape (m,)
        Binary labels.
    train_ratio : float, optional
        Fraction of examples allocated to training (default: 0.8).

    Returns
    -------
    X_train, X_test, y_train, y_test : np.ndarray
        Split and standardized datasets.
    """
    # Section 6.1: 80% training, 20% testing using NumPy slicing
    split_idx = int(train_ratio * len(y))
    X_train = X[:split_idx]
    X_test = X[split_idx:]
    y_train = y[:split_idx]
    y_test = y[split_idx:]

    # Section 6.2: Compute mean and standard deviation on the training set ONLY
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)

    # Apply the same training statistics to both training and testing features
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    return X_train, X_test, y_train, y_test


def sigmoid(z):
    """Task 1: Compute the sigmoid activation stably.

    Restricts z to [-500, 500] with np.clip to prevent overflow in np.exp(-z)
    when learning rates are very large.
    """
    z_clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def predict_proba(X, w, b):
    """Task 2: Compute predicted probabilities y_hat = sigmoid(X @ w + b)."""
    z = X @ w + b
    return sigmoid(z)


def compute_loss(y_true, y_pred):
    """Task 3: Compute average Binary Cross-Entropy (BCE) loss.

    Clips predicted probabilities away from exact 0 and 1 to prevent log(0).
    """
    eps = 1e-15
    y_pred_clipped = np.clip(y_pred, eps, 1.0 - eps)
    loss = -np.mean(
        y_true * np.log(y_pred_clipped)
        + (1.0 - y_true) * np.log(1.0 - y_pred_clipped)
    )
    return float(loss)


def compute_gradient(X, y, w, b):
    """Task 4: Compute analytical gradients of BCE loss with respect to w and b.

    Returns
    -------
    dw : np.ndarray, shape (n_features,)
        Gradient with respect to weights.
    db : float
        Gradient with respect to bias.
    """
    m = len(y)
    y_pred = predict_proba(X, w, b)
    error = y_pred - y

    dw = (X.T @ error) / m
    db = float(np.mean(error))

    return dw, db


def numerical_gradient(X, y, w, b, h=1e-5):
    """Task 5: Approximate gradients using the central difference formula.

    Perturbs each parameter by +h and -h on independent copies without
    modifying the original w or b.

    Returns
    -------
    dw : np.ndarray, shape (n_features,)
        Numerically approximated gradient with respect to weights.
    db : float
        Numerically approximated gradient with respect to bias.
    """
    dw = np.zeros(len(w))

    for j in range(len(w)):
        # Positive perturbation on an independent copy
        w_plus = np.copy(w)
        w_plus[j] = w[j] + h
        loss_plus = compute_loss(y, predict_proba(X, w_plus, b))

        # Negative perturbation on an independent copy
        w_minus = np.copy(w)
        w_minus[j] = w[j] - h
        loss_minus = compute_loss(y, predict_proba(X, w_minus, b))

        dw[j] = (loss_plus - loss_minus) / (2.0 * h)

    # Bias perturbation
    loss_b_plus = compute_loss(y, predict_proba(X, w, b + h))
    loss_b_minus = compute_loss(y, predict_proba(X, w, b - h))
    db = float((loss_b_plus - loss_b_minus) / (2.0 * h))

    return dw, db


def compare_gradients(X, y, w, b, h_values=(1e-1, 1e-3, 1e-5, 1e-8, 1e-11, 1e-14)):
    """Task 6: Compare analytical and numerical gradients across several values of h.

    Returns
    -------
    results : list[dict]
        For each h: exact/approx gradients, max absolute difference, and L2 norm difference.
    """
    dw_exact, db_exact = compute_gradient(X, y, w, b)
    results = []

    for h in h_values:
        dw_approx, db_approx = numerical_gradient(X, y, w, b, h=h)
        diff_w = np.abs(dw_exact - dw_approx)
        diff_b = abs(db_exact - db_approx)
        max_abs_diff = float(max(np.max(diff_w), diff_b))
        l2_diff = float(
            np.linalg.norm(
                np.concatenate((dw_exact - dw_approx, np.array([db_exact - db_approx])))
            )
        )
        results.append(
            {
                "h": h,
                "dw_exact": dw_exact,
                "db_exact": db_exact,
                "dw_approx": dw_approx,
                "db_approx": db_approx,
                "max_abs_diff": max_abs_diff,
                "l2_diff": l2_diff,
            }
        )

    return results
