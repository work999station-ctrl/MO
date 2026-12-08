"""
Person 2: Gradient Descent Optimization, Experiments, and Evaluation
Covers: Tasks 7-8

Strict library constraint: NumPy only (using functions from Section 8 reference).
"""

import numpy as np

from src.data_and_model import (
    compute_gradient,
    compute_loss,
    numerical_gradient,
    predict_proba,
)


def train(X, y, learning_rate, epochs, use_numerical=False, verbose=True):
    """Task 7: Train logistic regression with gradient descent.

    Parameters
    ----------
    X : np.ndarray, shape (m, n_features)
        Training feature matrix.
    y : np.ndarray, shape (m,)
        Binary training labels (0 or 1).
    learning_rate : float
        Step size alpha for parameter updates.
    epochs : int
        Number of gradient descent iterations.
    use_numerical : bool, optional
        If True, use central-difference numerical_gradient instead of
        analytical compute_gradient (default: False).
    verbose : bool, optional
        If True, print training loss periodically (default: True).

    Returns
    -------
    w : np.ndarray, shape (n_features,)
        Learned weight vector.
    b : float
        Learned bias scalar.
    history : list[float]
        Binary cross-entropy loss recorded at each epoch.
    """
    w = np.zeros(X.shape[1])
    b = 0.0
    history = []

    grad_fn = numerical_gradient if use_numerical else compute_gradient
    log_interval = max(1, epochs // 10)

    for epoch in range(epochs):
        # 1. Calculate predictions
        y_pred = predict_proba(X, w, b)

        # 2. Calculate loss and append it to history
        loss = compute_loss(y, y_pred)
        history.append(loss)

        # 3. Calculate gradients (analytical, or numerical if use_numerical=True)
        dw, db = grad_fn(X, y, w, b)

        # 4. Update weights and bias
        w = w - learning_rate * dw
        b = b - learning_rate * db

        # 5. Print loss periodically
        if verbose and (epoch % log_interval == 0 or epoch == epochs - 1):
            print(f"Epoch {epoch:4d}/{epochs} - Loss: {loss:.6f}")

    return w, float(b), history


def predict(X, w, b, threshold=0.5):
    """Task 8: Convert predicted probabilities to binary 0/1 class predictions.

    Parameters
    ----------
    X : np.ndarray, shape (m, n_features)
        Feature matrix.
    w : np.ndarray, shape (n_features,)
        Model weights.
    b : float
        Model bias.
    threshold : float, optional
        Classification probability threshold (default: 0.5).

    Returns
    -------
    preds : np.ndarray, shape (m,)
        Binary predictions (0 or 1).
    """
    probs = predict_proba(X, w, b)
    preds = np.zeros(len(probs), dtype=int)
    preds[probs >= threshold] = 1
    return preds


def accuracy(y_true, y_pred):
    """Task 8: Compute classification accuracy (fraction of correct predictions).

    Parameters
    ----------
    y_true : np.ndarray, shape (m,)
        Ground-truth binary labels.
    y_pred : np.ndarray, shape (m,)
        Predicted binary labels.

    Returns
    -------
    float
        Fraction of correctly classified examples in [0.0, 1.0].
    """
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    return float(np.mean(y_true_arr == y_pred_arr))
