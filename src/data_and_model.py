"""
Person 1: Dataset Preparation, Core Model, and Gradient Implementations
Covers: Section 6, Tasks 1-6
"""

import numpy as np


def generate_dataset(n_per_class=200, seed=42):
    """Generate and shuffle the synthetic 2-class Gaussian dataset (Section 6).

    Returns
    -------
    X : np.ndarray, shape (2 * n_per_class, 2)
    y : np.ndarray, shape (2 * n_per_class,)
    """
    raise NotImplementedError("Person 1: implement Section 6 dataset generation")


def split_and_normalize(X, y, train_ratio=0.8):
    """Split into 80/20 train/test and standardize using training stats only (Sections 6.1-6.2).

    Returns
    -------
    X_train, X_test, y_train, y_test : np.ndarray
    """
    raise NotImplementedError("Person 1: implement Sections 6.1-6.2 split & normalization")


def sigmoid(z):
    """Task 1: Compute the sigmoid activation stably using np.clip."""
    raise NotImplementedError("Person 1: implement Task 1 sigmoid")


def predict_proba(X, w, b):
    """Task 2: Compute predicted probabilities y_hat = sigmoid(X @ w + b)."""
    raise NotImplementedError("Person 1: implement Task 2 predict_proba")


def compute_loss(y_true, y_pred):
    """Task 3: Compute average Binary Cross-Entropy loss stably using np.clip."""
    raise NotImplementedError("Person 1: implement Task 3 compute_loss")


def compute_gradient(X, y, w, b):
    """Task 4: Compute analytical gradients (dw, db) of BCE loss."""
    raise NotImplementedError("Person 1: implement Task 4 compute_gradient")


def numerical_gradient(X, y, w, b, h=1e-5):
    """Task 5: Compute central-difference numerical gradients (dw, db) without mutating w or b."""
    raise NotImplementedError("Person 1: implement Task 5 numerical_gradient")
