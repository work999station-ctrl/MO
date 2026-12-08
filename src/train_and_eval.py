"""
Person 2: Gradient Descent Optimization, Experiments, and Evaluation
Covers: Tasks 7-8
"""

import numpy as np

from src.data_and_model import (
    compute_gradient,
    compute_loss,
    numerical_gradient,
    predict_proba,
)


def train(X, y, learning_rate, epochs, use_numerical=False):
    """Task 7: Train logistic regression with gradient descent.

    Returns
    -------
    w : np.ndarray, shape (n_features,)
    b : float
    history : list[float]
    """
    raise NotImplementedError("Person 2: implement Task 7 train")


def predict(X, w, b, threshold=0.5):
    """Task 8: Convert predicted probabilities to binary 0/1 class predictions."""
    raise NotImplementedError("Person 2: implement Task 8 predict")


def accuracy(y_true, y_pred):
    """Task 8: Compute classification accuracy (fraction of correct predictions)."""
    raise NotImplementedError("Person 2: implement Task 8 accuracy")
