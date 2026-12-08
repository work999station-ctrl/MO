"""Sanity checks matching the assignment specification."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_and_model import (
    compute_gradient,
    compute_loss,
    generate_dataset,
    numerical_gradient,
    predict_proba,
    sigmoid,
    split_and_normalize,
)
from src.train_and_eval import accuracy, predict, train


def test_person_1():
    X, y = generate_dataset()
    assert X.shape == (400, 2) and y.shape == (400,)

    X_train, X_test, y_train, y_test = split_and_normalize(X, y)
    assert X_train.shape == (320, 2) and X_test.shape == (80, 2)
    assert np.allclose(X_train.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(X_train.std(axis=0), 1.0, atol=1e-12)

    assert np.isclose(sigmoid(0), 0.5)
    assert 0.0 < sigmoid(-2) < 0.5 < sigmoid(2) < 1.0
    assert np.isfinite(sigmoid(-1000.0)) and np.isfinite(sigmoid(1000.0))

    w = np.zeros(2)
    b = 0.0
    y_pred = predict_proba(X_train, w, b)
    assert y_pred.shape == (320,) and np.allclose(y_pred, 0.5)

    loss = compute_loss(y_train, y_pred)
    assert np.isclose(loss, np.log(2), atol=1e-6)

    dw_exact, db_exact = compute_gradient(X_train, y_train, w, b)
    w_before = np.copy(w)
    dw_approx, db_approx = numerical_gradient(X_train, y_train, w, b, h=1e-5)
    assert np.array_equal(w, w_before), "numerical_gradient must not mutate w"
    max_diff = max(np.max(np.abs(dw_exact - dw_approx)), abs(db_exact - db_approx))
    assert max_diff < 1e-8, f"Gradient mismatch too large: {max_diff}"
    print(f"[PASS] Person 1 checks (max grad diff = {max_diff:.2e})")


def test_person_2():
    X, y = generate_dataset()
    X_train, X_test, y_train, y_test = split_and_normalize(X, y)

    w_a, b_a, hist_a = train(
        X_train, y_train, learning_rate=0.1, epochs=1000, use_numerical=False, verbose=False
    )
    w_n, b_n, hist_n = train(
        X_train, y_train, learning_rate=0.1, epochs=1000, use_numerical=True, verbose=False
    )

    # Analytical and numerical training should converge to essentially identical parameters & losses
    assert len(hist_a) == 1000 and len(hist_n) == 1000
    assert hist_a[-1] < hist_a[0], "Training loss did not decrease"
    assert all(hist_a[i] >= hist_a[i + 1] - 1e-12 for i in range(len(hist_a) - 1)), (
        "Loss should decrease monotonically at lr=0.1"
    )
    assert np.allclose(w_a, w_n, atol=1e-6)
    assert np.isclose(b_a, b_n, atol=1e-6)
    assert np.allclose(hist_a, hist_n, atol=1e-7)

    # Prediction & accuracy checks (threshold=0.5 inclusive -> 1, below -> 0)
    y_pred_train = predict(X_train, w_a, b_a)
    y_pred_test = predict(X_test, w_a, b_a)
    assert set(np.unique(y_pred_test)).issubset({0, 1})
    assert np.array_equal(predict(np.zeros((1, 2)), np.zeros(2), 0.0, threshold=0.5), np.array([1]))

    assert accuracy(np.array([0, 1, 1, 0]), np.array([0, 1, 1, 0])) == 1.0
    assert accuracy(np.array([0, 1, 1, 0]), np.array([1, 0, 0, 1])) == 0.0
    assert np.isclose(accuracy(np.array([0, 1, 1, 0]), np.array([0, 1, 0, 0])), 0.75)

    train_acc = accuracy(y_train, y_pred_train)
    test_acc = accuracy(y_test, y_pred_test)
    assert hist_a[-1] < 0.1, f"Unexpected final training loss: {hist_a[-1]}"
    assert test_acc >= 0.95, f"Unexpected test accuracy: {test_acc}"
    print(
        f"[PASS] Person 2 checks (train loss = {hist_a[-1]:.4f}, "
        f"train acc = {train_acc:.2%}, test acc = {test_acc:.2%})"
    )


if __name__ == "__main__":
    args = set(sys.argv[1:])
    if "--person1" in args:
        test_person_1()
    elif "--person2" in args:
        test_person_2()
    else:
        test_person_1()
        test_person_2()
