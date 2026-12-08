# Logistic Regression & Gradient Descent from Scratch (NumPy)

Course: **Advanced Optimization Methods in AI**

## Restrictions
- **Allowed:** `NumPy` for all computations; `Matplotlib` only via the provided `visualization_utils.py`.
- **Forbidden:** `scikit-learn`, `PyTorch`, `TensorFlow`, `JAX`, or any automatic differentiation library.

## Team Work Split

### Person 1 — Data Pipeline, Core Model & Gradients (`src/data_and_model.py`)
- **Section 6:** Synthetic dataset (`default_rng(42)`, `n=200`/class), 80/20 split, train-only normalization.
- **Task 1:** `sigmoid(z)` (with `np.clip` overflow protection) + tests (`0, 2, -2`).
- **Task 2:** `predict_proba(X, w, b)`
- **Task 3:** `compute_loss(y_true, y_pred)` (Binary Cross-Entropy with `np.clip`).
- **Task 4:** `compute_gradient(X, y, w, b)` (analytical gradient).
- **Task 5:** `numerical_gradient(X, y, w, b, h=1e-5)` (central difference, no in-place mutation).
- **Task 6:** Gradient comparison & `h`-sweep (`1e-1` to `1e-14`) + 4 Task 6 questions.
- **Plots:** `plot_dataset(X, y)` and `plot_dataset(X_train, y_train)` (+ 1–2 sentence captions).
- **Final Discussion:** **Q1, Q4, Q5, Q6**.

### Person 2 — Optimization, Experiments & Evaluation (`src/train_and_eval.py`)
- **Task 7:** `train(X, y, learning_rate, epochs, use_numerical=False)`.
- **Task 7 Experiments:** Analytical vs. numerical training (`lr=0.1, epochs=1000`) + learning rate sweep (`0.001, 0.1, 1, 10, 100, 1000`).
- **Task 8:** `predict(X, w, b, threshold=0.5)` and `accuracy(y_true, y_pred)`.
- **Metrics:** Final train/test loss and train/test accuracy (~0.06 train loss, ~98% test accuracy).
- **Plots:** `plot_loss`, `plot_gradient_descent_comparison`, `plot_decision_boundary`, `plot_predictions` (+ 1–2 sentence captions).
- **Final Discussion:** **Q2, Q3, Q7, Q8**.

## GitHub Workflow
1. Create your feature branch from `main`:
   - Person 1: `git checkout -b feat/core-and-gradients`
   - Person 2: `git checkout -b feat/training-and-eval`
2. Implement your module and run `python tests/test_pipeline.py` to verify.
3. Push your branch and open a Pull Request into `main`.
4. After both PRs are merged, assemble the final `logistic_regression.ipynb` submission notebook on `feat/final-notebook` and run **Restart & Run All** to verify all outputs and figures.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
