import matplotlib.pyplot as plt
import numpy as np


def _flat(a):
    """Convert lists / pandas objects / (m, 1) arrays to a flat 1-D NumPy array."""
    return np.asarray(a).ravel()


def plot_dataset(X, y):
    """
    Visualize the dataset.

    Parameters
    ----------
    X : numpy.ndarray, shape (m, 2)
        Input features. Each row represents one example.

    y : numpy.ndarray, shape (m,)
        Binary labels (0 or 1).

    Returns
    -------
    None
        Displays a scatter plot.
    """
    X = np.asarray(X)
    y = _flat(y)

    plt.figure(figsize=(7, 5))

    plt.scatter(X[y == 0, 0], X[y == 0, 1], label="Class 0", alpha=0.7)
    plt.scatter(X[y == 1, 0], X[y == 1, 1], label="Class 1", alpha=0.7)

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("Dataset Visualization")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


def plot_loss(history, title="Training Loss"):
    """
    Visualize the loss during training.

    Parameters
    ----------
    history : list or numpy.ndarray, shape (epochs,)
        Loss value recorded at each training epoch.

    title : str
        Title of the plot.

    Returns
    -------
    None
        Displays a line plot.
    """
    plt.figure(figsize=(7, 5))

    plt.plot(_flat(history), label="Training loss")

    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.title(title)

    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


def plot_decision_boundary(X, y, w, b):
    """
    Visualize the classification decision boundary.

    The boundary is the set of points where w^T x + b = 0, i.e. where the
    predicted probability equals 0.5.

    Parameters
    ----------
    X : numpy.ndarray, shape (m, 2)
        Input features.

    y : numpy.ndarray, shape (m,)
        Actual binary labels.

    w : numpy.ndarray, shape (2,)
        Trained model weights.

    b : float
        Trained model bias.

    Returns
    -------
    None
        Displays a scatter plot and decision boundary.
    """
    X = np.asarray(X)
    y = _flat(y)
    w = _flat(w)
    b = float(np.asarray(b).ravel()[0])

    plt.figure(figsize=(7, 5))

    # Display the two classes
    plt.scatter(X[y == 0, 0], X[y == 0, 1], label="Class 0", alpha=0.7)
    plt.scatter(X[y == 1, 0], X[y == 1, 1], label="Class 1", alpha=0.7)

    # Axis limits taken from the data, so a steep boundary cannot
    # stretch the plot and squash the points.
    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    # Generate points along the horizontal axis
    x1 = np.linspace(x1_min, x1_max, 200)

    if abs(w[1]) > 1e-10:
        # Solve w0*x1 + w1*x2 + b = 0 for x2
        x2 = -(w[0] * x1 + b) / w[1]
        plt.plot(x1, x2, color="black", label="Decision Boundary")

    elif abs(w[0]) > 1e-10:
        # Special case: vertical boundary x1 = -b / w0
        plt.axvline(x=-b / w[0], color="black", label="Decision Boundary")

    else:
        # Both weights are ~0: no line exists (e.g. zero-initialized weights)
        print("Warning: both weights are approximately 0, "
              "so there is no decision boundary to draw.")

    plt.xlim(x1_min, x1_max)
    plt.ylim(x2_min, x2_max)

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("Logistic Regression Decision Boundary")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


def plot_gradient_descent_comparison(history_analytical, history_numerical):
    """
    Compare analytical and numerical gradient descent.

    Parameters
    ----------
    history_analytical : list or numpy.ndarray, shape (epochs,)
        Loss history obtained using analytical gradients.

    history_numerical : list or numpy.ndarray, shape (epochs,)
        Loss history obtained using numerical gradients.

    Returns
    -------
    None
        Displays both training curves.
    """
    plt.figure(figsize=(8, 5))

    plt.plot(_flat(history_analytical), label="Analytical Gradient")
    plt.plot(_flat(history_numerical), label="Numerical Gradient",
             linestyle="--")

    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.title("Analytical vs Numerical Gradient Descent")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


def plot_predictions(X, y_true, y_pred):
    """
    Compare actual and predicted classifications.

    Misclassified points are circled in the right-hand plot.

    Parameters
    ----------
    X : numpy.ndarray, shape (m, 2)
        Input features.

    y_true : numpy.ndarray, shape (m,)
        Actual binary labels.

    y_pred : numpy.ndarray, shape (m,)
        Predicted binary labels.

    Returns
    -------
    None
        Displays two scatter plots.
    """
    X = np.asarray(X)
    y_true = _flat(y_true)
    y_pred = _flat(y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Actual classifications
    axes[0].scatter(X[y_true == 0, 0], X[y_true == 0, 1],
                    label="Class 0", alpha=0.7)
    axes[0].scatter(X[y_true == 1, 0], X[y_true == 1, 1],
                    label="Class 1", alpha=0.7)
    axes[0].set_title("Actual Classes")

    # Predicted classifications
    axes[1].scatter(X[y_pred == 0, 0], X[y_pred == 0, 1],
                    label="Predicted Class 0", alpha=0.7)
    axes[1].scatter(X[y_pred == 1, 0], X[y_pred == 1, 1],
                    label="Predicted Class 1", alpha=0.7)

    # Circle the misclassified examples
    wrong = y_true != y_pred
    if wrong.any():
        axes[1].scatter(X[wrong, 0], X[wrong, 1],
                        s=150, facecolors="none", edgecolors="red",
                        linewidths=1.5,
                        label=f"Misclassified ({wrong.sum()})")
    axes[1].set_title("Predicted Classes")

    for ax in axes:
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
