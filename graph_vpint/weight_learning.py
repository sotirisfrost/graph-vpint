# shared regression functions
import numpy as np
import scipy.sparse as sp


def get_edges(adj):
    return np.column_stack(adj.nonzero())


def build_edge_features(X, edges):
    X = np.asarray(X)
    i, j = edges.T

    return np.concatenate([X[i], X[j]], axis=1)


def build_regression_data(X, y, edges, known, target="log"):
    i, j = edges.T

    eligible = known[i] & known[j]
    training_edges = edges[eligible]

    i, j = training_edges.T

    X_train = build_edge_features(X, training_edges)

    ratios = y[i] / y[j]

    if target == "log":
        y_train = np.log(ratios)
    elif target == "raw":
        y_train = ratios
    else:
        raise ValueError("Unknown target transformation")

    return X_train, y_train


def build_gamma_matrix(adj, edges, predictions, target="log"):
    predictions = np.asarray(predictions)

    if target == "log":
        weights = np.exp(predictions)
    elif target == "raw":
        weights = np.maximum(predictions, 1e-6)
    else:
        raise ValueError("Unknown target transformation")

    if not np.isfinite(weights).all():
        raise ValueError("Non-finite propagation weights")

    i, j = edges.T

    return sp.csr_matrix(
        (weights, (i, j)),
        shape=adj.shape
    )