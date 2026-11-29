import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import ArpackNoConvergence, eigs

from .graphs import anchored_graph, prior_nodes_graph
from .propagation import _check_inputs, _edge_operator

DENSE_LIMIT = 3000


def iteration_matrix(adj, known, gamma=0.9):
    """The matrix P_UU that every iteration applies to the hidden points a known point can reach."""
    n = sp.csr_matrix(adj).shape[0]
    adj, _, known = _check_inputs(adj, np.zeros(n), known)
    operator = _edge_operator(adj, gamma)
    _, labels = connected_components(adj != 0, directed=False)
    update = np.flatnonzero(~known & np.isin(labels, labels[known]))
    degree = np.asarray(adj.sum(axis=1)).ravel()
    return sp.csr_matrix(sp.diags(1.0 / degree[update]) @ operator[update][:, update]), update


def spectral_radius(matrix):
    """Largest absolute eigenvalue of a square matrix."""
    matrix = sp.csr_matrix(matrix)
    if matrix.shape[0] == 0:
        return 0.0
    if matrix.shape[0] <= DENSE_LIMIT:
        return float(np.max(np.abs(np.linalg.eigvals(matrix.toarray()))))
    try:
        return float(np.abs(eigs(matrix, k=1, which="LM", return_eigenvectors=False, maxiter=5000)[0]))
    except ArpackNoConvergence:
        return float(np.max(np.abs(np.linalg.eigvals(matrix.toarray()))))


def predict_convergence(adj, known, gamma=0.9):
    """SD-MRP (gamma one number) or WP-MRP (gamma one multiplier per edge): spectral radius of the update, and whether the run should settle (radius<1)."""
    radius = spectral_radius(iteration_matrix(adj, known, gamma)[0])
    return radius, radius < 1.0


def predict_convergence_with_prior(adj, known, shrink):
    """WP-additive: SD with gamma = 1 on the graph plus one known prior node."""
    return predict_convergence(anchored_graph(adj, shrink), np.append(np.asarray(known, dtype=bool), True), 1.0)


def predict_convergence_anchored(adj, known, shrink):
    """Road-aware rule: SD with gamma = 1 on the graph plus one known prior node per point."""
    known = np.asarray(known, dtype=bool)
    return predict_convergence(prior_nodes_graph(adj, shrink), np.append(known, np.ones(known.size, dtype=bool)), 1.0)
