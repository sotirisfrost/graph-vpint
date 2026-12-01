"""Reusable VPint weight correction and static-weight fixed-point solver."""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve


def enforce_reciprocity(adj, edges, gamma):

    i, j = edges.T

    forward = np.asarray(gamma[i, j]).ravel()
    backward = np.asarray(gamma[j, i]).ravel()

    corrected = np.exp(
        (np.log(forward) - np.log(backward)) / 2
    )

    return sp.csr_matrix(
        (corrected, (i, j)),
        shape=adj.shape
    )


def solve_sd_mrp(adj, values, known, gamma):
    """Solve the SD-MRP fixed point for an undirected adjacency.

    Every connected component must contain an observed value.
    The iterative propagate() function has different fallback behavior
    for components with no observed values.
    """
    adj = sp.csr_matrix(adj, dtype=float)
    values = np.asarray(values, dtype=float).ravel()
    known = np.asarray(known, dtype=bool).ravel()

    if adj.shape != (len(values), len(values)) or len(known) != len(values):
        raise ValueError("Incompatible adjacency, values or mask dimensions")
    if not 0 < gamma <= 1:
        raise ValueError("gamma must be in (0, 1]")
    if not known.any() or not np.isfinite(values[known]).all():
        raise ValueError("At least one finite observed value is required")
    if (adj != adj.T).nnz or np.any(adj.data < 0):
        raise ValueError("Expected symmetric nonnegative adjacency")
    _, labels = connected_components(adj, directed=False)
    if not np.isin(labels, labels[known]).all():
        raise ValueError("Every component must contain an observed value")

    missing = ~known
    estimates = values.copy()
    if not missing.any():
        return estimates

    degree = np.asarray(adj.sum(axis=1)).ravel()
    A_mm = adj[missing][:, missing]
    A_mk = adj[missing][:, known]
    system = (sp.diags(degree[missing]) - gamma * A_mm).tocsc()
    rhs = gamma * (A_mk @ values[known])
    estimates[missing] = spsolve(system, rhs)

    if not np.isfinite(estimates).all():
        raise ValueError("Non-finite fixed-point estimates")
    return estimates
