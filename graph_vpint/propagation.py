import numpy as np
import scipy.sparse as sp
from dataclasses import dataclass, field
from scipy.sparse.csgraph import connected_components

from .graphs import anchored_graph


@dataclass
class PropagationResult:
    """Output of a propagation run."""
    estimates: np.ndarray
    deltas: np.ndarray
    n_iterations: int
    converged: bool
    stop_reason: str
    isolated_missing: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    unreachable_missing: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))


def _check_inputs(adj, y, known):
    """Validate inputs and return them in a consistent form."""
    if not sp.issparse(adj):
        adj = sp.csr_matrix(adj)
    adj = adj.tocsr().astype(float)

    n_rows, n_cols = adj.shape
    if n_rows != n_cols:
        raise ValueError(f"adj must be square, got shape {adj.shape}")
    if adj.nnz and adj.data.min() < 0:
        raise ValueError("adj must not contain negative weights")

    y = np.asarray(y, dtype=float).ravel()
    known = np.asarray(known, dtype=bool).ravel()
    if y.shape[0] != n_rows or known.shape[0] != n_rows:
        raise ValueError(f"y and known must have one entry per node ({n_rows}), got {y.shape[0]} and {known.shape[0]}")
    if not known.any():
        raise ValueError("at least one node must be known")
    if not np.all(np.isfinite(y[known])):
        raise ValueError("known values must be finite")

    return adj, y, known


def _edge_operator(adj, gamma):
    """Combine edge weights and multipliers into one sparse matrix (W_ij * gamma_ij)."""
    # SD-MRP (one number, the same multiplier on every edge)
    if np.isscalar(gamma):
        if gamma <= 0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        return adj * float(gamma)

    # WP-MRP (one multiplier per edge, gamma[i,j] = multiplier on the value node j passes to node i)
    gamma = sp.csr_matrix(gamma, dtype=float)
    if gamma.shape != adj.shape:
        raise ValueError(f"gamma matrix must have shape {adj.shape}, got {gamma.shape}")
    if gamma.nnz and not np.all(np.isfinite(gamma.data)):
        raise ValueError("gamma matrix contains non-finite multipliers")
    return adj.multiply(gamma).tocsr()


def propagate(adj, y, known, gamma=0.9, tol=1e-4, max_iterations=10000, init=None):
    """Run VPint value propagation on a graph."""
    adj, y, known = _check_inputs(adj, y, known)
    operator = _edge_operator(adj, gamma)

    missing = ~known
    degree = np.asarray(adj.sum(axis=1)).ravel()
    _, labels = connected_components(adj != 0, directed=False)
    reachable = np.isin(labels, labels[known])
    update = missing & reachable
    isolated_missing = np.flatnonzero(missing & (degree == 0))
    unreachable_missing = np.flatnonzero(missing & ~reachable)

    # start (observed values where known, init or the mean of the known values elsewhere)
    if init is None:
        estimates = np.where(known, y, y[known].mean())
    else:
        init = np.asarray(init, dtype=float).ravel()
        if init.shape[0] != y.shape[0] or not np.all(np.isfinite(init[~known])):
            raise ValueError(f"init must be a finite array with one value per node ({y.shape[0]})")
        estimates = np.where(known, y, init)

    deltas = []
    stop_reason = "max_iterations"
    for _ in range(max_iterations):
        new = estimates.copy()
        new[update] = (operator @ estimates)[update] / degree[update]

        with np.errstate(over="ignore", invalid="ignore"):
            change = np.mean(np.abs(new - estimates))
            scale = np.mean(estimates)
        if not (np.all(np.isfinite(new)) and np.isfinite(change) and np.isfinite(scale)):
            deltas.append(np.inf)
            estimates = new
            stop_reason = "non_finite"
            break

        delta = change / scale
        deltas.append(delta)
        estimates = new
        if delta <= tol:
            stop_reason = "tolerance"
            break

    return PropagationResult(estimates=estimates, deltas=np.array(deltas), n_iterations=len(deltas), converged=stop_reason == "tolerance", stop_reason=stop_reason, isolated_missing=isolated_missing, unreachable_missing=unreachable_missing)


def propagate_with_prior(adj, y, known, prior, shrink=1.0, tol=1e-4, max_iterations=10000):
    """WP-MRP for values on a log scale: propagate what is left after subtracting a prior (shrink: one number, or one per node)."""
    adj, y, known = _check_inputs(adj, y, known)
    prior = np.asarray(prior, dtype=float).ravel()
    if prior.shape[0] != y.shape[0] or not np.all(np.isfinite(prior)):
        raise ValueError(f"prior must be a finite array with one value per node ({y.shape[0]})")

    n = y.shape[0]
    centre = y[known].mean()
    values = np.append(np.where(known, y - prior, np.nan) + centre, centre)
    result = propagate(anchored_graph(adj, shrink), values, np.append(known, True), gamma=1.0, tol=tol, max_iterations=max_iterations)

    degree = np.asarray(adj.sum(axis=1)).ravel()
    _, labels = connected_components(adj != 0, directed=False)
    result.isolated_missing = np.flatnonzero(~known & (degree == 0))
    result.unreachable_missing = np.flatnonzero(~known & ~np.isin(labels, labels[known]))
    result.estimates = np.where(known, y, result.estimates[:n] - centre + prior)
    return result


def propagate_anchored(adj, y, known, prior, shrink, tol=1e-4, max_iterations=10000):
    """Road-aware rule: x_i = (sum_j W_ij x_j + shrink_i p_i) / (sum_j W_ij + shrink_i) for every hidden point i."""
    adj, y, known = _check_inputs(adj, y, known)
    n = y.shape[0]
    prior = np.asarray(prior, dtype=float).ravel()
    shrink = np.broadcast_to(np.asarray(shrink, dtype=float), (n,))
    if prior.shape[0] != n or not np.all(np.isfinite(prior)):
        raise ValueError(f"prior must be a finite array with one value per node ({n})")
    if not np.all(np.isfinite(shrink)) or np.any(shrink < 0):
        raise ValueError("shrink must be finite and not negative")

    links = sp.diags(shrink)
    bigger = sp.bmat([[adj, links], [links, None]], format="csr")
    start = np.append(np.where(known, y, prior), prior)
    result = propagate(bigger, np.append(np.where(known, y, np.nan), prior), np.append(known, np.ones(n, dtype=bool)), gamma=1.0, tol=tol, max_iterations=max_iterations, init=start)
    result.estimates = result.estimates[:n]
    result.isolated_missing = result.isolated_missing[result.isolated_missing < n]
    result.unreachable_missing = result.unreachable_missing[result.unreachable_missing < n]
    return result
