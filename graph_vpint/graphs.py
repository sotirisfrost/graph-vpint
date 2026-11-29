import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree


def grid_graph(height, width):
    """Four-neighbour grid graph, the structure the original VPint works on."""
    if height < 1 or width < 1:
        raise ValueError(f"height and width must be at least 1, got {height} x {width}")

    index = np.arange(height * width).reshape(height, width)
    right = (index[:, :-1].ravel(), index[:, 1:].ravel())
    down = (index[:-1, :].ravel(), index[1:, :].ravel())

    rows = np.concatenate([right[0], down[0]])
    cols = np.concatenate([right[1], down[1]])
    n = height * width
    adj = sp.coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))
    return (adj + adj.T).tocsr()


def knn_graph(coords, k, mode="symmetric"):
    """k-nearest-neighbour graph from point coordinates (RQ3)."""
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"coords must have shape (N, 2), got {coords.shape}")
    if not np.all(np.isfinite(coords)):
        raise ValueError("coords must be finite")
    n = coords.shape[0]
    if not 1 <= k < n:
        raise ValueError(f"k must be between 1 and N - 1 = {n - 1}, got {k}")
    if mode not in ("symmetric", "mutual"):
        raise ValueError(f"mode must be 'symmetric' or 'mutual', got {mode!r}")

    # kNN graph using KD-tree
    _, idx = cKDTree(coords).query(coords, k=k + 1)
    is_self = idx == np.arange(n)[:, None]
    order = np.argsort(is_self, axis=1, kind="stable")
    idx = np.take_along_axis(idx, order, axis=1)[:, :k]

    rows = np.repeat(np.arange(n), k)
    cols = idx.ravel()
    picks = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))

    if mode == "symmetric":
        adj = picks.maximum(picks.T)
    else:
        adj = picks.minimum(picks.T)
    return adj.tocsr()


def same_road_graph(coords, road_names, k=2):
    """Connect each point to its k nearest points on the same road (by road name)."""
    coords = np.asarray(coords, dtype=float)
    road_names = np.asarray(road_names).astype(str)
    n = coords.shape[0]
    if road_names.shape[0] != n:
        raise ValueError(f"road_names must have {n} entries, got {road_names.shape[0]}")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")

    rows, cols = [], []
    for road in np.unique(road_names):
        members = np.flatnonzero(road_names == road)
        if members.size < 2:
            continue
        kk = min(k, members.size - 1)
        _, idx = cKDTree(coords[members]).query(coords[members], k=kk + 1)
        idx = np.atleast_2d(idx)
        is_self = idx == np.arange(members.size)[:, None]
        order = np.argsort(is_self, axis=1, kind="stable")
        idx = np.take_along_axis(idx, order, axis=1)[:, :kk]
        rows.append(np.repeat(members, kk))
        cols.append(members[idx.ravel()])

    if not rows:
        return sp.csr_matrix((n, n))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    picks = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))
    return picks.maximum(picks.T).tocsr()


def combine_graphs(*graphs):
    """Union of several graphs: an edge exists if it exists in any of them (weight 1)."""
    combined = graphs[0].copy()
    for graph in graphs[1:]:
        combined = combined.maximum(graph)
    combined = (combined != 0).astype(float)
    return sp.csr_matrix(combined)


def anchored_graph(adj, shrink):
    """Add one extra node (the last one) that is connected to every node with weight `shrink` (one number, or one weight per node)."""
    adj = sp.csr_matrix(adj, dtype=float)
    links = np.broadcast_to(np.asarray(shrink, dtype=float), (adj.shape[0],)).reshape(-1, 1)
    if not np.all(np.isfinite(links)) or np.any(links <= 0):
        raise ValueError("shrink must be positive and finite for every node")
    return sp.bmat([[adj, links], [links.T, None]], format="csr")


def prior_nodes_graph(adj, shrink):
    """Give every node its own extra node connected with weight `shrink` (one number, or one weight per node, 0 means no link)."""
    adj = sp.csr_matrix(adj, dtype=float)
    shrink = np.broadcast_to(np.asarray(shrink, dtype=float), (adj.shape[0],))
    if not np.all(np.isfinite(shrink)) or np.any(shrink < 0):
        raise ValueError("shrink must be finite and not negative")
    links = sp.diags(shrink)
    return sp.bmat([[adj, links], [links, None]], format="csr")
