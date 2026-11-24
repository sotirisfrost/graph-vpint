import numpy as np
import scipy.sparse as sp


def random_mask(n, missing_fraction=0.5, seed=None):
    """Random gaps: hide a random share of the points (True = known)."""
    if not 0.0 < missing_fraction < 1.0:
        raise ValueError(f"missing_fraction must be between 0 and 1, got {missing_fraction}")
    n_missing = min(max(int(round(missing_fraction * n)), 1), n - 1)
    known = np.ones(n, dtype=bool)
    known[np.random.default_rng(seed).choice(n, size=n_missing, replace=False)] = False
    return known


def clustered_mask(adj, missing_fraction=0.5, walk_length=10, seed=None):
    """Clustered gaps: random walks on the graph hide the points they visit (True = known)."""
    adj = sp.csr_matrix(adj)
    n = adj.shape[0]
    if not 0.0 < missing_fraction < 1.0:
        raise ValueError(f"missing_fraction must be between 0 and 1, got {missing_fraction}")
    if walk_length < 1:
        raise ValueError(f"walk_length must be at least 1, got {walk_length}")
    n_missing = min(max(int(round(missing_fraction * n)), 1), n - 1)

    rng = np.random.default_rng(seed)
    known = np.ones(n, dtype=bool)
    hidden = 0
    while hidden < n_missing:
        node = rng.choice(np.flatnonzero(known))  # every walk starts at a known point so it opens a new gap
        for _ in range(walk_length):
            if known[node]:
                known[node] = False
                hidden += 1
                if hidden == n_missing:
                    break
            neighbours = adj.indices[adj.indptr[node]:adj.indptr[node + 1]]
            if neighbours.size == 0:
                break
            node = rng.choice(neighbours)
    return known


def make_masks(adj, fractions=(0.2, 0.5, 0.8), seeds=range(10), walk_length=10):
    """Random and clustered masks for every missing fraction and seed, as dicts for `save_masks`."""
    n = sp.csr_matrix(adj).shape[0]
    masks = [{"known": random_mask(n, frac, seed=s), "mask_type": "random", "missing": frac, "seed": s} for frac in fractions for s in seeds]
    masks += [{"known": clustered_mask(adj, frac, walk_length, seed=s), "mask_type": "clustered", "missing": frac, "seed": s} for frac in fractions for s in seeds]
    return masks


def check_masks(masks, n):
    """Raise a ValueError if a mask has the wrong length, no known point, no hidden point or a share of hidden points that does not match its label."""
    for i, mask in enumerate(masks):
        known = np.asarray(mask["known"])
        if known.dtype != bool or known.shape != (n,):
            raise ValueError(f"mask {i} must be a boolean array of length {n}, got {known.dtype} {known.shape}")
        if known.all() or not known.any():
            raise ValueError(f"mask {i} must have both known and hidden points")
        if "missing" in mask and abs((~known).mean() - mask["missing"]) > 1.0 / n:
            raise ValueError(f"mask {i} hides {(~known).mean():.3f} of the points but is labelled {mask['missing']}")


def hidden_neighbour_share(adj, known):
    """Share of a hidden point's neighbours that are also hidden, averaged over hidden points (about the missing fraction for random gaps, higher for clustered ones)."""
    adj = (sp.csr_matrix(adj) != 0).astype(float)
    degree = np.asarray(adj.sum(axis=1)).ravel()
    hidden = ~np.asarray(known, dtype=bool)
    keep = hidden & (degree > 0)
    return float(np.mean((adj @ hidden.astype(float))[keep] / degree[keep]))


def save_masks(path, masks, ids):
    """Save masks to one .npz file: known (M, N), one array per label and the count point ids, so both of us use exactly the same masks."""
    data = {"known": np.array([m["known"] for m in masks], dtype=bool), "ids": np.asarray(ids)}
    for key in masks[0]:
        if key != "known":
            data[key] = np.array([m[key] for m in masks])
    np.savez_compressed(path, **data)


def load_masks(path):
    """Load masks saved with `save_masks`. Returns (masks, ids)."""
    data = np.load(path, allow_pickle=False)
    labels = [key for key in data.files if key not in ("known", "ids")]
    masks = [{"known": known, **{key: data[key][i].item() for key in labels}} for i, known in enumerate(data["known"])]
    return masks, data["ids"]
