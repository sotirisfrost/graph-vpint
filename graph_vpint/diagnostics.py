import numpy as np
import scipy.sparse as sp
from dataclasses import dataclass
from scipy.sparse.csgraph import connected_components


@dataclass
class GraphReport:
    n_nodes: int
    n_edges: int
    degree_min: int
    degree_mean: float
    degree_max: int
    n_isolated: int
    n_components: int
    n_components_without_known: int
    unreachable_missing: np.ndarray
    component_labels: np.ndarray

    @property
    def n_unreachable_missing(self):
        return int(self.unreachable_missing.size)

    def summary(self):
        """One-line text summary, handy in notebooks and logs."""
        return (f"{self.n_nodes} nodes, {self.n_edges} edges, "
                f"degree {self.degree_min}-{self.degree_max} (mean {self.degree_mean:.1f}), "
                f"{self.n_isolated} isolated, {self.n_components} components, "
                f"{self.n_components_without_known} without a known node "
                f"({self.n_unreachable_missing} missing nodes unreachable)")


def graph_report(adj, known=None):
    """Describe a graph and, if `known` is given, which missing nodes can never be reached."""
    adj = sp.csr_matrix(adj)
    n = adj.shape[0]
    connected = (adj != 0).astype(int)
    degree = np.asarray(connected.sum(axis=1)).ravel()

    n_components, labels = connected_components(connected, directed=False)

    unreachable = np.array([], dtype=int)
    n_without_known = 0
    if known is not None:
        known = np.asarray(known, dtype=bool).ravel()
        if known.shape[0] != n:
            raise ValueError(f"known must have {n} entries, got {known.shape[0]}")
        has_known = np.zeros(n_components, dtype=bool)
        has_known[np.unique(labels[known])] = True
        n_without_known = int((~has_known).sum())
        unreachable = np.flatnonzero(~has_known[labels])

    return GraphReport(
        n_nodes=n,
        n_edges=int(connected.nnz // 2),
        degree_min=int(degree.min()),
        degree_mean=float(degree.mean()),
        degree_max=int(degree.max()),
        n_isolated=int((degree == 0).sum()),
        n_components=int(n_components),
        n_components_without_known=n_without_known,
        unreachable_missing=unreachable,
        component_labels=labels
    )