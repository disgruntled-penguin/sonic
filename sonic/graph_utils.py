"""graph utility fns: scc decomposition, kscc extraction, spectral radius."""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import networkx as nx
from typing import List, Set, Tuple, Optional


def build_adjacency(G: nx.DiGraph) -> sp.csr_matrix:
    """adj matrix from nx digraph, preserving node order."""
    nodes = list(G.nodes())
    node_idx = {n: i for i, n in enumerate(nodes)}
    rows, cols = [], []
    for u, v in G.edges():
        rows.append(node_idx[u])
        cols.append(node_idx[v])
    n = len(nodes)
    data = np.ones(len(rows), dtype=np.float64)
    return sp.csr_matrix((data, (rows, cols)), shape=(n, n)), nodes, node_idx


def spectral_radius(G: nx.DiGraph, tol: float = 1e-6) -> float:
    """largest eigenvalue magnitude of adj matrix via arpack."""
    if G.number_of_nodes() == 0:
        return 0.0
    A, _, _ = build_adjacency(G)
    n = A.shape[0]
    if n <= 2:
        eigs = np.linalg.eigvals(A.toarray())
        return float(np.max(np.abs(eigs))) if len(eigs) > 0 else 0.0
    try:
        vals = spla.eigs(A.astype(np.complex128), k=1, which='LM',
                         tol=tol, return_eigenvectors=False)
        return float(np.max(np.abs(vals)))
    except Exception:
        eigs = np.linalg.eigvals(A.toarray())
        return float(np.max(np.abs(eigs))) if len(eigs) > 0 else 0.0


def find_sccs(G: nx.DiGraph) -> List[Set]:
    """all sccs sorted desc by size."""
    sccs = list(nx.strongly_connected_components(G))
    return sorted(sccs, key=len, reverse=True)


def find_kscc(G: nx.DiGraph) -> Set:
    """kscc = scc with largest spectral radius (thm from dino)."""
    sccs = find_sccs(G)
    # filter trivial (single-node) sccs
    nontrivial = [s for s in sccs if len(s) > 1]
    if not nontrivial:
        return sccs[0] if sccs else set()

    best_scc, best_rho = None, -1.0
    for scc_nodes in nontrivial:
        sub = G.subgraph(scc_nodes).copy()
        rho = spectral_radius(sub)
        if rho > best_rho:
            best_rho = rho
            best_scc = scc_nodes
    return best_scc


def chung_lu_spectral_approx(G: nx.DiGraph, nodes: Optional[Set] = None) -> float:
    """dino's chung-lu approx: (d_in . d_out) / vol(G).
    computes on subgraph induced by `nodes` if provided.
    """
    if nodes is not None:
        sub = G.subgraph(nodes)
    else:
        sub = G

    if sub.number_of_nodes() == 0:
        return 0.0

    d_in = np.array([sub.in_degree(v) for v in sub.nodes()], dtype=np.float64)
    d_out = np.array([sub.out_degree(v) for v in sub.nodes()], dtype=np.float64)
    vol = d_in.sum()  # vol = sum of in-degrees = sum of out-degrees = |E|

    if vol == 0:
        return 0.0
    return float(np.dot(d_in, d_out) / vol)


def sorted_nontrivial_sccs(G: nx.DiGraph) -> List[Tuple[Set, float]]:
    """nontrivial sccs sorted desc by chung-lu spectral approx."""
    sccs = find_sccs(G)
    nontrivial = [s for s in sccs if len(s) > 1]
    scored = []
    for scc_nodes in nontrivial:
        rho_approx = chung_lu_spectral_approx(G, scc_nodes)
        scored.append((scc_nodes, rho_approx))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def remove_node_from_graph(G: nx.DiGraph, node) -> nx.DiGraph:
    """return copy of G w/ node removed."""
    G_new = G.copy()
    G_new.remove_node(node)
    return G_new


def volume(G: nx.DiGraph, nodes: Optional[Set] = None) -> float:
    """vol(G) or vol(subgraph)."""
    if nodes is not None:
        sub = G.subgraph(nodes)
    else:
        sub = G
    return float(sub.number_of_edges())
