"""personalized pagerank & sourcerisk computation.
phase 2 of sonic - eq (4)-(6) from the paper.
"""

import numpy as np
import scipy.sparse as sp
from typing import Dict, List, Set, Optional
import networkx as nx


def compute_ppr_power_iteration(
    G: nx.DiGraph,
    source,
    alpha: float = 0.15,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> Dict:
    """ppr vector seeded at source via power iteration.
    eq (4): pi_s = alpha * e_s + (1-alpha) * D^-1 A * pi_s
    solved iteratively.
    """
    nodes = list(G.nodes())
    n = len(nodes)
    node_idx = {v: i for i, v in enumerate(nodes)}

    if source not in node_idx:
        return {v: 0.0 for v in nodes}

    # build transition matrix D^-1 A (row-stochastic)
    rows, cols, data = [], [], []
    for u in nodes:
        out_deg = G.out_degree(u)
        if out_deg == 0:
            continue
        for v in G.successors(u):
            rows.append(node_idx[u])
            cols.append(node_idx[v])
            data.append(1.0 / out_deg)

    if not rows:
        # no edges, return teleport-only
        result = {v: 0.0 for v in nodes}
        result[source] = 1.0
        return result

    T = sp.csr_matrix((data, (rows, cols)), shape=(n, n))

    # power iteration
    pi = np.zeros(n)
    pi[node_idx[source]] = 1.0
    e_s = np.zeros(n)
    e_s[node_idx[source]] = 1.0

    for _ in range(max_iter):
        pi_new = alpha * e_s + (1 - alpha) * (T.T @ pi)
        if np.linalg.norm(pi_new - pi, 1) < tol:
            break
        pi = pi_new

    # normalize
    total = pi.sum()
    if total > 0:
        pi = pi / total

    return {v: float(pi[node_idx[v]]) for v in nodes}


def compute_ppr_closed_form(
    G: nx.DiGraph,
    source,
    alpha: float = 0.15,
) -> Dict:
    """ppr via closed form: pi_s = alpha (I - (1-alpha) D^-1 A)^-1 e_s.
    eq (5): exact solution, feasible for small graphs.
    """
    nodes = list(G.nodes())
    n = len(nodes)
    node_idx = {v: i for i, v in enumerate(nodes)}

    if source not in node_idx or n == 0:
        return {v: 0.0 for v in nodes}

    # build D^-1 A
    rows, cols, data = [], [], []
    for u in nodes:
        out_deg = G.out_degree(u)
        if out_deg == 0:
            continue
        for v in G.successors(u):
            rows.append(node_idx[u])
            cols.append(node_idx[v])
            data.append(1.0 / out_deg)

    T = sp.csr_matrix((data, (rows, cols)), shape=(n, n))

    # (I - (1-alpha) * T^T)^-1 * alpha * e_s
    # using T^T b/c we want column perspective
    M = sp.eye(n) - (1 - alpha) * T.T
    e_s = np.zeros(n)
    e_s[node_idx[source]] = alpha

    try:
        pi = sp.linalg.spsolve(M.tocsc(), e_s)
    except Exception:
        return compute_ppr_power_iteration(G, source, alpha)

    total = pi.sum()
    if total > 0:
        pi = pi / total

    return {v: float(pi[node_idx[v]]) for v in nodes}


def compute_source_risk(
    G: nx.DiGraph,
    posterior: Dict,
    alpha: float = 0.15,
    top_k: int = 10,
    method: str = 'power',
) -> Dict:
    """sourcerisk(v) = sum_s pi(s) * ppr_s(v).
    eq (6): expected ppr under source posterior.
    top_k limits computation to most probable sources.
    """
    nodes = list(G.nodes())
    n = len(nodes)

    # select top-k sources by posterior prob
    sorted_sources = sorted(posterior.items(), key=lambda x: x[1], reverse=True)
    top_sources = sorted_sources[:top_k]

    # renormalize posterior over selected sources
    total_prob = sum(p for _, p in top_sources)
    if total_prob == 0:
        return {v: 0.0 for v in nodes}

    ppr_fn = (compute_ppr_power_iteration if method == 'power'
              else compute_ppr_closed_form)

    # accumulate weighted ppr
    source_risk = {v: 0.0 for v in nodes}

    for source, prob in top_sources:
        weight = prob / total_prob
        ppr_vec = ppr_fn(G, source, alpha=alpha)
        for v in nodes:
            source_risk[v] += weight * ppr_vec.get(v, 0.0)

    return source_risk
