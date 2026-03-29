"""dino: epidemic containment via spectral-radius-driven immunization.
implements eq (1) and eq (8) from the paper - degree-based delta_spec.
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Set, Tuple, Optional

from sonic.graph_utils import (
    chung_lu_spectral_approx,
    sorted_nontrivial_sccs,
    find_kscc,
)


def compute_delta_spec(
    G: nx.DiGraph, scc_nodes: Set, node
) -> float:
    """delta_spec(v) = rho_approx(G) - rho_approx(G \ {v}).
    eq (8): structural spectral radius decrease from removing node v.
    """
    rho_before = chung_lu_spectral_approx(G, scc_nodes)

    # compute degrees in the subgraph w/o node v
    remaining = scc_nodes - {node}
    if len(remaining) <= 1:
        return rho_before

    rho_after = chung_lu_spectral_approx(G, remaining)
    return max(rho_before - rho_after, 0.0)


def compute_dino_score(
    G: nx.DiGraph, scc_nodes: Set, node
) -> float:
    """f_dino(v) = (d_in . d_out) / vol for G \ {v}.
    eq (1): lower = better candidate for removal.
    """
    remaining = scc_nodes - {node}
    if len(remaining) == 0:
        return 0.0
    return chung_lu_spectral_approx(G, remaining)


class DINO:
    """dino baseline: greedy kscc immunization via spectral approx."""

    def __init__(self, G: nx.DiGraph):
        self.G = G.copy()

    def immunize(self, k: int) -> List:
        """select k nodes for removal using dino's greedy strategy.
        returns ordered list of removed nodes.
        """
        G = self.G.copy()
        removed = []

        # get sorted nontrivial sccs
        scc_queue = sorted_nontrivial_sccs(G)

        for _ in range(k):
            if not scc_queue:
                break

            # pop scc w/ highest approx spectral radius
            current_scc, _ = scc_queue.pop(0)

            if len(current_scc) <= 1:
                # trivial scc, skip
                continue

            # score each node in current scc by dino criterion
            best_node, best_score = None, float('inf')
            for v in current_scc:
                score = compute_dino_score(G, current_scc, v)
                if score < best_score:
                    best_score = score
                    best_node = v

            if best_node is None:
                continue

            removed.append(best_node)
            G.remove_node(best_node)

            # recompute sccs from the broken scc
            remaining = current_scc - {best_node}
            sub = G.subgraph(remaining)
            new_sccs = list(nx.strongly_connected_components(sub))
            for new_scc in new_sccs:
                if len(new_scc) > 1:
                    rho = chung_lu_spectral_approx(G, new_scc)
                    # insert sorted desc
                    inserted = False
                    for i, (s, r) in enumerate(scc_queue):
                        if rho > r:
                            scc_queue.insert(i, (new_scc, rho))
                            inserted = True
                            break
                    if not inserted:
                        scc_queue.append((new_scc, rho))

        return removed
