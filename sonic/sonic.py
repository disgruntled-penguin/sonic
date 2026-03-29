"""sonic: source-oriented network immunization & containment.
main algorithm (alg 1) combining all three phases.
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Set, Tuple, Optional

from sonic.graph_utils import (
    chung_lu_spectral_approx,
    sorted_nontrivial_sccs,
    find_kscc,
    spectral_radius,
)
from sonic.dino import compute_delta_spec
from sonic.deeptrace import DeepTrace
from sonic.ppr import compute_source_risk


def _min_max_normalize(scores: Dict) -> Dict:
    """min-max normalize scores to [0, 1]."""
    if not scores:
        return {}
    vals = np.array(list(scores.values()))
    mn, mx = vals.min(), vals.max()
    if mx - mn < 1e-12:
        return {k: 0.5 for k in scores}
    return {k: float((v - mn) / (mx - mn)) for k, v in scores.items()}


class SONIC:
    """sonic: 3-phase source-conditioned immunization.

    phase 1: source posterior via deeptrace gnn
    phase 2: e-ppr sourcerisk computation
    phase 3: composite scoring w/ greedy kscc removal
    """

    def __init__(
        self,
        G: nx.DiGraph,
        alpha_w: float = 0.5,
        beta_w: float = 0.5,
        ppr_alpha: float = 0.15,
        top_k_sources: int = 10,
        deeptrace_hidden: int = 64,
        deeptrace_layers: int = 3,
        device: str = 'cpu',
    ):
        assert abs(alpha_w + beta_w - 1.0) < 1e-6, "alpha_w + beta_w must = 1"
        self.G = G.copy()
        self.alpha_w = alpha_w
        self.beta_w = beta_w
        self.ppr_alpha = ppr_alpha
        self.top_k = top_k_sources
        self.device = device

        # init deeptrace
        self.deeptrace = DeepTrace(
            hidden_dim=deeptrace_hidden,
            num_layers=deeptrace_layers,
            device=device,
        )

        # cached results
        self._posterior = None
        self._source_risk = None

    def train_deeptrace(self, num_epidemics: int = 100,
                        epochs: int = 50, beta: float = 0.03):
        """pre-train deeptrace on synthetic epidemics."""
        self.deeptrace.train_on_synthetic(
            self.G, num_epidemics=num_epidemics,
            epochs=epochs, beta=beta,
        )

    def phase1_source_posterior(
        self, infected: set, posterior_override: Optional[Dict] = None,
    ) -> Dict:
        """phase 1: infer source posterior pi(v) from infected subgraph.
        optionally accept pre-computed posterior.
        """
        if posterior_override is not None:
            self._posterior = posterior_override
        else:
            self._posterior = self.deeptrace.infer_source_posterior(
                self.G, infected
            )
        return self._posterior

    def phase2_source_risk(
        self, posterior: Optional[Dict] = None,
    ) -> Dict:
        """phase 2: compute e-ppr sourcerisk for all nodes.
        eq (6): sourcerisk(v) = E_pi[ppr_s(v)].
        """
        if posterior is None:
            posterior = self._posterior
        if posterior is None:
            raise ValueError("run phase1 first or provide posterior")

        self._source_risk = compute_source_risk(
            self.G, posterior,
            alpha=self.ppr_alpha,
            top_k=self.top_k,
        )
        return self._source_risk

    def phase3_immunize(
        self, k: int,
        source_risk: Optional[Dict] = None,
        adaptive: bool = False,
        infected: Optional[set] = None,
    ) -> List:
        """phase 3: greedy composite-scored immunization (alg 1).
        selects k nodes from kscc using sonic score.

        if adaptive=True, recomputes posterior+sourcerisk after each removal.
        """
        if source_risk is None:
            source_risk = self._source_risk
        if source_risk is None:
            raise ValueError("run phase2 first or provide source_risk")

        G = self.G.copy()
        removed = []
        current_risk = dict(source_risk)

        # init scc queue sorted by approx spectral radius
        scc_queue = sorted_nontrivial_sccs(G)

        for step in range(k):
            if not scc_queue:
                break

            # pop top scc
            current_scc, _ = scc_queue.pop(0)

            if len(current_scc) <= 1:
                continue

            # compute delta_spec for each node in scc
            delta_specs = {}
            for v in current_scc:
                delta_specs[v] = compute_delta_spec(G, current_scc, v)

            # get sourcerisk for scc nodes
            scc_risks = {v: current_risk.get(v, 0.0) for v in current_scc}

            # normalize both components to [0,1]
            norm_delta = _min_max_normalize(delta_specs)
            norm_risk = _min_max_normalize(scc_risks)

            # composite sonic score: eq (7)
            scores = {}
            for v in current_scc:
                scores[v] = (self.alpha_w * norm_delta.get(v, 0.0) +
                             self.beta_w * norm_risk.get(v, 0.0))

            # select highest scoring node
            best_node = max(scores, key=scores.get)
            removed.append(best_node)
            G.remove_node(best_node)

            # recompute sccs from broken component
            remaining = current_scc - {best_node}
            if remaining:
                sub = G.subgraph(remaining)
                new_sccs = list(nx.strongly_connected_components(sub))
                for new_scc in new_sccs:
                    if len(new_scc) > 1:
                        rho = chung_lu_spectral_approx(G, new_scc)
                        inserted = False
                        for i, (s, r) in enumerate(scc_queue):
                            if rho > r:
                                scc_queue.insert(i, (new_scc, rho))
                                inserted = True
                                break
                        if not inserted:
                            scc_queue.append((new_scc, rho))

            # adaptive: recompute posterior & risk on modified graph
            if adaptive and infected is not None and step < k - 1:
                updated_infected = infected - set(removed)
                if len(updated_infected) > 2:
                    new_posterior = self.deeptrace.infer_source_posterior(
                        G, updated_infected
                    )
                    current_risk = compute_source_risk(
                        G, new_posterior,
                        alpha=self.ppr_alpha,
                        top_k=self.top_k,
                    )

        return removed

    def immunize(
        self, infected: set, k: int,
        posterior_override: Optional[Dict] = None,
        adaptive: bool = False,
    ) -> Tuple[List, Dict, Dict]:
        """full sonic pipeline: phase1 -> phase2 -> phase3.
        returns (removed_nodes, posterior, source_risk).
        """
        # phase 1
        posterior = self.phase1_source_posterior(
            infected, posterior_override=posterior_override,
        )

        # phase 2
        source_risk = self.phase2_source_risk(posterior)

        # phase 3
        removed = self.phase3_immunize(
            k, source_risk=source_risk,
            adaptive=adaptive, infected=infected,
        )

        return removed, posterior, source_risk
