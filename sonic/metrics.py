"""evaluation metrics from section vi of the paper.
delta_rho, I_T, T_contain, source det accuracy, sra.
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Set, Tuple, Optional

from sonic.graph_utils import spectral_radius


class EvaluationMetrics:
    """compute all sonic evaluation metrics."""

    @staticmethod
    def spectral_radius_decrease(
        G_original: nx.DiGraph, immunized: Set
    ) -> float:
        """delta_rho = rho(G) - rho(G \ L).
        eq (9): primary containment metric.
        """
        rho_before = spectral_radius(G_original)
        G_after = G_original.copy()
        G_after.remove_nodes_from(immunized)
        rho_after = spectral_radius(G_after)
        return rho_before - rho_after

    @staticmethod
    def total_infected_at_T(
        trajectory: List[Tuple[int, int]], T: int
    ) -> int:
        """I_T: infected count at timestep T."""
        for t, count in trajectory:
            if t == T:
                return count
        # if sim ended before T, last known count
        return trajectory[-1][1] if trajectory else 0

    @staticmethod
    def time_to_containment(
        trajectory: List[Tuple[int, int]],
        total_nodes: int,
        threshold_frac: float = 0.01,
    ) -> Optional[int]:
        """T_contain: first t where infected < 1% of network.
        returns None if never contained.
        """
        threshold = int(total_nodes * threshold_frac)
        for t, count in trajectory:
            if count <= threshold:
                return t
        return None

    @staticmethod
    def source_detection_accuracy(
        posterior: Dict, true_source, k_values: List[int] = None
    ) -> Dict[int, float]:
        """top-k source detection accuracy.
        fraction of times true source is in top-k by pi(v).
        """
        if k_values is None:
            k_values = [1, 5, 10]

        sorted_nodes = sorted(posterior.items(), key=lambda x: x[1],
                              reverse=True)
        ranked = [n for n, _ in sorted_nodes]

        results = {}
        for k in k_values:
            results[k] = 1.0 if true_source in ranked[:k] else 0.0
        return results

    @staticmethod
    def source_risk_alignment(
        source_risk: Dict,
        ground_truth_order: Dict,
    ) -> float:
        """sra = cosine similarity between sourcerisk and gt infection order.
        eq (10): diagnostic for phase 2 quality.
        """
        common = set(source_risk.keys()) & set(ground_truth_order.keys())
        if not common:
            return 0.0

        nodes = sorted(common)
        r = np.array([source_risk[v] for v in nodes])
        g = np.array([ground_truth_order[v] for v in nodes])

        norm_r = np.linalg.norm(r)
        norm_g = np.linalg.norm(g)

        if norm_r == 0 or norm_g == 0:
            return 0.0

        return float(np.dot(r, g) / (norm_r * norm_g))

    @staticmethod
    def avg_trajectory(
        trajectories: List[List[Tuple[int, int]]]
    ) -> List[Tuple[int, float]]:
        """average multiple sim trajectories for smoother curves."""
        if not trajectories:
            return []

        max_t = max(traj[-1][0] for traj in trajectories)
        avg = []
        for t in range(max_t + 1):
            counts = []
            for traj in trajectories:
                # find count at time t
                c = 0
                for tt, cc in traj:
                    if tt <= t:
                        c = cc
                    else:
                        break
                counts.append(c)
            avg.append((t, float(np.mean(counts))))
        return avg
