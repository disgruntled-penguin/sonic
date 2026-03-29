"""sis epidemic simulator on directed networks.
used for training deeptrace + evaluating containment strategies.
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Set, Tuple, Optional


class SISSimulator:
    """discrete-time sis model on directed graphs.
    S -> I with prob beta per infected neighbor (along edges).
    I -> S with prob gamma per timestep.
    """

    def __init__(self, G: nx.DiGraph, beta: float = 0.03,
                 gamma: float = 0.01, seed: Optional[int] = None):
        self.G = G
        self.beta = beta
        self.gamma = gamma
        self.rng = np.random.RandomState(seed)
        self.nodes = list(G.nodes())
        self.n = len(self.nodes)

    def seed_and_spread(self, source, steps: int = 10) -> set:
        """run sis from single source for fixed steps.
        returns set of infected nodes.
        """
        infected = {source}
        for _ in range(steps):
            new_infected = set(infected)
            # infection step: S -> I
            for v in infected:
                for u in self.G.successors(v):
                    if u not in new_infected:
                        if self.rng.random() < self.beta:
                            new_infected.add(u)
            # recovery step: I -> S
            to_recover = set()
            for v in infected:
                if self.rng.random() < self.gamma:
                    to_recover.add(v)
            infected = new_infected - to_recover
            if not infected:
                infected = {source}  # keep source alive
        return infected

    def simulate(
        self, immunized: Set = None, init_infected_frac: float = 0.95,
        max_time: int = 200, source: Optional[int] = None,
    ) -> List[Tuple[int, int]]:
        """full sis simulation returning infection count per timestep.
        immunized nodes are pre-removed from the graph.
        """
        if immunized is None:
            immunized = set()

        active_nodes = [v for v in self.nodes if v not in immunized]
        if not active_nodes:
            return [(0, 0)]

        G_active = self.G.subgraph(active_nodes).copy()

        # init: infect fraction of nodes
        if source is not None:
            # seed from specific source, spread for a bit
            infected = self.seed_and_spread(source, steps=3)
            infected = infected & set(active_nodes)
        else:
            n_init = max(1, int(len(active_nodes) * init_infected_frac))
            infected_list = self.rng.choice(
                active_nodes, size=n_init, replace=False
            )
            infected = set(infected_list.tolist())

        trajectory = [(0, len(infected))]

        for t in range(1, max_time + 1):
            new_infected = set(infected)

            # infection along directed edges
            for v in infected:
                if v not in G_active:
                    continue
                for u in G_active.successors(v):
                    if u not in new_infected:
                        if self.rng.random() < self.beta:
                            new_infected.add(u)

            # recovery
            to_recover = set()
            for v in infected:
                if self.rng.random() < self.gamma:
                    to_recover.add(v)

            infected = new_infected - to_recover
            trajectory.append((t, len(infected)))

            if len(infected) == 0:
                break

        return trajectory

    def run_multiple(
        self, immunized: Set = None, n_trials: int = 20,
        **kwargs,
    ) -> List[List[Tuple[int, int]]]:
        """run multiple independent trials for statistical significance."""
        results = []
        for trial in range(n_trials):
            self.rng = np.random.RandomState(
                self.rng.randint(0, 2**31) + trial
            )
            traj = self.simulate(immunized=immunized, **kwargs)
            results.append(traj)
        return results
