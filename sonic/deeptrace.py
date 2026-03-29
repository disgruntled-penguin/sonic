"""deeptrace: gnn-based backward contact tracing for source inference.
phase 1 of sonic - produces source posterior pi(v) via graphsage+lstm.
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import SAGEConv
    from torch_geometric.data import Data
    from torch_geometric.utils import from_networkx
    HAS_PYG = True
except ImportError:
    HAS_PYG = False


# ── node feature computation ──

def infected_proportion_ratio(G: nx.DiGraph, infected: set) -> Dict:
    """r_hat(v) = infected_neighbors(v) / degree(v).
    eq from deeptrace - measures local infection density.
    """
    ratios = {}
    for v in G.nodes():
        neighbors = set(G.predecessors(v)) | set(G.successors(v))
        d = len(neighbors)
        if d == 0:
            ratios[v] = 0.0
            continue
        d_hat = len(neighbors & infected)
        ratios[v] = d_hat / d
    return ratios


def boundary_distance_ratio(G: nx.DiGraph, infected: set) -> Dict:
    """r_check(v) = dist to boundary / max_dist.
    boundary = infected nodes adjacent to non-infected nodes.
    """
    # find boundary nodes
    boundary = set()
    for v in infected:
        for u in G.successors(v):
            if u not in infected:
                boundary.add(v)
                break

    if not boundary:
        boundary = infected

    # bfs dist from each node to nearest boundary node
    ratios = {}
    sub = G.subgraph(infected)
    undirected = sub.to_undirected()

    # multi-source bfs from boundary
    dist = {}
    from collections import deque
    queue = deque()
    for b in boundary:
        dist[b] = 0
        queue.append(b)

    while queue:
        v = queue.popleft()
        for u in undirected.neighbors(v):
            if u not in dist:
                dist[u] = dist[v] + 1
                queue.append(u)

    max_dist = max(dist.values()) if dist else 1
    if max_dist == 0:
        max_dist = 1

    for v in G.nodes():
        if v in dist:
            ratios[v] = dist[v] / max_dist
        else:
            ratios[v] = 0.0

    return ratios


def compute_node_features(
    G: nx.DiGraph, infected: set
) -> Tuple[Dict, np.ndarray]:
    """compute 2d feature vector [r_hat, r_check] per node."""
    r_hat = infected_proportion_ratio(G, infected)
    r_check = boundary_distance_ratio(G, infected)

    nodes = list(G.nodes())
    features = np.zeros((len(nodes), 2), dtype=np.float32)
    node_idx = {}
    for i, v in enumerate(nodes):
        node_idx[v] = i
        features[i, 0] = r_hat.get(v, 0.0)
        features[i, 1] = r_check.get(v, 0.0)

    return node_idx, features


# ── graphsage + lstm model ──

class LSTMAggregator(nn.Module):
    """lstm-based neighbor aggregation from graphsage paper."""

    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden_dim, batch_first=True)

    def forward(self, neighbor_feats: torch.Tensor) -> torch.Tensor:
        # neighbor_feats: [batch, num_neighbors, feat_dim]
        # shuffle neighbors for permutation invariance (approx)
        idx = torch.randperm(neighbor_feats.size(1))
        neighbor_feats = neighbor_feats[:, idx, :]
        _, (h_n, _) = self.lstm(neighbor_feats)
        return h_n.squeeze(0)  # [batch, hidden_dim]


class DeepTraceGNN(nn.Module):
    """graphsage gnn for source likelihood prediction.
    predicts h_v^(L) = log-likelihood that v is the source.
    """

    def __init__(self, in_dim: int = 2, hidden_dim: int = 64,
                 num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.num_layers = num_layers

        if HAS_PYG:
            self.convs = nn.ModuleList()
            self.convs.append(SAGEConv(in_dim, hidden_dim))
            for _ in range(num_layers - 1):
                self.convs.append(SAGEConv(hidden_dim, hidden_dim))
        else:
            # fallback: simple linear layers
            self.lins = nn.ModuleList()
            self.lins.append(nn.Linear(in_dim, hidden_dim))
            for _ in range(num_layers - 1):
                self.lins.append(nn.Linear(hidden_dim, hidden_dim))

        self.out = nn.Linear(hidden_dim, 1)
        self.dropout = dropout

    def forward(self, x, edge_index=None):
        if HAS_PYG and edge_index is not None:
            for conv in self.convs:
                x = conv(x, edge_index)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        else:
            for lin in self.lins:
                x = lin(x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        return self.out(x).squeeze(-1)  # [n_nodes] logits


# ── deeptrace wrapper ──

class DeepTrace:
    """deeptrace source inference engine.
    wraps gnn training + inference for source posterior pi(v).
    """

    def __init__(self, hidden_dim: int = 64, num_layers: int = 3,
                 lr: float = 1e-3, device: str = 'cpu'):
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lr = lr
        self.device = torch.device(device)
        self.model = None

    def _build_model(self, in_dim: int = 2):
        self.model = DeepTraceGNN(
            in_dim=in_dim, hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
        ).to(self.device)

    def _graph_to_pyg(self, G: nx.DiGraph, features: np.ndarray,
                      node_idx: Dict) -> Optional['Data']:
        """convert nx graph + features to pyg data obj."""
        if not HAS_PYG:
            return None

        nodes = list(G.nodes())
        edges_src, edges_dst = [], []
        for u, v in G.edges():
            if u in node_idx and v in node_idx:
                edges_src.append(node_idx[u])
                edges_dst.append(node_idx[v])

        edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
        x = torch.tensor(features, dtype=torch.float32)
        return Data(x=x, edge_index=edge_index)

    def train_on_synthetic(
        self, G: nx.DiGraph, num_epidemics: int = 100,
        epochs: int = 50, beta: float = 0.03
    ):
        """pre-train on synthetic epidemics generated via sis on G.
        creates training data w/ known sources.
        uses higher beta for training to ensure non-trivial epidemics.
        """
        from sonic.epidemic import SISSimulator

        self._build_model(in_dim=2)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        nodes = list(G.nodes())
        if not nodes:
            return

        # pre-generate training epidemics (reuse across epochs)
        train_beta = max(beta, 0.1)  # higher beta for training diversity
        training_data = []
        attempts = 0
        while len(training_data) < num_epidemics and attempts < num_epidemics * 5:
            source = nodes[np.random.randint(len(nodes))]
            sim = SISSimulator(G, beta=train_beta, gamma=0.005,
                               seed=np.random.randint(2**31))
            infected = sim.seed_and_spread(source, steps=8)
            attempts += 1
            if len(infected) < 3:
                continue
            node_idx, features = compute_node_features(G, infected)
            if source not in node_idx:
                continue
            training_data.append((source, node_idx, features))

        if not training_data:
            print("  [warn] no valid training epidemics, using heuristic")
            return

        print(f"  generated {len(training_data)} training epidemics")

        # pyg data for full graph (if available)
        full_node_idx = {v: i for i, v in enumerate(nodes)}

        self.model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            np.random.shuffle(training_data)

            for source, node_idx, features in training_data:
                x = torch.tensor(features, dtype=torch.float32).to(self.device)

                # target: index of source node
                target_idx = node_idx[source]
                target = torch.tensor([target_idx], dtype=torch.long).to(self.device)

                # fwd pass
                if HAS_PYG:
                    data = self._graph_to_pyg(G, features, node_idx)
                    if data is not None and data.edge_index.numel() > 0:
                        logits = self.model(data.x.to(self.device),
                                            data.edge_index.to(self.device))
                    else:
                        logits = self.model(x)
                else:
                    logits = self.model(x)

                loss = F.cross_entropy(logits.unsqueeze(0), target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

        self.model.eval()

    def infer_source_posterior(
        self, G: nx.DiGraph, infected: set
    ) -> Dict:
        """run inference to get source posterior pi(v) for all v in infected.
        eq (3): pi(v) = softmax(h_v^(L)) over infected nodes.
        returns dict {node: probability}.
        """
        if self.model is None:
            # fallback: heuristic based on centrality if untrained
            return self._heuristic_posterior(G, infected)

        node_idx, features = compute_node_features(G, infected)
        x = torch.tensor(features, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            if HAS_PYG:
                data = self._graph_to_pyg(G, features, node_idx)
                if data is not None:
                    logits = self.model(data.x.to(self.device),
                                        data.edge_index.to(self.device))
                else:
                    logits = self.model(x)
            else:
                logits = self.model(x)

        # extract logits only for infected nodes, apply softmax
        infected_indices = [node_idx[v] for v in infected if v in node_idx]
        infected_nodes = [v for v in infected if v in node_idx]

        if not infected_indices:
            return self._heuristic_posterior(G, infected)

        infected_logits = logits[infected_indices]
        probs = F.softmax(infected_logits, dim=0).cpu().numpy()

        posterior = {}
        for v, p in zip(infected_nodes, probs):
            posterior[v] = float(p)

        return posterior

    def _heuristic_posterior(
        self, G: nx.DiGraph, infected: set
    ) -> Dict:
        """fallback heuristic posterior using rumor centrality approx.
        uses closeness centrality on infected subgraph as proxy.
        """
        sub = G.subgraph(infected).copy()
        if sub.number_of_nodes() == 0:
            return {}

        # use in-degree + closeness as heuristic score
        try:
            centrality = nx.closeness_centrality(sub)
        except Exception:
            centrality = {v: 1.0 / len(infected) for v in infected}

        in_deg = dict(sub.in_degree())
        scores = {}
        for v in infected:
            c = centrality.get(v, 0.0)
            d = in_deg.get(v, 0)
            scores[v] = c + 0.1 * d

        # softmax normalization
        vals = np.array(list(scores.values()))
        if vals.max() == vals.min():
            uniform = 1.0 / len(infected)
            return {v: uniform for v in infected}

        # temperature-scaled softmax
        vals = vals - vals.max()
        exp_vals = np.exp(vals * 2.0)
        total = exp_vals.sum()

        posterior = {}
        for v, ev in zip(scores.keys(), exp_vals):
            posterior[v] = float(ev / total)

        return posterior
