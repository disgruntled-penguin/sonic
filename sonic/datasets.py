"""dataset loaders for sonic experiments.
higgs twitter, pheme, reddit hyperlink, hiv transmission.
also includes synthetic graph generators for testing.
"""

import os
import networkx as nx
import numpy as np
from typing import Optional, Tuple
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"


def _ensure_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)


# ── synthetic generators for testing ──

def generate_directed_powerlaw(
    n: int = 500, m: int = 3, seed: int = 42,
) -> nx.DiGraph:
    """directed scale-free graph for quick testing."""
    G = nx.scale_free_graph(n, seed=seed)
    # remove self-loops and multi-edges
    G = nx.DiGraph(G)
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def generate_directed_sbm(
    sizes: list = None, p_in: float = 0.05, p_out: float = 0.005,
    seed: int = 42,
) -> nx.DiGraph:
    """directed stochastic block model for community structure tests."""
    if sizes is None:
        sizes = [100, 100, 100]
    rng = np.random.RandomState(seed)
    n = sum(sizes)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))

    node_community = {}
    offset = 0
    for idx, s in enumerate(sizes):
        for i in range(offset, offset + s):
            node_community[i] = idx
        offset += s

    for u in range(n):
        for v in range(n):
            if u == v:
                continue
            p = p_in if node_community[u] == node_community[v] else p_out
            if rng.random() < p:
                G.add_edge(u, v)
    return G


# ── real dataset loaders ──

def load_hiv_network(filepath: Optional[str] = None) -> nx.DiGraph:
    """hiv transmission network from dino paper.
    |V|=1288, |E|=2148, rho=7.32.
    expects edge list file w/ format: src dst (one per line).
    """
    if filepath is None:
        filepath = DATA_DIR / "hiv" / "edges.txt"

    if not os.path.exists(filepath):
        print(f"[warn] hiv dataset not found at {filepath}")
        print("[info] generating synthetic proxy w/ similar stats")
        return _generate_hiv_proxy()

    G = nx.DiGraph()
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('%'):
                continue
            parts = line.split()
            if len(parts) >= 2:
                u, v = int(parts[0]), int(parts[1])
                G.add_edge(u, v)
    return G


def _generate_hiv_proxy(n: int = 1288, m_edges: int = 2148,
                         seed: int = 42) -> nx.DiGraph:
    """synthetic directed graph w/ hiv-like stats for testing."""
    rng = np.random.RandomState(seed)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))

    # preferential attachment style
    edges_added = 0
    deg = np.ones(n)

    while edges_added < m_edges:
        u = rng.randint(0, n)
        # weighted random target by degree
        probs = deg / deg.sum()
        v = rng.choice(n, p=probs)
        if u != v and not G.has_edge(u, v):
            G.add_edge(u, v)
            deg[u] += 1
            deg[v] += 1
            edges_added += 1

    return G


def load_higgs_twitter(filepath: Optional[str] = None) -> nx.DiGraph:
    """higgs twitter retweet network.
    expects tsv: src dst timestamp.
    """
    if filepath is None:
        filepath = DATA_DIR / "higgs" / "higgs-retweet_network.edgelist"

    if not os.path.exists(filepath):
        print(f"[warn] higgs dataset not found at {filepath}")
        print("[info] download from: https://snap.stanford.edu/data/higgs-twitter.html")
        print("[info] using synthetic proxy")
        return generate_directed_powerlaw(n=5000, seed=101)

    G = nx.DiGraph()
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 2:
                u, v = int(parts[0]), int(parts[1])
                G.add_edge(u, v)
    return G


def load_pheme(filepath: Optional[str] = None) -> nx.DiGraph:
    """pheme rumour propagation network.
    expects edge list format.
    """
    if filepath is None:
        filepath = DATA_DIR / "pheme" / "edges.txt"

    if not os.path.exists(filepath):
        print(f"[warn] pheme dataset not found at {filepath}")
        print("[info] using synthetic proxy w/ community structure")
        return generate_directed_sbm(
            sizes=[200, 200, 150, 100, 80], p_in=0.03, p_out=0.002,
            seed=202,
        )

    G = nx.DiGraph()
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 2:
                u, v = int(parts[0]), int(parts[1])
                G.add_edge(u, v)
    return G


def load_reddit_hyperlink(filepath: Optional[str] = None) -> nx.DiGraph:
    """reddit hyperlink network.
    expects tsv: src_subreddit dst_subreddit ...
    """
    if filepath is None:
        filepath = DATA_DIR / "reddit" / "soc-redditHyperlinks-body.tsv"

    if not os.path.exists(filepath):
        print(f"[warn] reddit dataset not found at {filepath}")
        print("[info] download from: https://snap.stanford.edu/data/soc-RedditHyperlinks.html")
        print("[info] using synthetic proxy")
        return generate_directed_powerlaw(n=3000, seed=303)

    G = nx.DiGraph()
    with open(filepath, 'r') as f:
        header = True
        for line in f:
            if header:
                header = False
                continue
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                src, dst = parts[0], parts[1]
                G.add_edge(src, dst)
    return G


def load_dataset(name: str, filepath: Optional[str] = None) -> nx.DiGraph:
    """unified loader by dataset name."""
    loaders = {
        'hiv': load_hiv_network,
        'higgs': load_higgs_twitter,
        'pheme': load_pheme,
        'reddit': load_reddit_hyperlink,
        'synthetic_powerlaw': lambda fp=None: generate_directed_powerlaw(),
        'synthetic_sbm': lambda fp=None: generate_directed_sbm(),
    }
    name = name.lower()
    if name not in loaders:
        raise ValueError(f"unknown dataset: {name}. choose from {list(loaders.keys())}")
    return loaders[name](filepath)
