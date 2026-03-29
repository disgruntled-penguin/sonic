# SONIC: Source-Oriented Network Immunization and Containment

Implementation of the SONIC framework for epidemic containment in directed social graphs, combining GNN-based source inference with spectral-radius-driven node immunization.

## Architecture

```
sonic/
├── __init__.py          # package exports
├── graph_utils.py       # scc, kscc, spectral radius, chung-lu approx
├── dino.py              # dino baseline (spectral immunization)
├── deeptrace.py         # phase 1: gnn source posterior inference
├── ppr.py               # phase 2: personalized pagerank & sourcerisk
├── sonic.py             # phase 3: main sonic algorithm (alg 1)
├── epidemic.py          # sis epidemic simulator
├── metrics.py           # evaluation: delta_rho, I_T, T_contain, SRA
└── datasets.py          # dataset loaders + synthetic generators
run_sonic.py             # experiment runner w/ baselines & ablation
```

## Pipeline (3 Phases)

1. **Phase 1** - Source posterior `π(v)` via DeepTrace GNN on infected subgraph
2. **Phase 2** - SourceRisk via Expected Personalized PageRank (E-PPR)
3. **Phase 3** - Composite scoring `Score = α_w·ΔSpec + β_w·SourceRisk` for greedy KSCC immunization

## Quick Start

```bash
pip install -r requirements.txt

# single run on synthetic graph (fast test)
python run_sonic.py --dataset synthetic_powerlaw --budget 50 --beta-w 0.5 --no-train

# full ablation sweep (beta_w from 0 to 1)
python run_sonic.py --dataset synthetic_powerlaw --budget 50

# with deeptrace training
python run_sonic.py --dataset synthetic_powerlaw --budget 50 --beta-w 0.5

# on real data (provide paths)
python run_sonic.py --dataset hiv --data-path data/hiv/edges.txt --budget 100 300
```

## Datasets

| Dataset | |V| | |E| | Source |
|---------|-----|-----|--------|
| HIV Transmission | 1,288 | 2,148 | DINO paper |
| Higgs Twitter | 456K | 14.8M | [SNAP](https://snap.stanford.edu/data/higgs-twitter.html) |
| PHEME Rumour | ~105K tweets | 330 threads | [PHEME](https://figshare.com/articles/dataset/PHEME_dataset) |
| Reddit Hyperlink | 35K | 137K | [SNAP](https://snap.stanford.edu/data/soc-RedditHyperlinks.html) |

Place datasets in `data/<name>/` or pass `--data-path`. Synthetic proxies auto-generate when real data is absent.

## Baselines

- **DINO**: Greedy spectral radius reduction (source-agnostic)
- **Degree**: Top-k by total degree
- **Katz**: Top-k by Katz centrality
- **PageRank**: Top-k by PageRank

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `alpha_w` | 0.5 | Weight for structural (ΔSpec) component |
| `beta_w` | 0.5 | Weight for source (SourceRisk) component |
| `ppr_alpha` | 0.15 | PPR teleport probability |
| `top_k` | 10 | Number of source candidates for E-PPR |
| `sim_beta` | 0.03 | SIS transmission probability |
| `sim_gamma` | 0.01 | SIS recovery probability |
