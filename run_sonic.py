"""sonic experiment runner.
runs the full pipeline: dataset loading, deeptrace training, sonic immunization,
baseline comparisons, and evaluation metrics w/ ablation over beta_w.
"""

import argparse
import json
import time
import numpy as np
import networkx as nx
from pathlib import Path
from typing import Dict, List, Set, Tuple

from sonic.sonic import SONIC
from sonic.dino import DINO
from sonic.deeptrace import DeepTrace
from sonic.ppr import compute_source_risk
from sonic.epidemic import SISSimulator
from sonic.metrics import EvaluationMetrics
from sonic.graph_utils import spectral_radius, find_kscc
from sonic.datasets import load_dataset


# ── baselines ──

def degree_baseline(G: nx.DiGraph, k: int) -> List:
    """baseline: remove top-k nodes by total degree."""
    deg = {v: G.in_degree(v) + G.out_degree(v) for v in G.nodes()}
    ranked = sorted(deg.items(), key=lambda x: x[1], reverse=True)
    return [n for n, _ in ranked[:k]]


def katz_baseline(G: nx.DiGraph, k: int, alpha: float = 0.005) -> List:
    """baseline: remove top-k by katz centrality."""
    try:
        katz = nx.katz_centrality(G, alpha=alpha, max_iter=1000, tol=1e-6)
    except nx.PowerIterationFailedConvergence:
        # fallback w/ smaller alpha
        try:
            katz = nx.katz_centrality(G, alpha=alpha/10, max_iter=2000)
        except Exception:
            return degree_baseline(G, k)
    ranked = sorted(katz.items(), key=lambda x: x[1], reverse=True)
    return [n for n, _ in ranked[:k]]


def pagerank_baseline(G: nx.DiGraph, k: int) -> List:
    """baseline: remove top-k by pagerank."""
    pr = nx.pagerank(G, alpha=0.85, max_iter=200)
    ranked = sorted(pr.items(), key=lambda x: x[1], reverse=True)
    return [n for n, _ in ranked[:k]]


# ── experiment runner ──

def run_single_experiment(
    G: nx.DiGraph,
    dataset_name: str,
    budget_k: int,
    beta_w: float = 0.5,
    n_sim_trials: int = 20,
    sim_beta: float = 0.03,
    sim_gamma: float = 0.01,
    sim_max_time: int = 200,
    train_deeptrace: bool = True,
    device: str = 'cpu',
) -> Dict:
    """run one full experiment config: sonic + all baselines."""

    alpha_w = 1.0 - beta_w
    print(f"\n{'='*60}")
    print(f"dataset={dataset_name} | k={budget_k} | "
          f"alpha_w={alpha_w:.2f} | beta_w={beta_w:.2f}")
    print(f"|V|={G.number_of_nodes()} | |E|={G.number_of_edges()}")
    print(f"{'='*60}")

    rho_orig = spectral_radius(G)
    print(f"original spectral radius: {rho_orig:.4f}")

    # generate observed infection subgraph
    sim = SISSimulator(G, beta=sim_beta, gamma=sim_gamma, seed=42)
    source_node = list(G.nodes())[0]
    infected = sim.seed_and_spread(source_node, steps=8)
    print(f"simulated epidemic: source={source_node}, |infected|={len(infected)}")

    results = {'dataset': dataset_name, 'k': budget_k,
               'alpha_w': alpha_w, 'beta_w': beta_w,
               'n_nodes': G.number_of_nodes(),
               'n_edges': G.number_of_edges(),
               'rho_original': rho_orig,
               'source': source_node}

    metrics = EvaluationMetrics()

    # ── sonic ──
    print("\n[sonic] running...")
    t0 = time.time()
    sonic = SONIC(G, alpha_w=alpha_w, beta_w=beta_w, device=device)

    if train_deeptrace:
        print("  training deeptrace on synthetic epidemics...")
        sonic.train_deeptrace(num_epidemics=50, epochs=20, beta=sim_beta)

    removed_sonic, posterior, src_risk = sonic.immunize(infected, budget_k)
    sonic_time = time.time() - t0
    print(f"  removed {len(removed_sonic)} nodes in {sonic_time:.2f}s")

    # eval sonic
    dr_sonic = metrics.spectral_radius_decrease(G, set(removed_sonic))
    print(f"  delta_rho = {dr_sonic:.4f}")

    # sis sim w/ sonic immunization
    sim_sonic = SISSimulator(G, beta=sim_beta, gamma=sim_gamma, seed=123)
    trajs_sonic = sim_sonic.run_multiple(
        immunized=set(removed_sonic), n_trials=n_sim_trials,
        max_time=sim_max_time,
    )
    avg_sonic = metrics.avg_trajectory(trajs_sonic)
    it_sonic = np.mean([metrics.total_infected_at_T(t, sim_max_time)
                        for t in trajs_sonic])
    tc_sonic_vals = [metrics.time_to_containment(t, G.number_of_nodes())
                     for t in trajs_sonic]
    tc_sonic = np.mean([v for v in tc_sonic_vals if v is not None]) if any(
        v is not None for v in tc_sonic_vals) else None

    # source detection metrics
    src_acc = metrics.source_detection_accuracy(posterior, source_node)

    results['sonic'] = {
        'delta_rho': dr_sonic, 'I_T': float(it_sonic),
        'T_contain': tc_sonic, 'time_s': sonic_time,
        'source_acc': src_acc, 'removed': removed_sonic[:10],
    }

    # ── dino baseline ──
    print("\n[dino] running...")
    t0 = time.time()
    dino = DINO(G)
    removed_dino = dino.immunize(budget_k)
    dino_time = time.time() - t0
    dr_dino = metrics.spectral_radius_decrease(G, set(removed_dino))
    print(f"  delta_rho = {dr_dino:.4f} ({dino_time:.2f}s)")

    sim_dino = SISSimulator(G, beta=sim_beta, gamma=sim_gamma, seed=123)
    trajs_dino = sim_dino.run_multiple(
        immunized=set(removed_dino), n_trials=n_sim_trials,
        max_time=sim_max_time,
    )
    it_dino = np.mean([metrics.total_infected_at_T(t, sim_max_time)
                       for t in trajs_dino])
    tc_dino_vals = [metrics.time_to_containment(t, G.number_of_nodes())
                    for t in trajs_dino]
    tc_dino = np.mean([v for v in tc_dino_vals if v is not None]) if any(
        v is not None for v in tc_dino_vals) else None

    results['dino'] = {
        'delta_rho': dr_dino, 'I_T': float(it_dino),
        'T_contain': tc_dino, 'time_s': dino_time,
    }

    # ── degree baseline ──
    print("\n[degree] running...")
    removed_deg = degree_baseline(G, budget_k)
    dr_deg = metrics.spectral_radius_decrease(G, set(removed_deg))
    print(f"  delta_rho = {dr_deg:.4f}")

    sim_deg = SISSimulator(G, beta=sim_beta, gamma=sim_gamma, seed=123)
    trajs_deg = sim_deg.run_multiple(
        immunized=set(removed_deg), n_trials=n_sim_trials,
        max_time=sim_max_time,
    )
    it_deg = np.mean([metrics.total_infected_at_T(t, sim_max_time)
                      for t in trajs_deg])

    results['degree'] = {'delta_rho': dr_deg, 'I_T': float(it_deg)}

    # ── katz baseline ──
    print("\n[katz] running...")
    removed_katz = katz_baseline(G, budget_k)
    dr_katz = metrics.spectral_radius_decrease(G, set(removed_katz))
    print(f"  delta_rho = {dr_katz:.4f}")

    results['katz'] = {'delta_rho': dr_katz}

    # ── pagerank baseline ──
    print("\n[pagerank] running...")
    removed_pr = pagerank_baseline(G, budget_k)
    dr_pr = metrics.spectral_radius_decrease(G, set(removed_pr))
    print(f"  delta_rho = {dr_pr:.4f}")

    results['pagerank'] = {'delta_rho': dr_pr}

    # ── summary ──
    print(f"\n{'-'*60}")
    print(f"{'method':<15} {'d_rho':>10} {'I_T':>10}")
    print(f"{'-'*60}")
    for method in ['sonic', 'dino', 'degree', 'katz', 'pagerank']:
        dr = results[method]['delta_rho']
        it = results[method].get('I_T', 'n/a')
        it_str = f"{it:.1f}" if isinstance(it, float) else str(it)
        print(f"{method:<15} {dr:>10.4f} {it_str:>10}")
    print(f"{'-'*60}")

    if dr_dino > 0:
        improvement = (dr_sonic - dr_dino) / dr_dino * 100
        print(f"sonic improvement over dino: {improvement:+.2f}%")

    return results


def run_beta_ablation(
    G: nx.DiGraph, dataset_name: str, budget_k: int,
    beta_values: List[float] = None, **kwargs,
) -> List[Dict]:
    """sweep beta_w from 0 to 1 to isolate source component effect."""
    if beta_values is None:
        beta_values = [round(x * 0.1, 1) for x in range(11)]

    all_results = []
    for bw in beta_values:
        res = run_single_experiment(
            G, dataset_name, budget_k, beta_w=bw, **kwargs,
        )
        all_results.append(res)

    # summary table
    print(f"\n{'='*60}")
    print(f"beta_w ablation summary ({dataset_name}, k={budget_k})")
    print(f"{'='*60}")
    print(f"{'beta_w':>8} {'sonic_drho':>12} {'dino_drho':>12} {'improvement':>12}")
    for res in all_results:
        bw = res['beta_w']
        ds = res['sonic']['delta_rho']
        dd = res['dino']['delta_rho']
        imp = (ds - dd) / dd * 100 if dd > 0 else 0
        print(f"{bw:>8.1f} {ds:>12.4f} {dd:>12.4f} {imp:>11.2f}%")

    return all_results


# ── plotting ──

def plot_results(all_results: List[Dict], output_dir: str = "results"):
    """generate plots: delta_rho vs beta_w, infection trajectories."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib not available, skipping plots")
        return

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # plot 1: delta_rho vs beta_w
    betas = [r['beta_w'] for r in all_results]
    sonic_dr = [r['sonic']['delta_rho'] for r in all_results]
    dino_dr = [r['dino']['delta_rho'] for r in all_results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(betas, sonic_dr, 'o-', label='SONIC', linewidth=2, markersize=6)
    ax.axhline(y=dino_dr[0], color='r', linestyle='--', label='DINO')
    ax.set_xlabel(r'$\beta_w$ (source weight)')
    ax.set_ylabel(r'$\Delta\rho$ (spectral radius decrease)')
    ax.set_title(f"SONIC ablation: {all_results[0]['dataset']} (k={all_results[0]['k']})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fname = out / f"ablation_{all_results[0]['dataset']}_k{all_results[0]['k']}.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"[plot] saved: {fname}")

    # plot 2: method comparison bar chart
    if len(all_results) > 0:
        best = max(all_results, key=lambda r: r['sonic']['delta_rho'])
        methods = ['sonic', 'dino', 'degree', 'katz', 'pagerank']
        vals = [best[m]['delta_rho'] for m in methods]
        colors = ['#2196F3', '#F44336', '#4CAF50', '#FF9800', '#9C27B0']

        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(methods, vals, color=colors, edgecolor='black', linewidth=0.5)
        ax.set_ylabel(r'$\Delta\rho$')
        ax.set_title(f"Method Comparison: {best['dataset']} "
                     f"(k={best['k']}, β_w={best['beta_w']})")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)
        plt.tight_layout()
        fname = out / f"comparison_{best['dataset']}_k{best['k']}.png"
        plt.savefig(fname, dpi=150)
        plt.close()
        print(f"[plot] saved: {fname}")


# ── main ──

def main():
    parser = argparse.ArgumentParser(description='SONIC experiment runner')
    parser.add_argument('--dataset', type=str, default='synthetic_powerlaw',
                        choices=['hiv', 'higgs', 'pheme', 'reddit',
                                 'synthetic_powerlaw', 'synthetic_sbm'],
                        help='dataset to use')
    parser.add_argument('--data-path', type=str, default=None,
                        help='path to dataset file')
    parser.add_argument('--budget', type=int, nargs='+', default=[50],
                        help='immunization budget(s) k')
    parser.add_argument('--beta-w', type=float, default=None,
                        help='source weight (None = run ablation)')
    parser.add_argument('--n-trials', type=int, default=20,
                        help='num sis simulation trials')
    parser.add_argument('--sim-beta', type=float, default=0.03,
                        help='sis transmission prob')
    parser.add_argument('--sim-gamma', type=float, default=0.01,
                        help='sis recovery prob')
    parser.add_argument('--no-train', action='store_true',
                        help='skip deeptrace training (use heuristic)')
    parser.add_argument('--device', type=str, default='cpu',
                        help='torch device')
    parser.add_argument('--output', type=str, default='results',
                        help='output directory')
    args = parser.parse_args()

    # load dataset
    print(f"loading dataset: {args.dataset}")
    G = load_dataset(args.dataset, args.data_path)
    print(f"loaded: |V|={G.number_of_nodes()}, |E|={G.number_of_edges()}")

    all_results = []

    for k in args.budget:
        if args.beta_w is not None:
            # single run
            res = run_single_experiment(
                G, args.dataset, k, beta_w=args.beta_w,
                n_sim_trials=args.n_trials, sim_beta=args.sim_beta,
                sim_gamma=args.sim_gamma,
                train_deeptrace=not args.no_train,
                device=args.device,
            )
            all_results.append(res)
        else:
            # full ablation sweep
            res_list = run_beta_ablation(
                G, args.dataset, k,
                n_sim_trials=args.n_trials, sim_beta=args.sim_beta,
                sim_gamma=args.sim_gamma,
                train_deeptrace=not args.no_train,
                device=args.device,
            )
            all_results.extend(res_list)

    # save results
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_file = out_dir / f"results_{args.dataset}.json"

    # convert non-serializable types
    def make_serializable(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    serializable = json.loads(
        json.dumps(all_results, default=make_serializable)
    )
    with open(results_file, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"\n[saved] results to {results_file}")

    # generate plots
    plot_results(all_results, args.output)


if __name__ == '__main__':
    main()
