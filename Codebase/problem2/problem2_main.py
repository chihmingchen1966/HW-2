
import itertools
import time
from typing import Dict, Tuple, List

import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pennylane as qml


# =========================================================
# 0. Basic setup
# =========================================================
seed = 10010022  # replace with the numeric part of your student ID if needed
np.random.seed(seed)

n_nodes = 8
edge_prob = 0.5


# =========================================================
# 1. Generate graph
# =========================================================
def generate_graph(seed: int) -> nx.Graph:
    return nx.gnp_random_graph(n=n_nodes, p=edge_prob, seed=seed)


# =========================================================
# 2. Compute cut value
# =========================================================
def cut_value(G: nx.Graph, bitstring: Tuple[int, ...]) -> int:
    """
    bitstring[i] in {0,1} indicates which partition node i belongs to.
    Count edges whose endpoints are in different partitions.
    """
    cut = 0
    for u, v in G.edges():
        if bitstring[u] != bitstring[v]:
            cut += 1
    return cut


# =========================================================
# 3. Brute-force exact Max-Cut
# =========================================================
def brute_force_maxcut(G: nx.Graph) -> Dict:
    start = time.perf_counter()

    best_cut = -1
    best_partitions = []

    for bits in itertools.product([0, 1], repeat=G.number_of_nodes()):
        val = cut_value(G, bits)

        if val > best_cut:
            best_cut = val
            best_partitions = [bits]
        elif val == best_cut:
            best_partitions.append(bits)

    elapsed = time.perf_counter() - start

    return {
        "best_cut": best_cut,
        "optimal_partitions": best_partitions,
        "time_sec": elapsed,
    }


# =========================================================
# 4. Save graph figure
# =========================================================
def draw_graph(G: nx.Graph, filename: str = "problem2_graph.png") -> str:
    plt.figure(figsize=(6, 6))
    pos = nx.spring_layout(G, seed=seed)
    nx.draw(
        G,
        pos,
        with_labels=True,
        node_size=800,
        font_size=10,
    )
    plt.title("Problem 2 Random Graph")
    plt.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close()
    return filename


# =========================================================
# 5. Build QUBO for Max-Cut
# =========================================================
def build_maxcut_qubo(G: nx.Graph) -> Dict[Tuple[int, int], float]:
    """
    For each edge (i,j), cut contribution is:
        x_i + x_j - 2 x_i x_j

    Since QUBO solves minimization, we minimize:
        - sum_{(i,j) in E} (x_i + x_j - 2 x_i x_j)

    Therefore each edge contributes:
        -x_i - x_j + 2 x_i x_j
    """
    Q: Dict[Tuple[int, int], float] = {}

    for i, j in G.edges():
        Q[(i, i)] = Q.get((i, i), 0.0) - 1.0
        Q[(j, j)] = Q.get((j, j), 0.0) - 1.0

        a, b = sorted((i, j))
        Q[(a, b)] = Q.get((a, b), 0.0) + 2.0

    return Q


# =========================================================
# 6. Run simulated annealing
# =========================================================
def run_simulated_annealing_maxcut(G: nx.Graph, num_reads: int = 1000) -> Dict:
    import dimod
    import neal

    Q = build_maxcut_qubo(G)
    bqm = dimod.BQM.from_qubo(Q)

    start = time.perf_counter()
    sampler = neal.SimulatedAnnealingSampler()
    result = sampler.sample(bqm, num_reads=num_reads, seed=seed)
    elapsed = time.perf_counter() - start

    best_sample = result.first.sample
    best_bits = tuple(int(best_sample[i]) for i in range(G.number_of_nodes()))
    best_cut = cut_value(G, best_bits)

    return {
        "num_reads": num_reads,
        "best_partition": best_bits,
        "best_cut": best_cut,
        "time_sec": elapsed,
    }


# =========================================================
# 7. Approximation ratio
# =========================================================
def approximation_ratio(found_cut: int, optimal_cut: int) -> float:
    return found_cut / optimal_cut if optimal_cut > 0 else 0.0


# =========================================================
# 8. Build PennyLane device
# =========================================================
def build_qaoa_device(n_qubits: int, shots=None):
    if shots is None:
        return qml.device("default.qubit", wires=n_qubits)
    return qml.device("default.qubit", wires=n_qubits, shots=shots)


# =========================================================
# 9. Build cost Hamiltonian for Max-Cut
# =========================================================
def build_maxcut_hamiltonian(G: nx.Graph):
    coeffs = []
    ops = []

    for i, j in G.edges():
        coeffs.append(0.5)
        ops.append(qml.Identity(i) @ qml.Identity(j))
        coeffs.append(-0.5)
        ops.append(qml.PauliZ(i) @ qml.PauliZ(j))

    return qml.Hamiltonian(coeffs, ops)


# =========================================================
# 10. QAOA p=1 energy circuit
# =========================================================
def make_qaoa_p1_energy_circuit(G: nx.Graph):
    n = G.number_of_nodes()
    dev = build_qaoa_device(n)
    edges = list(G.edges())
    H = build_maxcut_hamiltonian(G)

    @qml.qnode(dev)
    def circuit(gamma, beta):
        for i in range(n):
            qml.Hadamard(wires=i)

        for i, j in edges:
            qml.CNOT(wires=[i, j])
            qml.RZ(-gamma, wires=j)
            qml.CNOT(wires=[i, j])

        for i in range(n):
            qml.RX(2 * beta, wires=i)

        return qml.expval(H)

    return circuit


# =========================================================
# 11. Compute p=1 landscape
# =========================================================
def compute_qaoa_p1_landscape(
    G: nx.Graph,
    gamma_points: int = 50,
    beta_points: int = 50
):
    circuit = make_qaoa_p1_energy_circuit(G)

    gammas = np.linspace(0, 2 * np.pi, gamma_points)
    betas = np.linspace(0, np.pi, beta_points)

    landscape = np.zeros((len(gammas), len(betas)))

    start = time.perf_counter()
    for i, g in enumerate(gammas):
        for j, b in enumerate(betas):
            landscape[i, j] = circuit(g, b)
    elapsed = time.perf_counter() - start

    min_idx = np.unravel_index(np.argmin(landscape), landscape.shape)
    best_gamma = gammas[min_idx[0]]
    best_beta = betas[min_idx[1]]
    best_energy = landscape[min_idx]

    return {
        "gammas": gammas,
        "betas": betas,
        "landscape": landscape,
        "best_gamma": best_gamma,
        "best_beta": best_beta,
        "best_energy": best_energy,
        "time_sec": elapsed,
    }


# =========================================================
# 12. Save p=1 heatmap
# =========================================================
def save_qaoa_p1_heatmap(landscape_result: Dict, filename: str = "problem2_qaoa_p1_heatmap.png") -> str:
    gammas = landscape_result["gammas"]
    betas = landscape_result["betas"]
    landscape = landscape_result["landscape"]

    plt.figure(figsize=(7, 5.5))
    plt.imshow(
        landscape.T,
        origin="lower",
        aspect="auto",
        extent=[gammas[0], gammas[-1], betas[0], betas[-1]],
    )
    plt.colorbar(label="Energy")
    plt.xlabel("gamma")
    plt.ylabel("beta")
    plt.title("QAOA p=1 Energy Landscape")
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()
    return filename


# =========================================================
# 13. Make general QAOA expectation circuit
# =========================================================
def make_qaoa_expectation_circuit(G: nx.Graph, p: int):
    n = G.number_of_nodes()
    dev = build_qaoa_device(n)
    edges = list(G.edges())
    H = build_maxcut_hamiltonian(G)

    @qml.qnode(dev)
    def circuit(params):
        gammas = params[:p]
        betas = params[p:]

        for i in range(n):
            qml.Hadamard(wires=i)

        for layer in range(p):
            gamma = gammas[layer]
            beta = betas[layer]

            for i, j in edges:
                qml.CNOT(wires=[i, j])
                qml.RZ(-gamma, wires=j)
                qml.CNOT(wires=[i, j])

            for i in range(n):
                qml.RX(2 * beta, wires=i)

        return qml.expval(H)

    return circuit


# =========================================================
# 14. Make general QAOA sampling circuit
# =========================================================
def make_qaoa_sampling_circuit(G: nx.Graph, p: int, shots: int = 1000):
    n = G.number_of_nodes()
    dev = build_qaoa_device(n, shots=shots)
    edges = list(G.edges())

    @qml.qnode(dev)
    def circuit(params):
        gammas = params[:p]
        betas = params[p:]

        for i in range(n):
            qml.Hadamard(wires=i)

        for layer in range(p):
            gamma = gammas[layer]
            beta = betas[layer]

            for i, j in edges:
                qml.CNOT(wires=[i, j])
                qml.RZ(-gamma, wires=j)
                qml.CNOT(wires=[i, j])

            for i in range(n):
                qml.RX(2 * beta, wires=i)

        return qml.sample()

    return circuit


# =========================================================
# 15. Optimize QAOA for a given depth p
# =========================================================
def optimize_qaoa_depth(
    G: nx.Graph,
    p: int,
    steps: int = 80,
    stepsize: float = 0.1
):
    circuit = make_qaoa_expectation_circuit(G, p)

    init_gammas = np.random.uniform(0, 2 * np.pi, size=p)
    init_betas = np.random.uniform(0, np.pi, size=p)
    params = np.concatenate([init_gammas, init_betas])

    params = qml.numpy.array(params, requires_grad=True)

    opt = qml.AdamOptimizer(stepsize=stepsize)

    start = time.perf_counter()
    energy_history = []

    for _ in range(steps):
        params, energy = opt.step_and_cost(circuit, params)
        energy_history.append(float(energy))

    final_energy = float(circuit(params))
    elapsed = time.perf_counter() - start

    return {
        "p": p,
        "params": np.array(params, dtype=float),
        "final_energy": final_energy,
        "energy_history": energy_history,
        "time_sec": elapsed,
    }


# =========================================================
# 16. Decode sampled bitstrings and evaluate best cut
# =========================================================
def evaluate_qaoa_solution(
    G: nx.Graph,
    params: np.ndarray,
    p: int,
    shots: int = 2000
):
    sample_circuit = make_qaoa_sampling_circuit(G, p, shots=shots)

    start = time.perf_counter()
    samples = sample_circuit(params)
    elapsed = time.perf_counter() - start

    best_cut = -1
    best_partition = None

    for row in samples:
        bits = tuple(int(x) for x in row)
        val = cut_value(G, bits)
        if val > best_cut:
            best_cut = val
            best_partition = bits

    return {
        "best_cut": best_cut,
        "best_partition": best_partition,
        "sampling_time_sec": elapsed,
    }


# =========================================================
# 17. Save energy convergence plot
# =========================================================
def save_qaoa_convergence_plot(all_results: List[Dict], filename: str = "problem2_qaoa_convergence.png") -> str:
    plt.figure(figsize=(7, 5.5))

    for result in all_results:
        p = result["p"]
        hist = result["energy_history"]
        plt.plot(range(1, len(hist) + 1), hist, label=f"p={p}")

    plt.xlabel("Optimization step")
    plt.ylabel("Energy")
    plt.title("QAOA Energy Convergence")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()
    return filename


# =========================================================
# 18. Multi-restart optimization for one QAOA depth
# =========================================================
def optimize_qaoa_with_restarts(
    G: nx.Graph,
    p: int,
    n_restarts: int = 4,
    steps: int = 80,
    stepsize: float = 0.1,
    shots: int = 2000
):
    """
    Run QAOA optimization multiple times with different random initializations.
    Return all runs and the best run judged by best_cut, then final_energy, then total time.
    """
    all_runs = []

    for restart_idx in range(n_restarts):
        print(f"  Restart {restart_idx + 1}/{n_restarts} for p={p} ...")

        opt_result = optimize_qaoa_depth(G, p=p, steps=steps, stepsize=stepsize)
        eval_result = evaluate_qaoa_solution(G, opt_result["params"], p=p, shots=shots)

        run = {
            "restart": restart_idx + 1,
            "p": p,
            "best_cut": eval_result["best_cut"],
            "final_energy": opt_result["final_energy"],
            "opt_time_sec": opt_result["time_sec"],
            "sampling_time_sec": eval_result["sampling_time_sec"],
            "best_partition": str(eval_result["best_partition"]),
            "params": str(np.round(opt_result["params"], 6).tolist()),
            "energy_history": opt_result["energy_history"],
        }
        all_runs.append(run)

    best_run = sorted(
        all_runs,
        key=lambda r: (
            -r["best_cut"],
            r["final_energy"],
            r["opt_time_sec"] + r["sampling_time_sec"]
        )
    )[0]

    return {
        "all_runs": all_runs,
        "best_run": best_run,
    }


# =========================================================
# 19. Main
# =========================================================
def main():
    G = generate_graph(seed)

    print("=" * 60)
    print("Problem 2: Max-Cut with QAOA")
    print("=" * 60)

    print("\n[Graph info]")
    print("Nodes:", G.number_of_nodes())
    print("Edges:", G.number_of_edges())
    print("Edge list:", list(G.edges()))

    graph_png = draw_graph(G)

    exact = brute_force_maxcut(G)

    print("\n[Brute-force exact Max-Cut]")
    print("Best cut value:", exact["best_cut"])
    print("Number of optimal partitions:", len(exact["optimal_partitions"]))
    print("First optimal partition:", exact["optimal_partitions"][0])
    print(f"Time (sec): {exact['time_sec']:.6f}")

    edge_df = pd.DataFrame(list(G.edges()), columns=["u", "v"])
    edge_df.to_csv("problem2_edges.csv", index=False)

    part_rows = []
    for p in exact["optimal_partitions"]:
        part_rows.append({
            "partition": str(p),
            "cut_value": exact["best_cut"],
        })
    pd.DataFrame(part_rows).to_csv("problem2_optimal_partitions.csv", index=False)

    # -----------------------------------------------------
    # Simulated annealing baseline
    # -----------------------------------------------------
    print("\n[Simulated Annealing baseline]")
    sa_num_reads_list = [10, 100, 1000, 10000]
    sa_rows = []

    for nr in sa_num_reads_list:
        row = run_simulated_annealing_maxcut(G, num_reads=nr)
        row["approx_ratio"] = approximation_ratio(row["best_cut"], exact["best_cut"])
        sa_rows.append(row)

        print(
            f"num_reads={nr:>5} | best_cut={row['best_cut']} "
            f"| approx_ratio={row['approx_ratio']:.4f} "
            f"| partition={row['best_partition']} "
            f"| time_sec={row['time_sec']:.6f}"
        )

    sa_df = pd.DataFrame(sa_rows)
    sa_df.to_csv("problem2_sa_results.csv", index=False)

    # -----------------------------------------------------
    # QAOA p=1 landscape
    # -----------------------------------------------------
    print("\n[QAOA p=1 landscape]")
    landscape_result = compute_qaoa_p1_landscape(G, gamma_points=50, beta_points=50)

    print(f"Best gamma:  {landscape_result['best_gamma']:.6f}")
    print(f"Best beta:   {landscape_result['best_beta']:.6f}")
    print(f"Min energy:  {landscape_result['best_energy']:.6f}")
    print(f"Time (sec):  {landscape_result['time_sec']:.6f}")

    heatmap_png = save_qaoa_p1_heatmap(landscape_result)

    rows = []
    gammas = landscape_result["gammas"]
    betas = landscape_result["betas"]
    landscape = landscape_result["landscape"]

    for i, g in enumerate(gammas):
        for j, b in enumerate(betas):
            rows.append({
                "gamma": g,
                "beta": b,
                "energy": landscape[i, j],
            })

    pd.DataFrame(rows).to_csv("problem2_qaoa_p1_landscape.csv", index=False)

    # -----------------------------------------------------
    # QAOA optimization for p = 1,2,3
    # -----------------------------------------------------
    print("\n[QAOA optimization: p = 1,2,3]")
    qaoa_rows = []
    qaoa_results_all = []

    for p in [1, 2, 3]:
        print(f"\nOptimizing QAOA depth p={p} ...")
        opt_result = optimize_qaoa_depth(G, p=p, steps=80, stepsize=0.1)
        eval_result = evaluate_qaoa_solution(G, opt_result["params"], p=p, shots=2000)

        approx = approximation_ratio(eval_result["best_cut"], exact["best_cut"])

        row = {
            "p": p,
            "restart": 1,
            "best_cut": eval_result["best_cut"],
            "approx_ratio": approx,
            "final_energy": opt_result["final_energy"],
            "opt_time_sec": opt_result["time_sec"],
            "sampling_time_sec": eval_result["sampling_time_sec"],
            "best_partition": str(eval_result["best_partition"]),
            "params": str(np.round(opt_result["params"], 6).tolist()),
        }
        qaoa_rows.append(row)

        qaoa_results_all.append({
            "p": p,
            "energy_history": opt_result["energy_history"]
        })

        print(
            f"p={p} | best_cut={row['best_cut']} "
            f"| approx_ratio={row['approx_ratio']:.4f} "
            f"| final_energy={row['final_energy']:.6f} "
            f"| opt_time_sec={row['opt_time_sec']:.6f} "
            f"| sampling_time_sec={row['sampling_time_sec']:.6f}"
        )
        print(f"best_partition={row['best_partition']}")
        print(f"params={row['params']}")

    # -----------------------------------------------------
    # QAOA optimization for p = 4 with multiple restarts
    # -----------------------------------------------------
    print("\n[QAOA optimization: p = 4 with multiple restarts]")
    p4_restart_result = optimize_qaoa_with_restarts(
        G,
        p=4,
        n_restarts=4,
        steps=80,
        stepsize=0.1,
        shots=2000
    )

    p4_rows = []
    for run in p4_restart_result["all_runs"]:
        approx = approximation_ratio(run["best_cut"], exact["best_cut"])

        row = {
            "p": 4,
            "restart": run["restart"],
            "best_cut": run["best_cut"],
            "approx_ratio": approx,
            "final_energy": run["final_energy"],
            "opt_time_sec": run["opt_time_sec"],
            "sampling_time_sec": run["sampling_time_sec"],
            "best_partition": run["best_partition"],
            "params": run["params"],
        }
        p4_rows.append(row)

        print(
            f"p=4 restart={row['restart']} | best_cut={row['best_cut']} "
            f"| approx_ratio={row['approx_ratio']:.4f} "
            f"| final_energy={row['final_energy']:.6f} "
            f"| opt_time_sec={row['opt_time_sec']:.6f} "
            f"| sampling_time_sec={row['sampling_time_sec']:.6f}"
        )
        print(f"best_partition={row['best_partition']}")
        print(f"params={row['params']}")

    best_p4 = p4_restart_result["best_run"]
    qaoa_results_all.append({
        "p": 4,
        "energy_history": best_p4["energy_history"]
    })

    qaoa_rows.extend(p4_rows)

    qaoa_df = pd.DataFrame(qaoa_rows)
    qaoa_df.to_csv("problem2_qaoa_results.csv", index=False)

    convergence_png = save_qaoa_convergence_plot(qaoa_results_all)

    # -----------------------------------------------------
    # Final comparison table
    # -----------------------------------------------------
    best_sa_row = sa_df.sort_values(
        by=["best_cut", "approx_ratio", "time_sec"],
        ascending=[False, False, True]
    ).iloc[0]

    comparison_rows = []

    comparison_rows.append({
        "method": "Brute force",
        "best_cut": exact["best_cut"],
        "approx_ratio": 1.0,
        "time_sec": exact["time_sec"],
    })

    comparison_rows.append({
        "method": f"Simulated Annealing (reads={int(best_sa_row['num_reads'])})",
        "best_cut": int(best_sa_row["best_cut"]),
        "approx_ratio": float(best_sa_row["approx_ratio"]),
        "time_sec": float(best_sa_row["time_sec"]),
    })

    # use best row for each depth
    for p in [1, 2, 3]:
        row = qaoa_df[qaoa_df["p"] == p].iloc[0]
        comparison_rows.append({
            "method": f"QAOA p={int(row['p'])}",
            "best_cut": int(row["best_cut"]),
            "approx_ratio": float(row["approx_ratio"]),
            "time_sec": float(row["opt_time_sec"]) + float(row["sampling_time_sec"]),
        })

    best_p4_row = qaoa_df[qaoa_df["p"] == 4].sort_values(
        by=["best_cut", "approx_ratio", "final_energy"],
        ascending=[False, False, True]
    ).iloc[0]

    comparison_rows.append({
        "method": "QAOA p=4 (best restart)",
        "best_cut": int(best_p4_row["best_cut"]),
        "approx_ratio": float(best_p4_row["approx_ratio"]),
        "time_sec": float(best_p4_row["opt_time_sec"]) + float(best_p4_row["sampling_time_sec"]),
    })

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv("problem2_comparison_table.csv", index=False)

    print("\n[Saved files]")
    print(graph_png)
    print("problem2_edges.csv")
    print("problem2_optimal_partitions.csv")
    print("problem2_sa_results.csv")
    print(heatmap_png)
    print("problem2_qaoa_p1_landscape.csv")
    print("problem2_qaoa_results.csv")
    print(convergence_png)
    print("problem2_comparison_table.csv")


if __name__ == "__main__":
    main()

