
import itertools
import math
import time
import csv
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import dimod
import neal

# =========================================================
# 0. Basic setup
# =========================================================
# Replace with the numeric part of your student ID if needed.
seed = 10010022
np.random.seed(seed)

capacity = 165

# Problem data
values = [23, 31, 29, 44, 53, 38, 63, 85, 89, 82]
weights = [92, 57, 49, 68, 60, 43, 67, 84, 87, 72]

n_items = len(values)
slack_bits = math.ceil(math.log2(capacity))  # 8 for capacity=165
total_vars = n_items + slack_bits


# =========================================================
# 1. Classical brute force
# =========================================================
def brute_force_knapsack(values: List[int], weights: List[int], capacity: int) -> Dict[str, Any]:
    """
    Enumerate all 2^n item selections and return the best feasible solution.
    """
    start = time.perf_counter()

    best_value = -1
    best_weight = None
    best_bitstring = None

    for bits in itertools.product([0, 1], repeat=len(values)):
        total_weight = sum(w * x for w, x in zip(weights, bits))
        total_value = sum(v * x for v, x in zip(values, bits))

        if total_weight <= capacity and total_value > best_value:
            best_value = total_value
            best_weight = total_weight
            best_bitstring = bits

    elapsed = time.perf_counter() - start

    return {
        "bitstring": best_bitstring,
        "weight": best_weight,
        "value": best_value,
        "time_sec": elapsed,
    }


# =========================================================
# 2. Build QUBO using slack variables
# =========================================================
def build_qubo_slack(values: List[int], weights: List[int], capacity: int, lam: float) -> Dict[Tuple[int, int], float]:
    """
    Objective:
        minimize  -sum_i v_i x_i + lam * (sum_i w_i x_i + sum_k 2^k s_k - capacity)^2

    Variables:
        x_0 ... x_{n_items-1}
        s_0 ... s_{slack_bits-1}
    """
    n_items_local = len(values)
    slack_bits_local = math.ceil(math.log2(capacity))
    total_vars_local = n_items_local + slack_bits_local

    Q: Dict[Tuple[int, int], float] = {}

    # Coefficients for unified binary variables
    # z = (x_0,...,x_9,s_0,...,s_7)
    coeffs = list(weights) + [2**k for k in range(slack_bits_local)]

    # Penalty expansion:
    # lam * (sum_j a_j z_j - C)^2
    # = lam * [sum_j a_j^2 z_j + 2*sum_{i<j} a_i a_j z_i z_j - 2C*sum_j a_j z_j + C^2]
    # and z_j^2 = z_j for binary variables

    for j in range(total_vars_local):
        a_j = coeffs[j]
        Q[(j, j)] = Q.get((j, j), 0.0) + lam * (a_j * a_j - 2 * capacity * a_j)

    for i in range(total_vars_local):
        for j in range(i + 1, total_vars_local):
            a_i = coeffs[i]
            a_j = coeffs[j]
            Q[(i, j)] = Q.get((i, j), 0.0) + 2 * lam * a_i * a_j

    # Add objective term -v_i x_i to diagonals of item variables
    for i in range(n_items_local):
        Q[(i, i)] = Q.get((i, i), 0.0) - values[i]

    return Q


# =========================================================
# 3. Decode solution
# =========================================================
def decode_sample(sample: Dict[int, int], n_items: int, slack_bits: int) -> Dict[str, Any]:
    item_bits = tuple(int(sample[i]) for i in range(n_items))
    slack_vals = tuple(int(sample[n_items + k]) for k in range(slack_bits))
    slack_value = sum((2**k) * slack_vals[k] for k in range(slack_bits))

    total_weight = sum(weights[i] * item_bits[i] for i in range(n_items))
    total_value = sum(values[i] * item_bits[i] for i in range(n_items))
    feasible = total_weight <= capacity
    exact_constraint_match = (total_weight + slack_value == capacity)

    return {
        "item_bits": item_bits,
        "slack_bits": slack_vals,
        "slack_value": slack_value,
        "weight": total_weight,
        "value": total_value,
        "feasible": feasible,
        "exact_constraint_match": exact_constraint_match,
    }


# =========================================================
# 4. ExactSolver experiment
# =========================================================
def run_exact_solver(lam: float) -> Dict[str, Any]:
    Q = build_qubo_slack(values, weights, capacity, lam)
    bqm = dimod.BQM.from_qubo(Q)

    start = time.perf_counter()
    exact_sampler = dimod.ExactSolver()
    result = exact_sampler.sample(bqm)
    elapsed = time.perf_counter() - start

    best_sample = result.first.sample
    best_energy = result.first.energy
    decoded = decode_sample(best_sample, n_items, slack_bits)

    return {
        "lambda": lam,
        "energy": best_energy,
        "time_sec": elapsed,
        **decoded,
    }


# =========================================================
# 5. Simulated annealing experiment
# =========================================================
def run_simulated_annealing(lam: float, num_reads: int, optimal_item_bits: Tuple[int, ...]) -> Dict[str, Any]:
    Q = build_qubo_slack(values, weights, capacity, lam)
    bqm = dimod.BQM.from_qubo(Q)

    start = time.perf_counter()
    sa_sampler = neal.SimulatedAnnealingSampler()
    result = sa_sampler.sample(bqm, num_reads=num_reads, seed=seed)
    elapsed = time.perf_counter() - start

    best_sample = result.first.sample
    best_energy = result.first.energy
    decoded_best = decode_sample(best_sample, n_items, slack_bits)

    success_count = 0
    total_count = 0

    for rec in result.data(fields=["sample", "energy", "num_occurrences"]):
        sample = rec.sample
        occ = rec.num_occurrences
        item_bits = tuple(int(sample[i]) for i in range(n_items))
        if item_bits == optimal_item_bits:
            success_count += occ
        total_count += occ

    success_prob = success_count / total_count if total_count > 0 else 0.0

    return {
        "lambda": lam,
        "num_reads": num_reads,
        "energy": best_energy,
        "time_sec": elapsed,
        "success_prob": success_prob,
        **decoded_best,
    }


# =========================================================
# 6. Helpers for saving summary without extra dependencies
# =========================================================
def dataframe_to_plain_markdown(df: pd.DataFrame) -> str:
    """
    Convert a DataFrame to a simple markdown table without requiring tabulate.
    """
    headers = [str(c) for c in df.columns]
    rows = [[str(x) for x in row] for row in df.to_numpy().tolist()]

    def esc(cell: str) -> str:
        return cell.replace("\n", " ").replace("|", "\\|")

    header_line = "| " + " | ".join(esc(h) for h in headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    row_lines = [
        "| " + " | ".join(esc(cell) for cell in row) + " |"
        for row in rows
    ]

    return "\n".join([header_line, sep_line] + row_lines)


def write_runtime_csv(classical: Dict[str, Any], best_exact: pd.Series, best_sa: pd.Series, filename: str) -> str:
    """
    Save the three computation times required by the rubric into a compact CSV.
    """
    rows = [
        {
            "method": "Classical brute force",
            "time_sec": classical["time_sec"],
        },
        {
            "method": f"Exact QUBO (lambda={best_exact['lambda']})",
            "time_sec": float(best_exact["time_sec"]),
        },
        {
            "method": f"Simulated Annealing (lambda={best_sa['lambda']}, reads={int(best_sa['num_reads'])})",
            "time_sec": float(best_sa["time_sec"]),
        },
    ]

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "time_sec"])
        writer.writeheader()
        writer.writerows(rows)

    return filename


def save_report_artifacts(
    classical: Dict[str, Any],
    exact_df: pd.DataFrame,
    sa_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    exact_csv_name: str = "problem1_exact_results.csv",
    sa_csv_name: str = "problem1_sa_results.csv",
    comparison_csv_name: str = "problem1_comparison_table.csv",
    runtime_csv_name: str = "problem1_runtime_summary.csv",
    summary_md_name: str = "problem1_summary.md",
) -> Tuple[str, str, str, str, str]:
    exact_df.to_csv(exact_csv_name, index=False)
    sa_df.to_csv(sa_csv_name, index=False)
    comparison_df.to_csv(comparison_csv_name, index=False)

    best_exact = exact_df.sort_values(
        by=["is_optimal_vs_classical", "feasible", "value", "time_sec"],
        ascending=[False, False, False, True],
    ).iloc[0]

    best_sa = sa_df.sort_values(
        by=["value", "feasible", "success_prob", "time_sec"],
        ascending=[False, False, False, True],
    ).iloc[0]

    runtime_csv = write_runtime_csv(classical, best_exact, best_sa, runtime_csv_name)

    with open(summary_md_name, "w", encoding="utf-8") as f:
        f.write("# HW2 Problem 1 Summary\n\n")

        f.write("## Classical optimum\n")
        f.write(f"- Seed: {seed}\n")
        f.write(f"- Capacity: {capacity}\n")
        f.write(f"- Item bits: {classical['bitstring']}\n")
        f.write(f"- Total weight: {classical['weight']}\n")
        f.write(f"- Total value: {classical['value']}\n")
        f.write(f"- Computation time (sec): {classical['time_sec']:.6f}\n\n")

        f.write("## ExactSolver results\n")
        f.write(dataframe_to_plain_markdown(exact_df))
        f.write("\n\n")

        f.write("## Simulated annealing results\n")
        f.write(dataframe_to_plain_markdown(sa_df))
        f.write("\n\n")

        f.write("## Comparison table\n")
        f.write(dataframe_to_plain_markdown(comparison_df))
        f.write("\n\n")

        f.write("## Runtime summary\n")
        runtime_df = pd.read_csv(runtime_csv)
        f.write(dataframe_to_plain_markdown(runtime_df))
        f.write("\n")

    return exact_csv_name, sa_csv_name, comparison_csv_name, runtime_csv, summary_md_name


# =========================================================
# 7. Main workflow
# =========================================================
def main() -> None:
    print("=" * 60)
    print("Problem 1: Knapsack -> Classical + QUBO + ExactSolver + SA")
    print("=" * 60)

    # Step A: classical optimum
    classical = brute_force_knapsack(values, weights, capacity)
    print("\n[Classical optimum]")
    print("item bits :", classical["bitstring"])
    print("weight    :", classical["weight"])
    print("value     :", classical["value"])
    print(f"time_sec  : {classical['time_sec']:.6f}")

    # Step B: ExactSolver for multiple lambdas
    lambda_list = [0.5, 1.0, 2.0, 4.5, 6.0, 10.0]
    exact_rows = []

    print("\n[ExactSolver results]")
    for lam in lambda_list:
        row = run_exact_solver(lam)
        row["is_optimal_vs_classical"] = (row["item_bits"] == classical["bitstring"])
        exact_rows.append(row)
        print(
            f"lambda={lam:>4} | bits={row['item_bits']} | weight={row['weight']} "
            f"| value={row['value']} | feasible={row['feasible']} "
            f"| exact_eq={row['exact_constraint_match']} "
            f"| optimal={row['is_optimal_vs_classical']} "
            f"| time_sec={row['time_sec']:.6f}"
        )

    exact_df = pd.DataFrame(exact_rows)

    good_exact = exact_df[
        (exact_df["feasible"] == True) &
        (exact_df["is_optimal_vs_classical"] == True) &
        (exact_df["exact_constraint_match"] == True)
    ]
    if len(good_exact) == 0:
        raise RuntimeError("No lambda produced a feasible optimal exact solution. Try larger lambdas.")

    # Pick the smallest lambda that already gives feasible + optimal + exact equality
    chosen_lambda = float(good_exact.sort_values(by="lambda", ascending=True).iloc[0]["lambda"])
    optimal_item_bits = classical["bitstring"]

    # Step C: SA for multiple num_reads
    num_reads_list = [10, 100, 1000, 10000]
    sa_rows = []

    print(f"\n[Simulated Annealing results] using lambda={chosen_lambda}")
    for nr in num_reads_list:
        row = run_simulated_annealing(chosen_lambda, nr, optimal_item_bits)
        sa_rows.append(row)
        print(
            f"num_reads={nr:>5} | bits={row['item_bits']} | weight={row['weight']} "
            f"| value={row['value']} | feasible={row['feasible']} "
            f"| exact_eq={row['exact_constraint_match']} "
            f"| success_prob={row['success_prob']:.4f} "
            f"| time_sec={row['time_sec']:.6f}"
        )

    sa_df = pd.DataFrame(sa_rows)

    # Step D: comparison table
    best_exact = exact_df.sort_values(
        by=["is_optimal_vs_classical", "feasible", "value", "time_sec"],
        ascending=[False, False, False, True],
    ).iloc[0]

    best_sa = sa_df.sort_values(
        by=["value", "feasible", "success_prob", "time_sec"],
        ascending=[False, False, False, True],
    ).iloc[0]

    comparison_rows = [
        {
            "method": "Classical brute force",
            "best_value_found": classical["value"],
            "total_weight": classical["weight"],
            "feasible": True,
            "computation_time_sec": classical["time_sec"],
            "remark": "Exact optimum by full enumeration",
        },
        {
            "method": f"Exact QUBO (lambda={best_exact['lambda']})",
            "best_value_found": int(best_exact["value"]),
            "total_weight": int(best_exact["weight"]),
            "feasible": bool(best_exact["feasible"]),
            "computation_time_sec": float(best_exact["time_sec"]),
            "remark": "Matches classical optimum",
        },
        {
            "method": f"Simulated Annealing (lambda={best_sa['lambda']}, reads={int(best_sa['num_reads'])})",
            "best_value_found": int(best_sa["value"]),
            "total_weight": int(best_sa["weight"]),
            "feasible": bool(best_sa["feasible"]),
            "computation_time_sec": float(best_sa["time_sec"]),
            "remark": "Needs more reads to reliably hit optimum",
        },
    ]

    comparison_df = pd.DataFrame(comparison_rows)

    exact_csv, sa_csv, comparison_csv, runtime_csv, summary_md = save_report_artifacts(
        classical=classical,
        exact_df=exact_df,
        sa_df=sa_df,
        comparison_df=comparison_df,
    )

    print("\n[Saved files]")
    print(exact_csv)
    print(sa_csv)
    print(comparison_csv)
    print(runtime_csv)
    print(summary_md)


if __name__ == "__main__":
    main()

