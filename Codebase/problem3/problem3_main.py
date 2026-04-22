from __future__ import annotations

import argparse
import csv
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import pennylane as qml
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "This script requires PennyLane. Install it with: pip install pennylane"
    ) from exc


# ============================================================
# Shared utilities
# ============================================================

ArrayLike = Sequence[int] | np.ndarray


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)



def to_spin_array(bits_or_spins: ArrayLike) -> np.ndarray:
    arr = np.asarray(bits_or_spins, dtype=int)
    uniq = set(np.unique(arr).tolist())
    if uniq.issubset({0, 1}):
        return 1 - 2 * arr
    if uniq.issubset({-1, 1}):
        return arr.copy()
    raise ValueError("Input must use either bits {0,1} or spins {-1,+1}.")



def spins_to_bits(spins: ArrayLike) -> np.ndarray:
    s = to_spin_array(spins)
    return ((1 - s) // 2).astype(int)



def bits_to_spins(bits: ArrayLike) -> np.ndarray:
    return to_spin_array(bits)



def autocorrelations(spins: ArrayLike) -> np.ndarray:
    s = to_spin_array(spins)
    n = len(s)
    out = np.empty(n - 1, dtype=int)
    for k in range(1, n):
        out[k - 1] = int(np.dot(s[: n - k], s[k:]))
    return out



def labs_energy(spins: ArrayLike) -> int:
    c = autocorrelations(spins)
    return int(np.dot(c, c))



def merit_factor(spins: ArrayLike) -> float:
    e = labs_energy(spins)
    n = len(spins)
    return (n * n) / (2.0 * e)



def merit_ratio(spins: ArrayLike, optimum_energy: int = 26) -> float:
    f_star = (len(spins) ** 2) / (2.0 * optimum_energy)
    return merit_factor(spins) / f_star



def format_spin_string(spins: ArrayLike) -> str:
    s = to_spin_array(spins)
    return "".join("+" if x == 1 else "-" for x in s)



def verify_barker_n11() -> Dict[str, float | int | str]:
    # Barker length-11 sequence from the assignment: +++---+--+-
    seq = np.array([1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1], dtype=int)
    e = labs_energy(seq)
    f = merit_factor(seq)
    return {
        "sequence": format_spin_string(seq),
        "energy": e,
        "merit_factor": f,
    }


@dataclass
class SearchResult:
    spins: np.ndarray
    energy: int
    merit_factor: float
    merit_ratio: float
    steps: int
    source: str



def tabu_search(
    init_spins: ArrayLike,
    tabu_tenure: int = 7,
    max_steps: int = 250,
    aspiration: bool = True,
    intensify_every: int = 25,
    two_flip_kicks: int = 0,
    rng: Optional[np.random.Generator] = None,
) -> SearchResult:
    rng = rng or np.random.default_rng()
    cur = to_spin_array(init_spins)
    n = len(cur)
    cur_e = labs_energy(cur)
    best = cur.copy()
    best_e = cur_e
    tabu_until = np.zeros(n, dtype=int)

    step = 0
    for step in range(1, max_steps + 1):
        chosen_idx = None
        chosen_spins = None
        chosen_e = math.inf

        for i in range(n):
            cand = cur.copy()
            cand[i] *= -1
            e = labs_energy(cand)
            is_tabu = tabu_until[i] > step
            allowed = (not is_tabu) or (aspiration and e < best_e)
            if allowed and e < chosen_e:
                chosen_e = e
                chosen_idx = i
                chosen_spins = cand

        if chosen_spins is None:
            break

        cur = chosen_spins
        cur_e = int(chosen_e)
        tabu_until[chosen_idx] = step + tabu_tenure

        if cur_e < best_e:
            best = cur.copy()
            best_e = cur_e

        if intensify_every > 0 and step % intensify_every == 0:
            cur = best.copy()
            cur_e = best_e

        if two_flip_kicks > 0 and step % max(10, intensify_every) == 0:
            for _ in range(two_flip_kicks):
                i, j = rng.choice(n, size=2, replace=False)
                cur[i] *= -1
                cur[j] *= -1
            cur_e = labs_energy(cur)
            if cur_e < best_e:
                best = cur.copy()
                best_e = cur_e

        if best_e == 26:
            break

    return SearchResult(
        spins=best,
        energy=best_e,
        merit_factor=(len(best) ** 2) / (2.0 * best_e),
        merit_ratio=merit_ratio(best),
        steps=step,
        source="tabu_search",
    )



def refine_population_with_tabu(
    population_spins: Sequence[ArrayLike],
    top_k: int = 8,
    tabu_tenure: int = 7,
    tabu_steps: int = 250,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[SearchResult, List[SearchResult]]:
    scored = []
    for s in population_spins:
        arr = to_spin_array(s)
        scored.append((labs_energy(arr), arr))
    scored.sort(key=lambda x: x[0])
    chosen = [sp for _, sp in scored[: max(1, min(top_k, len(scored)))] ]

    refined: List[SearchResult] = []
    best_res: Optional[SearchResult] = None
    for s in chosen:
        res = tabu_search(
            s,
            tabu_tenure=tabu_tenure,
            max_steps=tabu_steps,
            rng=rng,
        )
        refined.append(res)
        if best_res is None or res.energy < best_res.energy:
            best_res = res

    assert best_res is not None
    return best_res, refined



def save_outputs(summary: dict, history: list[dict], out_dir: Path, prefix: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    if history:
        csv_path = out_dir / f"{prefix}_history.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    txt_path = out_dir / f"{prefix}_summary.txt"
    with txt_path.open("w", encoding="utf-8") as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")


# ============================================================
# Strategy A: Hybrid quantum-seeded Tabu Search
# ============================================================


def make_hybrid_sampler(n_qubits: int, n_layers: int, shots: int):
    dev = qml.device("default.qubit", wires=n_qubits, shots=shots)

    @qml.qnode(dev)
    def circuit(params: np.ndarray):
        params = params.reshape(n_layers, n_qubits)
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RY(params[layer, i], wires=i)
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[n_qubits - 1, 0])
        return qml.sample(wires=range(n_qubits))

    return circuit



def bits_to_angles(bits: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    probs_one = np.clip(bits.mean(axis=0), eps, 1 - eps)
    return 2.0 * np.arcsin(np.sqrt(probs_one))



def run_hybrid_qts(args: argparse.Namespace) -> Tuple[dict, list[dict]]:
    set_global_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    sampler = make_hybrid_sampler(args.N, args.layers, args.shots_per_iter)
    params = rng.uniform(low=0.1, high=np.pi - 0.1, size=(args.layers, args.N))

    neval = 0
    history: list[dict] = []
    global_best = None
    global_best_e = math.inf
    start = time.time()

    for it in range(1, args.max_iters + 1):
        if neval + args.shots_per_iter > args.max_neval:
            break

        samples = np.asarray(sampler(params), dtype=int)
        if samples.ndim == 1:
            samples = samples.reshape(1, -1)
        neval += len(samples)
        sample_spins = [bits_to_spins(b) for b in samples]

        best_res, _ = refine_population_with_tabu(
            sample_spins,
            top_k=args.top_k,
            tabu_tenure=args.tabu_tenure,
            tabu_steps=args.tabu_steps,
            rng=rng,
        )

        raw_scored = [(labs_energy(s), s) for s in sample_spins]
        raw_scored.sort(key=lambda x: x[0])
        elite_bits = np.asarray(
            [spins_to_bits(s) for _, s in raw_scored[: args.elite_k]], dtype=int
        )
        target_angles = bits_to_angles(elite_bits)
        params[0] = (1.0 - args.lr) * params[0] + args.lr * target_angles
        if args.layers > 1:
            params[1:] += rng.normal(scale=args.noise_std, size=params[1:].shape)
        params = np.clip(params, 1e-3, np.pi - 1e-3)

        if best_res.energy < global_best_e:
            global_best_e = best_res.energy
            global_best = best_res.spins.copy()

        row = {
            "iteration": it,
            "neval": neval,
            "best_sample_energy": int(raw_scored[0][0]),
            "best_refined_energy": int(best_res.energy),
            "best_refined_merit": float(best_res.merit_factor),
            "best_refined_ratio": float(best_res.merit_ratio),
            "global_best_energy": int(global_best_e),
            "global_best_merit": float(merit_factor(global_best)),
            "global_best_ratio": float(merit_ratio(global_best)),
        }
        history.append(row)
        print(
            f"[Iter {it:03d}] neval={neval:4d} | best_sample_E={row['best_sample_energy']:3d} "
            f"| best_refined_E={row['best_refined_energy']:3d} | global_best_E={global_best_e:3d} "
            f"| global_best_r={row['global_best_ratio']:.3f}"
        )

        if global_best_e == 26:
            break

    elapsed = time.time() - start
    summary = {
        "strategy": "Hybrid quantum-seeded Tabu Search",
        "N": args.N,
        "seed": args.seed,
        "best_sequence": format_spin_string(global_best),
        "best_energy": int(global_best_e),
        "best_merit_factor": float(merit_factor(global_best)),
        "best_ratio": float(merit_ratio(global_best)),
        "neval": int(neval),
        "time_sec": elapsed,
        "reached_target": bool(global_best_e == 26 and neval <= args.max_neval),
    }
    return summary, history


# ============================================================
# Strategy B: VQE-guided sampler with SPSA + Tabu intensification
# ============================================================


def make_vqe_sampler(n_qubits: int, n_layers: int, shots: int):
    dev = qml.device("default.qubit", wires=n_qubits, shots=shots)

    @qml.qnode(dev)
    def circuit(params: np.ndarray):
        params = params.reshape(n_layers, n_qubits, 2)
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RY(params[layer, i, 0], wires=i)
                qml.RZ(params[layer, i, 1], wires=i)
            for i in range(0, n_qubits - 1, 2):
                qml.CNOT(wires=[i, i + 1])
            for i in range(1, n_qubits - 1, 2):
                qml.CNOT(wires=[i, i + 1])
        return qml.sample(wires=range(n_qubits))

    return circuit



def sample_objective(samples_bits: np.ndarray) -> Tuple[float, list[np.ndarray], list[int]]:
    if samples_bits.ndim == 1:
        samples_bits = samples_bits.reshape(1, -1)
    spins_list = [bits_to_spins(b) for b in samples_bits]
    energies = [labs_energy(s) for s in spins_list]
    return float(np.mean(energies)), spins_list, energies



def run_vqe_guided(args: argparse.Namespace) -> Tuple[dict, list[dict]]:
    set_global_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    sampler = make_vqe_sampler(args.N, args.layers, args.shots_per_eval)
    params = rng.uniform(low=-0.3, high=0.3, size=(args.layers, args.N, 2))

    neval = 0
    history: list[dict] = []
    best_spins = None
    best_energy = 10**9
    start = time.time()

    for it in range(1, args.max_iters + 1):
        if neval + 2 * args.shots_per_eval > args.max_neval:
            break

        delta = rng.choice(np.array([-1.0, 1.0]), size=params.shape)
        theta_plus = params + args.spsa_ck * delta
        theta_minus = params - args.spsa_ck * delta

        samples_plus = np.asarray(sampler(theta_plus), dtype=int)
        loss_plus, spins_plus, energies_plus = sample_objective(samples_plus)
        neval += len(samples_plus)

        samples_minus = np.asarray(sampler(theta_minus), dtype=int)
        loss_minus, spins_minus, energies_minus = sample_objective(samples_minus)
        neval += len(samples_minus)

        grad = ((loss_plus - loss_minus) / (2.0 * args.spsa_ck)) * delta
        lr_t = args.lr / ((it + args.lr_decay) ** args.lr_power)
        params = params - lr_t * grad
        params = np.clip(params, -np.pi, np.pi)

        merged = list(zip(energies_plus, spins_plus)) + list(zip(energies_minus, spins_minus))
        merged.sort(key=lambda x: x[0])
        candidate_spins = [s for _, s in merged[: args.top_k]]
        refined_best, _ = refine_population_with_tabu(
            candidate_spins,
            top_k=min(args.top_k, len(candidate_spins)),
            tabu_tenure=args.tabu_tenure,
            tabu_steps=args.tabu_steps,
            rng=rng,
        )

        if refined_best.energy < best_energy:
            best_energy = refined_best.energy
            best_spins = refined_best.spins.copy()

        row = {
            "iteration": it,
            "neval": neval,
            "loss_plus": float(loss_plus),
            "loss_minus": float(loss_minus),
            "best_raw_energy": int(merged[0][0]),
            "best_refined_energy": int(refined_best.energy),
            "global_best_energy": int(best_energy),
            "global_best_merit": float(merit_factor(best_spins)),
            "global_best_ratio": float(merit_ratio(best_spins)),
        }
        history.append(row)
        print(
            f"[Iter {it:03d}] neval={neval:4d} | loss+={loss_plus:7.2f} | loss-={loss_minus:7.2f} "
            f"| best_raw_E={row['best_raw_energy']:3d} | best_refined_E={row['best_refined_energy']:3d} "
            f"| global_best_E={best_energy:3d} | global_best_r={row['global_best_ratio']:.3f}"
        )

        if best_energy == 26:
            break

    elapsed = time.time() - start
    summary = {
        "strategy": "VQE-guided sampler with SPSA + Tabu intensification",
        "N": args.N,
        "seed": args.seed,
        "best_sequence": format_spin_string(best_spins),
        "best_energy": int(best_energy),
        "best_merit_factor": float(merit_factor(best_spins)),
        "best_ratio": float(merit_ratio(best_spins)),
        "neval": int(neval),
        "time_sec": elapsed,
        "reached_target": bool(best_energy == 26 and neval <= args.max_neval),
    }
    return summary, history


# ============================================================
# CLI
# ============================================================


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Problem 3 main program for LABS(N=20). "
            "Includes two strategies: hybrid_qts and vqe_guided."
        )
    )
    p.add_argument("--strategy", type=str, default="hybrid_qts", choices=["hybrid_qts", "vqe_guided"])
    p.add_argument("--seed", type=int, default=10010022)
    p.add_argument("--N", type=int, default=20)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--max_neval", type=int, default=5000)
    p.add_argument("--out_dir", type=Path, default=Path("results_problem3"))
    p.add_argument("--prefix", type=str, default="problem3")
    p.add_argument("--verify_barker", action="store_true")

    # hybrid_qts params
    p.add_argument("--shots_per_iter", type=int, default=256)
    p.add_argument("--max_iters", type=int, default=24)
    p.add_argument("--elite_k", type=int, default=16)
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.55)
    p.add_argument("--noise_std", type=float, default=0.06)

    # vqe_guided params
    p.add_argument("--shots_per_eval", type=int, default=64)
    p.add_argument("--lr_decay", type=float, default=6.0)
    p.add_argument("--lr_power", type=float, default=0.35)
    p.add_argument("--spsa_ck", type=float, default=0.15)

    # shared refinement params
    p.add_argument("--tabu_tenure", type=int, default=7)
    p.add_argument("--tabu_steps", type=int, default=300)

    return p.parse_args()



def main() -> None:
    args = parse_args()

    if args.verify_barker:
        info = verify_barker_n11()
        print("Barker N=11 verification:")
        print(info)
        print()

    prefix = f"{args.prefix}_{args.strategy}"

    if args.strategy == "hybrid_qts":
        summary, history = run_hybrid_qts(args)
    elif args.strategy == "vqe_guided":
        summary, history = run_vqe_guided(args)
    else:  # pragma: no cover
        raise ValueError(f"Unknown strategy: {args.strategy}")

    save_outputs(summary, history, args.out_dir, prefix)

    print("\n=== Final Summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()

