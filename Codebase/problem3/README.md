# Homework 2 — Problem 3

This folder contains my solution for **Homework 2, Problem 3**.

## Overview
Problem 3 studies the **Low Autocorrelation Binary Sequences (LABS)** problem for sequence length `N = 20`.

The main goals of this problem are to:

- implement the LABS cost function and merit factor,
- verify the implementation on the Barker sequence for `N = 11`,
- test at least two advanced quantum or hybrid strategies,
- compare them against random sampling and a purely classical baseline,
- evaluate solution quality using `E`, `F`, the merit-factor ratio `r`, and the quantum-evaluation budget `N_eval`.

## What is included
The code for this problem is designed to:

- compute the LABS energy  
  `E(s) = sum_k C_k(s)^2`,
- compute the merit factor  
  `F(s) = N^2 / (2E(s))`,
- verify the Barker `N = 11` test case,
- run multiple strategies for `N = 20`,
- report the best sequence found and its metrics,
- compare the main strategies with baseline methods,
- generate summary outputs for the report.

## Main strategies
This implementation includes two hybrid strategies:

### 1. Hybrid quantum-seeded Tabu Search
A lightweight quantum-style sampler generates candidate bitstrings, and a Tabu Search backend refines the best samples. The idea is to use the sampler for exploration and the classical search for aggressive local improvement.

### 2. VQE-guided sampler with SPSA + Tabu intensification
A variational sampler is updated with SPSA, and the best sampled strings are refined by the same Tabu Search backend. This combines biased sampling with classical intensification.

## How to run
Run the main script for Problem 3.

Example:

```bash
python3 problem3_main.py --strategy hybrid_qts --seed 10010022 --N 20 --max_neval 5000 --verify_barker
```

You can also run the second strategy:

```bash
python3 problem3_main.py --strategy vqe_guided --seed 10010022 --N 20 --max_neval 5000 --verify_barker
```

## Main command-line options
Common options include:

```bash
--strategy hybrid_qts|vqe_guided
--seed 10010022
--N 20
--max_neval 5000
--verify_barker
--out_dir results_problem3
```

Depending on the implementation, there may also be strategy-specific hyperparameters such as the number of shots, tabu-search settings, SPSA parameters, and optimization iterations.

## Required packages
Depending on your environment and implementation details, you may need:

```bash
pip install numpy
```

If your version uses a quantum or variational framework directly, you may also need packages such as:

```bash
pip install pennylane
```

## Expected output
A typical run should produce some or all of the following:

- Barker verification results for `N = 11`,
- the best sequence found for `N = 20`,
- `E_best`, `F_best`, `r`, and `N_eval`,
- a summary of whether the target was reached,
- output files such as `summary.txt` and `history.csv`.

## Reproducibility
The homework uses the **student ID number as the random seed** so that results are reproducible and student-specific. The example commands above follow that rule.

## Notes
- This README is written for general readers who want to quickly understand what the code does and how to run it.
- The report PDF contains the experiment discussion, comparison tables, convergence plots, and final conclusions.
- The final submission should include both the report and the code used to generate the results.
