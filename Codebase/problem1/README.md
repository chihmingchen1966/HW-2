# Homework 2 — Problem 1

This folder contains my solution for **Homework 2, Problem 1**.

## What this problem is about
Problem 1 is a **0/1 Knapsack** problem formulated as a **QUBO (Quadratic Unconstrained Binary Optimization)** problem and then solved with both classical and QUBO-based methods.

The main goals are:
- solve the original knapsack problem with a classical method,
- derive the QUBO formulation,
- verify the result using an exact QUBO solver,
- test simulated annealing with different numbers of reads,
- compare the methods in terms of solution quality, feasibility, and runtime.

## What is included
The code for this problem should:
- build the knapsack instance from the homework data,
- compute the classical optimal solution,
- construct the QUBO,
- test several penalty coefficients,
- solve the QUBO with an exact solver,
- run simulated annealing with multiple `num_reads` settings,
- report the best value, total weight, feasibility, and timing.

## How to run
Please run the main script for Problem 1.

Example:
```bash
python3 problem1_main.py --seed 10010022
```

If your local filename is different, please replace `problem1_main.py` with the actual script name.

## Required packages
Depending on the implementation, the following packages may be needed:

```bash
pip install numpy dimod neal dwave-ocean-sdk
```

If some packages are already installed in your environment, you do not need to install them again.

## Expected output
A typical run should report information such as:
- the classical optimal item selection,
- total weight and total value,
- QUBO verification result from the exact solver,
- results for different penalty coefficients,
- simulated annealing success probability for multiple `num_reads`,
- a final comparison table.

## Reproducibility
The homework requires using the **student ID number as the random seed**. In this submission, the seed is set accordingly in the command line example.

## Notes
- This README is written for general readers who want to quickly understand what the code does and how to run it.
- The report PDF contains the derivation details, experiment discussion, and final result summary.
