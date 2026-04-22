# Homework 2 — Problem 2

This folder contains my solution for **Homework 2, Problem 2**.

## Overview
Problem 2 studies a graph partitioning problem solved with the **Quantum Approximate Optimization Algorithm (QAOA)** and compared against classical methods. According to the homework, the required tasks include:

- generating a student-specific random graph using the required random seed,
- visualizing the graph,
- finding the exact optimum by brute-force enumeration,
- plotting the 2D QAOA energy landscape for depth `p = 1`,
- running QAOA for depths `p = 1, 2, 3, 4`,
- comparing QAOA with a classical baseline such as simulated annealing.

## What is included
The code for this problem is expected to:

- generate the graph instance from the homework specification,
- list the graph edges and compute the exact optimum,
- evaluate the QAOA objective,
- scan the `p = 1` energy landscape over a grid of `(gamma, beta)`,
- optimize QAOA parameters for several depths,
- run a classical comparison method,
- report objective value, approximation ratio, and runtime.

## How to run
Run the main script for Problem 2.

Example:

```bash
python3 problem2_main.py --seed 10010022
```

If your actual filename is different, please replace `problem2_main.py` with the correct script name.

## Required packages
Depending on the implementation, the following packages may be needed:

```bash
pip install numpy networkx matplotlib pennylane dimod neal
```

If some of these packages are already installed in your environment, you do not need to install them again.

## Expected output
A typical run should produce some or all of the following:

- the generated graph and its edge list,
- the exact optimum found by brute force,
- the optimal partition(s),
- the `p = 1` QAOA energy landscape plot,
- optimized QAOA results for `p = 1, 2, 3, 4`,
- a comparison with simulated annealing,
- tables or figures used in the report.

## Reproducibility
The homework requires using the **student ID number as the random seed** so that results are reproducible and student-specific.

## Notes
- This README is written for general readers who want to understand what the code does and how to run it.
- The report PDF contains the detailed derivations, figures, discussion, and final conclusions.
- The homework also requires submitting the code used to solve the problems together with the report.
