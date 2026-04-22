# Homework 2 – Problem 1 README (for TA)

## Problem
This submission is for **Homework 2, Problem 1: 01 Knapsack — QUBO and Quantum Annealing**.

The code solves the knapsack instance specified in the homework, including:
- classical verification of the optimal solution,
- QUBO construction,
- ExactSolver verification,
- penalty-coefficient experiments,
- Simulated Annealing experiments with different `num_reads`, and
- a comparison of solution quality and runtime.

## Files
Please see the submitted code files for Problem 1.

If the main entry file is named differently, please run that file instead of the example below.

### Typical entry point
```bash
python3 problem1_main.py --seed 10010022
```

If my submission includes multiple scripts, the intended Problem 1 entry script should be the one labeled **Problem 1** or with a similar name such as:
- `problem1_main.py`
- `hw2_problem1.py`
- `problem1_knapsack.py`

## Environment
Recommended environment:
- Python 3.10+
- `numpy`
- `dimod`
- `neal`

Install required packages with:
```bash
pip install numpy dimod dwave-neal
```

If `dwave-neal` is unavailable in your environment, this alternative may also work:
```bash
pip install neal dimod numpy
```

## How to run
### Basic run
```bash
python3 problem1_main.py --seed 10010022
```

### If the program supports optional arguments
Typical optional arguments may include:
```bash
python3 problem1_main.py \
  --seed 10010022 \
  --lambda_values 4 5 10 \
  --num_reads_list 10 100 1000 10000
```

If the filenames or CLI arguments differ slightly in the submitted version, please use the corresponding Problem 1 script and equivalent arguments.

## What the program does
The program is intended to produce the items requested in the homework:

1. **Classical solution**
   - solves the knapsack problem by a classical method,
   - reports the optimal item combination,
   - reports total weight and total value.

2. **QUBO derivation / verification**
   - constructs the QUBO,
   - handles the knapsack inequality constraint,
   - verifies the QUBO result using `dimod.ExactSolver`.

3. **Penalty-coefficient study**
   - tests at least three values of the penalty coefficient `lambda`,
   - reports whether each solution is feasible,
   - reports whether each solution is optimal.

4. **Simulated annealing study**
   - runs `neal.SimulatedAnnealingSampler`,
   - tests multiple `num_reads` values,
   - reports the success probability of recovering the optimal bitstring.

5. **Comparison output**
   - compares classical, exact QUBO, and simulated annealing results,
   - includes best value found, total weight, feasibility, and runtime.

## Expected output
The exact formatting may vary, but the output should include most or all of the following:
- optimal selected items,
- total weight,
- total value,
- QUBO / Q-matrix related information,
- ExactSolver result,
- penalty test results for multiple `lambda` values,
- simulated annealing results for multiple `num_reads` values,
- success probability,
- comparison table or summary.

Some versions may also generate CSV or text files for the report.

## Seed / reproducibility
The homework requires using the student ID numerical part as the random seed. This submission uses:

```text
seed = 10010022
```

This is used to keep the results reproducible.

## Notes for grading
- The code is written for **Homework 2 Problem 1 only**.
- The main purpose is to reproduce the required results for the report.
- If there is any filename mismatch, please use the submitted script that clearly corresponds to **Problem 1 / knapsack / QUBO**.

Thank you for grading.
