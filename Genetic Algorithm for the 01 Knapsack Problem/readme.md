

# Genetic Algorithm for Knapsack Problem

**Artificial & Computational Intelligence – Assignment 1**  
**Question:** Genetic Algorithm for Knapsack Problem  
**Group Number:** 271  
**Programme:** M.Tech, BITS Pilani

## Project Overview

This project implements a **Genetic Algorithm (GA)** to solve the classical 0/1 Knapsack Problem.

The objective is to select a combination of items that maximises the total value while ensuring that the total weight does not exceed the backpack capacity of 20 kg.

A Genetic Algorithm is used as an evolutionary optimisation technique. It generates candidate solutions and improves them through selection, crossover, and mutation over multiple generations.

The implementation compares two scenarios with different population sizes, crossover probabilities, and mutation probabilities to study their effects on optimisation performance.

## Team Members and Contributions

| S.No. | Name | BITS ID | Contribution |
|---:|---|---|---:|
| 1 | Chandramouli Saravan Sowri | 2024AD05098 | 100% |
| 2 | Niladri Tanay Prusty | 2024AC05429 | 100% |
| 3 | Sandeep K Acharya | 2024AD05086 | 100% |
| 4 | Yenduru Poojith Manideep | 2024AC05966 | 100% |
| 5 | Ajay D | 2024AD05118 | 100% |

---

## Table of Contents

1. [Part A – Problem Understanding and Design](#1-part-a--problem-understanding-and-design)
   - [PEAS Model](#11-peas-model-for-knapsack-problem-agent)
   - [Justification for Genetic Algorithm](#12-justification-for-using-genetic-algorithm)
   - [Algorithm Design](#13-algorithm-design)
   - [Scenario Details](#14-scenario-details)
   - [Output Screenshots](#15-output-screenshots)
   - [Observations and Comparisons](#16-observations-and-comparisons)
2. [Part B – Implementation in Python](#2-part-b--implementation-in-python)
   - [Genetic Algorithm Components](#21-genetic-algorithm-components)
   - [Final Execution](#22-final-execution--scenario-1-and-2)
3. [Conclusion](#3-conclusion)

---

# 1. Part A – Problem Understanding and Design

## 1.1 PEAS Model for Knapsack Problem Agent

The PEAS model describes the performance measure, environment, actuators, and sensors of the knapsack problem-solving agent.

| PEAS Element | Description |
|---|---|
| Performance Measure (P) | Maximise the total value of selected items without exceeding the 20 kg capacity limit. |
| Environment (E) | Set of available items with their weights and values, and a backpack with a limited capacity of 20 kg. |
| Actuators (A) | Selection of items to include or exclude, represented as binary strings in the Genetic Algorithm. |
| Sensors (S) | Item weights, item values, and total bag capacity used as inputs for fitness evaluation. |

## 1.2 Justification for Using Genetic Algorithm

The Knapsack Problem is a combinatorial optimisation problem with a large search space.

A Genetic Algorithm is suitable for this type of problem because:

- It explores multiple candidate solutions simultaneously.
- It uses evolutionary operators to improve candidate solutions.
- It can explore different regions of the solution space.
- It provides a practical approach to complex optimisation problems.
- It can help avoid becoming trapped in local optima.

The algorithm uses selection, crossover, and mutation to evolve better solutions over successive generations.

## 1.3 Algorithm Design

### 1.3.1 Problem Type

**0/1 Knapsack Problem**

Each item can either be selected or not selected:

- `1` – Item is selected.
- `0` – Item is not selected.

An item cannot be selected partially.

### 1.3.2 Encoding Strategy

A binary chromosome of length 8 is used.

Each gene represents the selection status of one item.

Example:

```text
[1, 0, 1, 1, 0, 0, 1, 1]
```

This represents a candidate solution in which items 1, 3, 4, 7, and 8 are selected.

### 1.3.3 Fitness Function

The fitness function calculates the total value of the selected items, subject to the maximum weight constraint.

\[
Fitness(x)=
\begin{cases}
\sum_{i=1}^{n}v_i x_i, & \text{if }\sum_{i=1}^{n}w_i x_i\leq 20\\
0, & \text{otherwise}
\end{cases}
\]

Where:

- \(x_i\) represents the binary selection of item \(i\).
- \(w_i\) represents the weight of item \(i\).
- \(v_i\) represents the value of item \(i\).
- Maximum permitted weight = 20 kg.

If the total weight exceeds the capacity, the fitness value is assigned zero using a penalty approach.

### 1.3.4 Data Structures Used

- **Arrays:** For storing population, weights, and values.
- **Lists:** For storing new populations and fitness values.
- **Tuples:** For representing item weight and value pairs.
- **Dictionaries:** For storing scenario configurations and results.

### 1.3.5 Complexity Analysis

For one generation:

| Operation | Time Complexity |
|---|---|
| Fitness Evaluation | \(O(n \times P)\) |
| Selection | \(O(P \log P)\) with sorting |
| Crossover | \(O(P \times n)\) |
| Mutation | \(O(P \times n)\) |

Where:

- \(n\) = Number of items (chromosome length).
- \(P\) = Population size.

The overall runtime depends on the population size, chromosome length, and number of generations.

**Number of generations used: 500.**

## 1.4 Scenario Details

Two configurations are used to compare Genetic Algorithm performance.

| Parameter | Scenario 1 | Scenario 2 |
|---|---:|---:|
| Population Size | 100 | 30 |
| Crossover Probability (Pc) | 0.7 | 0.6 |
| Mutation Probability (Pm) | 0.02 | 0.04 |
| Generations | 500 | 500 |

## 1.5 Output Screenshots

The following screenshots can be added to document the execution and results.

### Initial Population

Shows the randomly generated initial population of chromosomes.

### Fitness Values

Shows the fitness evaluation of candidate solutions.

### Selection

Shows the selected parent chromosomes.

### After Crossover

Shows the offspring generated through crossover.

### After Mutation

Shows the chromosomes after mutation operations.

### Best Fitness After Final Generation

Shows the best fitness achieved during the optimisation process.

### Weight and Value of Best Solution

Shows the total weight and corresponding value of the best selected combination of items.

*Add the corresponding execution screenshots to the repository to complete this section.*

## 1.6 Observations and Comparisons

The following results were recorded during the assignment execution.

| Parameter | Scenario 1 | Scenario 2 |
|---|---:|---:|
| Total Generations | 500 | 500 |
| Population Size | 100 | 30 |
| Crossover Probability | 0.7 | 0.6 |
| Mutation Probability | 0.02 | 0.04 |
| Final Best Value | 26 | 26 |
| Items Included | Items 3, 4, 5, 7 and 8 | Items 3, 4, 5, 7 and 8 |

Both scenarios achieved the same reported best value of 26.

The comparison illustrates how different population sizes and genetic operator probabilities can produce the same best reported solution.

---

# 2. Part B – Implementation in Python

## 2.1 Genetic Algorithm Components

The implementation uses Python and the following libraries:

| Library | Purpose |
|---|---|
| `random` | Random chromosome generation, crossover, and mutation |
| `numpy` | Numerical operations |
| `matplotlib` | Visualisation of fitness progression |
| `pandas` | Reading item data from CSV |

### Dataset Preparation

The item weights and values are loaded dynamically from `Data.csv`.

```python
import random
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Load dataset
dataset = pd.read_csv("Data.csv")

# Prepare items list
items = []

for item in dataset.itertuples():
    items.append((item[2], item[3]))

# Initialise constants
MAX_WEIGHT = 20
CHROMOSOME_LENGTH = len(items)

print("Item weights and corresponding values:")
print(dataset)

print("\nMaximum weight allowed:", MAX_WEIGHT)
```

### 2.1.1 Function for Individual Generation

Creates a random binary chromosome.

```python
def create_individual():
    return [
        random.randint(0, 1)
        for _ in range(CHROMOSOME_LENGTH)
    ]
```

### 2.1.2 Function to Evaluate Fitness

Calculates the total weight and value of the selected items.

```python
def fitness(individual):
    total_weight = 0
    total_value = 0

    for gene, (weight, value) in zip(individual, items):
        if gene == 1:
            total_weight += weight
            total_value += value

    return total_value if total_weight <= MAX_WEIGHT else 0
```

### 2.1.3 Function for Population Selection

Selects the two highest-fitness individuals from the population.

```python
def selection(population):
    return sorted(
        population,
        key=fitness,
        reverse=True
    )[:2]
```

### 2.1.4 Function for Crossover

Performs single-point crossover between two parent chromosomes based on crossover probability.

```python
def crossover(parent1, parent2, Pc):
    if random.random() < Pc:
        point = random.randint(
            1,
            CHROMOSOME_LENGTH - 1
        )

        return (
            parent1[:point] + parent2[point:],
            parent2[:point] + parent1[point:]
        )

    return parent1, parent2
```

### 2.1.5 Function for Mutation

Applies mutation to individual genes based on the mutation probability.

```python
def mutate(individual, Pm):
    return [
        gene if random.random() > Pm else 1 - gene
        for gene in individual
    ]
```

### 2.1.6 Function for Genetic Algorithm

The Genetic Algorithm executes the evolutionary process for 500 generations.

```python
def run_ga(pop_size, Pc, Pm, generations=500):

    population = [
        create_individual()
        for _ in range(pop_size)
    ]

    best_fit_history = []

    for _ in range(generations):

        new_population = []

        while len(new_population) < pop_size:

            parents = selection(population)

            offspring1, offspring2 = crossover(
                parents[0],
                parents[1],
                Pc
            )

            new_population.extend([
                mutate(offspring1, Pm),
                mutate(offspring2, Pm)
            ])

        population = new_population[:pop_size]

        best_fit = max(
            fitness(ind)
            for ind in population
        )

        best_fit_history.append(best_fit)

    best_individual = max(
        population,
        key=fitness
    )

    return (
        best_individual,
        fitness(best_individual),
        best_fit_history
    )
```

## 2.2 Final Execution – Scenario 1 and 2

### Scenario 1

- Population Size: 100
- Crossover Probability (Pc): 0.7
- Mutation Probability (Pm): 0.02

### Scenario 2

- Population Size: 30
- Crossover Probability (Pc): 0.6
- Mutation Probability (Pm): 0.04

### Execution Code

```python
scenarios = {
    "Scenario 1": {
        "pop_size": 100,
        "Pc": 0.7,
        "Pm": 0.02
    },

    "Scenario 2": {
        "pop_size": 30,
        "Pc": 0.6,
        "Pm": 0.04
    }
}

results = {}

for name, params in scenarios.items():

    best_ind, best_val, history = run_ga(**params)

    results[name] = {
        "Best Individual": best_ind,
        "Best Value": best_val,
        "Fitness History": history
    }

print("Results:")

for name, result in results.items():

    print(f"\n{name}:")
    print(f"Best Individual: {result['Best Individual']}")
    print(f"Best Value: {result['Best Value']}")
```

### Fitness Comparison Plot

The following code plots the best fitness progression across generations for both scenarios.

```python
for name, result in results.items():

    plt.plot(
        result["Fitness History"],
        label=name
    )

plt.xlabel("Generations")
plt.ylabel("Best Fitness Value")
plt.title("GA Performance Comparison")

plt.legend()
plt.grid(True)
plt.show()
```

---

# 3. Conclusion

The Genetic Algorithm was implemented to solve the 0/1 Knapsack Problem with a maximum backpack capacity of 20 kg.

Two scenarios with different population sizes, crossover probabilities, and mutation probabilities were evaluated over 500 generations.

Both scenarios achieved the same reported best value of 26 and selected the same combination of items: Items 3, 4, 5, 7, and 8.

The experiment demonstrates the application of evolutionary computation techniques to combinatorial optimisation and provides an opportunity to study the influence of genetic parameters on solution quality and convergence behaviour.

## Technologies Used

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Genetic Algorithm
- Combinatorial Optimisation

## Academic Context

This project was completed as a collaborative group assignment for **Artificial & Computational Intelligence – Assignment 1**, as part of the M.Tech programme at BITS Pilani.

