import numpy as np
import matplotlib.pyplot as plt

print("==========================================================")
print("Name:N.Sreekar Reddy| USN: 1BF24CS187")
print("Program 1: Genetic Algorithm - 0/1 Knapsack Problem")
print("==========================================================")

weights = np.array([2, 3, 4, 5, 6])
values = np.array([20, 30, 40, 50, 60])
CAPACITY = 10
NUM_BITS = 5


def calculate_fitness(chrom):
    total_w = np.sum(chrom * weights)
    total_v = np.sum(chrom * values)
    # Feasible solution if weight <= Capacity, else 0
    return total_v if total_w <= CAPACITY else 0


POP_SIZE = 4
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1
GENERATIONS = 10
np.random.seed(1)

population = np.array([
    [1, 0, 1, 0, 0],  # Weight = 6, Value = 60
    [0, 1, 0, 1, 0],  # Weight = 8, Value = 80
    [1, 1, 0, 0, 0],  # Weight = 5, Value = 50
    [0, 0, 0, 1, 1]   # Weight = 11 (>10), Fitness = 0
])

print("\n--- Initial Population Evaluation (Step 4 & 5) ---")
for idx, chrom in enumerate(population):
    w = np.sum(chrom * weights)
    v = np.sum(chrom * values)
    f = calculate_fitness(chrom)
    print(f"Chromosome {idx+1}: {''.join(map(str, chrom))} | Weight={w}, Value={v}, Fitness={f}")

history = []

# STEP 5 - 12: Evolutionary Loop
for gen in range(1, GENERATIONS + 1):
    fitnesses = np.array([calculate_fitness(c) for c in population])
    total_fit = np.sum(fitnesses)

    # STEP 6: Roulette Wheel Selection Probabilities
    probs = fitnesses / total_fit if total_fit > 0 else np.ones(POP_SIZE) / POP_SIZE
    selected_indices = np.random.choice(POP_SIZE, size=POP_SIZE, p=probs)
    selected_pop = population[selected_indices]

    new_population = []
    # STEP 7 & 8: Take Selected Individuals in Pairs & Single-Point Crossover
    for i in range(0, POP_SIZE, 2):
        p1, p2 = selected_pop[i].copy(), selected_pop[i+1].copy()
        if np.random.rand() < CROSSOVER_RATE:
            cp = np.random.randint(1, NUM_BITS)
            c1 = np.concatenate([p1[:cp], p2[cp:]])
            c2 = np.concatenate([p2[:cp], p1[cp:]])
        else:
            c1, c2 = p1, p2

        # STEP 9: Bit-Flip Mutation for every offspring
        for child in (c1, c2):
            for b in range(NUM_BITS):
                if np.random.rand() < MUTATION_RATE:
                    child[b] = 1 - child[b]
            new_population.append(child)

    # STEP 10 & 11: Form New Population & Calculate Fitness
    population = np.array(new_population)
    fitnesses = np.array([calculate_fitness(c) for c in population])
    best_idx = np.argmax(fitnesses)
    history.append(fitnesses[best_idx])
    print(f"Generation {gen:02d} | Best Chromosome: {''.join(map(str, population[best_idx]))} | Max Fitness: {fitnesses[best_idx]}")

# STEP 12 & 13: Display Final Best Chromosome
final_fitnesses = np.array([calculate_fitness(c) for c in population])
best = population[np.argmax(final_fitnesses)]
print("\n--- Final Result ---")
print("Best Chromosome :", ''.join(map(str, best)))
print(f"Total Weight : {np.sum(best * weights)} / {CAPACITY}")
print(f"Maximum Value : {calculate_fitness(best)}")

plt.plot(range(1, GENERATIONS + 1), history, marker='o')
plt.xlabel("Generation"); plt.ylabel("Max Fitness (Value)"); plt.title("GA - 0/1 Knapsack Optimization")
plt.grid(True); plt.show()
