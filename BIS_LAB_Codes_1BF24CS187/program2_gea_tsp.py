import numpy as np
import matplotlib.pyplot as plt

print("==========================================================")
print("Name:N.Sreekar Reddy| USN: 1BF24CS187")
print("Program 7: Gene Expression Algorithm - TSP Optimization")
print("==========================================================")

# STEP 1: Define 5 Cities Coordinates & Euclidean Distance Matrix (From Observation Book)
cities = {
    0: (0, 0),
    1: (1, 5),
    2: (4, 2),
    3: (5, 6),
    4: (2, 8)
}
NUM_CITIES = len(cities)

dist_matrix = np.zeros((NUM_CITIES, NUM_CITIES))
for i in range(NUM_CITIES):
    for j in range(NUM_CITIES):
        x1, y1 = cities[i]
        x2, y2 = cities[j]
        dist_matrix[i][j] = np.sqrt((x1 - x2)**2 + (y1 - y2)**2)

print("\n--- Euclidean Distance Matrix ---")
print(np.round(dist_matrix, 2))


# Fitness Function from Observation Book: Fitness = 1000 / (Distance + 0.001)
def calculate_distance(route):
    total_dist = 0.0
    for i in range(NUM_CITIES):
        total_dist += dist_matrix[route[i]][route[(i + 1) % NUM_CITIES]]
    return total_dist


def evaluate_fitness(route):
    d = calculate_distance(route)
    return 1000.0 / (d + 0.001)


# STEP 2 & 3: Initialize Population (Including Observation Book Routes)
POP_SIZE = 4
GENERATIONS = 10
np.random.seed(4)

population = [
    [0, 2, 3, 4, 1],
    [0, 1, 4, 3, 2],
    [0, 4, 3, 1, 2],
    [0, 2, 1, 4, 3]  # Best Path from observation book: 0->2->1->4->3->0 = 23.293 units
]


# Order-Preserving Gene Expression Crossover (Matches child = [0, -1, -1, -1, -1] trace)
def order_crossover(p1, p2):
    child = [-1] * NUM_CITIES
    child[0] = 0  # Origin city fixed at index 0
    keep_indices = np.random.choice([1, 2, 3, 4], size=2, replace=False)
    for idx in keep_indices:
        child[idx] = p1[idx]
    p2_remaining = [gene for gene in p2 if gene not in child]
    ptr = 0
    for idx in range(NUM_CITIES):
        if child[idx] == -1:
            child[idx] = p2_remaining[ptr]
            ptr += 1
    return child


def swap_mutation(route, pm=0.3):
    mutated = route.copy()
    if np.random.rand() < pm:
        i, j = np.random.choice([1, 2, 3, 4], size=2, replace=False)
        mutated[i], mutated[j] = mutated[j], mutated[i]
    return mutated


# STEP 4 - 6: Evolutionary Loop
history = []
for gen in range(1, GENERATIONS + 1):
    fitnesses = np.array([evaluate_fitness(ind) for ind in population])
    distances = np.array([calculate_distance(ind) for ind in population])
    best_idx = int(np.argmax(fitnesses))
    history.append(distances[best_idx])

    probs = fitnesses / np.sum(fitnesses)
    new_pop = [population[best_idx].copy()]  # Elitism

    while len(new_pop) < POP_SIZE:
        idx1, idx2 = np.random.choice(POP_SIZE, size=2, p=probs)
        child = order_crossover(population[idx1], population[idx2])
        child = swap_mutation(child)
        new_pop.append(child)

    population = new_pop
    print(f"Generation {gen:02d} | Best Route: {population[0]} | Distance: {distances[best_idx]:.3f} | Fitness: {fitnesses[best_idx]:.2f}")

# STEP 7: Output Final Best TSP Route
final_dists = [calculate_distance(ind) for ind in population]
best_route = population[int(np.argmin(final_dists))]
best_dist = min(final_dists)

print("\n--- Final Optimized Result ---")
print("Best Path :", best_route)
print("Cycle Route :", " -> ".join(map(str, best_route + [best_route[0]])))
print(f"Total Distance : {best_dist:.3f} units")

plt.plot(range(1, GENERATIONS + 1), history, marker='o', color='brown')
plt.xlabel("Generation"); plt.ylabel("Best Tour Distance (units)"); plt.title("GEA - Traveling Salesman Problem")
plt.grid(True); plt.show()
