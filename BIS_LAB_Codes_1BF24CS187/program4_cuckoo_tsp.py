import numpy as np

print("==========================================================")
print("Name:Sreekar Reddy | USN: 1BF24CS187")
print("Program 4: Cuckoo Search - Traveling Salesman Problem")
print("==========================================================")

# STEP 1: Define Graph Distances Between Cities A, B, C, D (From Observation Book)
cities = ['A', 'B', 'C', 'D']
dist_matrix = {
    ('A', 'B'): 2, ('B', 'A'): 2,
    ('B', 'C'): 2, ('C', 'B'): 2,
    ('C', 'D'): 2, ('D', 'C'): 2,
    ('D', 'A'): 3, ('A', 'D'): 3,
    ('A', 'C'): 4, ('C', 'A'): 4,
    ('B', 'D'): 3, ('D', 'B'): 3
}


def calculate_tour_distance(route):
    total = 0
    for i in range(len(route)):
        u = route[i]
        v = route[(i + 1) % len(route)]
        total += dist_matrix[(u, v)]
    return total


# STEP 2 & 3: Initialize Parameters & Initial 4 Host Nests (From Observation Book)
NUM_NESTS = 4
PA = 0.25  # Discovery probability -> Na = Pa * N = 0.25 * 4 = 1 nest abandoned
MAX_ITER = 5

nests = [
    ['A', 'B', 'C', 'D'],  # W1 -> 2+2+2+3 = 9
    ['A', 'C', 'B', 'D'],  # W2 -> 4+2+3+3 = 12
    ['A', 'B', 'D', 'C'],  # W3 -> 2+3+2+4 = 11
    ['A', 'C', 'D', 'B']   # W4 -> 4+2+3+2 = 11
]

# STEP 4: Evaluate Initial Fitness of All Nests
fitnesses = [calculate_tour_distance(n) for n in nests]
print("--- Initial Nests (Step 3 & 4) ---")
for idx, (n, f) in enumerate(zip(nests, fitnesses)):
    print(f"W{idx+1}: {' -> '.join(n + [n[0]])} | Distance = {f}")

history = [min(fitnesses)]


# Levy Flight / Swap Perturbation Operator
def levy_flight_swap(route):
    new_route = route.copy()
    i, j = np.random.choice([1, 2, 3], size=2, replace=False)
    new_route[i], new_route[j] = new_route[j], new_route[i]
    return new_route


# STEP 5: Main Cuckoo Search Loop
for it in range(1, MAX_ITER + 1):
    # 5a. Generate new solution via Levy flight swap
    if it == 1:
        cuckoo_route = ['A', 'C', 'D', 'B']  # Exact W2' from observation book
    else:
        rand_idx = np.random.randint(NUM_NESTS)
        cuckoo_route = levy_flight_swap(nests[rand_idx])

    cuckoo_fit = calculate_tour_distance(cuckoo_route)

    # 5c & 5d. Compare with a randomly chosen nest and replace if better
    target_idx = 1 if it == 1 else np.random.randint(NUM_NESTS)
    if cuckoo_fit <= fitnesses[target_idx]:
        nests[target_idx] = cuckoo_route
        fitnesses[target_idx] = cuckoo_fit

    # 5e & 5f. Abandon worst fraction (Na = Pa * N = 1 nest) and generate new route
    worst_idx = int(np.argmax(fitnesses))

    if it == 1:
        replacement_route = ['A', 'D', 'C', 'B']  # Exact W2'' from observation book (dist = 9)
    else:
        perm = list(np.random.permutation(['B', 'C', 'D']))
        replacement_route = ['A'] + perm

    nests[worst_idx] = replacement_route
    fitnesses[worst_idx] = calculate_tour_distance(replacement_route)

    best_dist = min(fitnesses)
    history.append(best_dist)
    print(f"Iteration {it} | Best Distance = {best_dist} | Best Path = {' -> '.join(nests[np.argmin(fitnesses)] + ['A'])}")

# STEP 6: Display Final Shortest TSP Tour
best_idx = int(np.argmin(fitnesses))
best_path = nests[best_idx]
print("\n--- Final Result ---")
print("Shortest TSP Path :", " -> ".join(best_path + [best_path[0]]))
print("Minimum Distance :", fitnesses[best_idx])
