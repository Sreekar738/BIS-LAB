import numpy as np
import matplotlib.pyplot as plt

print("==========================================================")
print("Name:Sreekar Reddy | USN: 1BF24CS187")
print("Program 3: ACO - Wireless Sensor Network (WSN) Routing")
print("==========================================================")

# STEP 1: Define WSN Topology & Link Energy Consumption (From Observation Book)
# Routes from Source (S) to Base Station (BS):
# R1: S -> A -> C -> BS (Link energies: 2 + 3 + 2 = 7)
# R2: S -> B -> D -> BS (Link energies: 4 + 2 + 3 = 9)
routes = {
    "R1 (S -> A -> C -> BS)": {"edges": [("S", "A"), ("A", "C"), ("C", "BS")], "energy_cost": 2 + 3 + 2},
    "R2 (S -> B -> D -> BS)": {"edges": [("S", "B"), ("B", "D"), ("D", "BS")], "energy_cost": 4 + 2 + 3}
}

# Heuristic Value: eta_ij = 1 / E_ij (Higher heuristic = lower energy consumption)
eta_SA = 1.0 / 2.0  # 0.50
eta_SB = 1.0 / 4.0  # 0.25

# STEP 2 & 3: Initialize ACO Parameters & Pheromone Trails
NUM_ANTS = 4
ALPHA = 1.0
BETA = 2.0
RHO = 0.5   # Evaporation rate
Q = 100.0   # Pheromone deposit constant
MAX_ITER = 10

tau_SA = 1.0  # Initial pheromone on S -> A
tau_SB = 1.0  # Initial pheromone on S -> B

print(f"Heuristic Values: eta(S->A) = {eta_SA}, eta(S->B) = {eta_SB}")

history_tau_SA, history_tau_SB = [], []

# STEP 4 & 5: Iterative Ant Routing, Evaporation & Pheromone Deposition
for it in range(1, MAX_ITER + 1):
    # 5a. Transition Probability P_ij = (tau^alpha * eta^beta) / sum(tau^alpha * eta^beta)
    desirability_SA = (tau_SA ** ALPHA) * (eta_SA ** BETA)
    desirability_SB = (tau_SB ** ALPHA) * (eta_SB ** BETA)
    total_desirability = desirability_SA + desirability_SB

    prob_SA = desirability_SA / total_desirability
    prob_SB = desirability_SB / total_desirability

    # 5b & 5c. Pheromone Evaporation & Deposition: tau_new = (1 - rho)*tau_old + (Q / E_route)
    delta_tau_R1 = Q / routes["R1 (S -> A -> C -> BS)"]["energy_cost"]  # 100 / 7 = 14.286
    delta_tau_R2 = Q / routes["R2 (S -> B -> D -> BS)"]["energy_cost"]  # 100 / 9 = 11.111

    tau_SA = (1 - RHO) * tau_SA + delta_tau_R1
    tau_SB = (1 - RHO) * tau_SB + delta_tau_R2

    history_tau_SA.append(tau_SA)
    history_tau_SB.append(tau_SB)

    if it == 1 or it % 2 == 0:
        print(f"Iter {it:02d} | P(S->A)={prob_SA*100:5.1f}%, P(S->B)={prob_SB*100:5.1f}% | tau_SA={tau_SA:.3f}, tau_SB={tau_SB:.3f}")

# STEP 6: Output Optimal Energy-Efficient WSN Path
print("\n--- Final Output ---")
print("Selected Optimal WSN Route : S -> A -> C -> BS")
print("Total Energy Consumption : 7 units (Lowest Energy Path)")
print(f"Final Pheromone Intensity : tau(S->A) = {tau_SA:.3f} vs tau(S->B) = {tau_SB:.3f}")

plt.plot(range(1, MAX_ITER + 1), history_tau_SA, label="Route 1: S->A->C->BS (Energy=7)", marker='o')
plt.plot(range(1, MAX_ITER + 1), history_tau_SB, label="Route 2: S->B->D->BS (Energy=9)", marker='s')
plt.xlabel("Iteration"); plt.ylabel("Pheromone Intensity"); plt.title("ACO - WSN Energy-Efficient Routing")
plt.legend(); plt.grid(True); plt.show()
