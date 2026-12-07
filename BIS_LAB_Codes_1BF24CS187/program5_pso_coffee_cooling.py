import numpy as np
import matplotlib.pyplot as plt

print("Name:Sreekar Reddy | USN: 1BF24CS187")

time = np.arange(0, 31, 1)
np.random.seed(10)

true_T0 = 90
true_Troom = 25
true_k = 0.08

measured_temp = (
    true_Troom
    + (true_T0 - true_Troom) * np.exp(-true_k * time)
    + np.random.normal(0, 0.5, len(time))
)


def fitness(position):
    T0, Troom, k = position
    predicted_temp = (
        Troom
        + (T0 - Troom) * np.exp(-k * time)
    )
    # Sum of Squared Errors
    sse = np.sum((measured_temp - predicted_temp) ** 2)
    return sse


num_particles = 30
max_iterations = 200

w_max = 0.9
w_min = 0.4

c1 = 1.5
c2 = 1.5

lower_bound = np.array([50, 10, 0.001])
upper_bound = np.array([100, 40, 0.5])
dimensions = 3

particles = np.random.uniform(lower_bound, upper_bound, (num_particles, dimensions))
velocity = np.zeros((num_particles, dimensions))

pbest = particles.copy()
pbest_fitness = np.array([fitness(p) for p in particles])

best_index = np.argmin(pbest_fitness)
gbest = pbest[best_index].copy()
gbest_fitness = pbest_fitness[best_index]

print("Initial Best SSE:", gbest_fitness)

sse_history = []

for iteration in range(max_iterations):
    # Decrease inertia weight from 0.9 to 0.4
    w = w_max - (
        (w_max - w_min) * iteration / max_iterations
    )

    for i in range(num_particles):
        r1 = np.random.rand(dimensions)
        r2 = np.random.rand(dimensions)

        # Update velocity
        velocity[i] = (
            w * velocity[i]
            + c1 * r1 * (pbest[i] - particles[i])
            + c2 * r2 * (gbest - particles[i])
        )

        # Update particle position
        particles[i] = particles[i] + velocity[i]

        # Keep particles inside boundaries
        particles[i] = np.clip(
            particles[i],
            lower_bound,
            upper_bound
        )

        # Calculate new fitness
        current_fitness = fitness(particles[i])

        # Update personal best
        if current_fitness < pbest_fitness[i]:
            pbest[i] = particles[i].copy()
            pbest_fitness[i] = current_fitness

        # Update global best
        if current_fitness < gbest_fitness:
            gbest = particles[i].copy()
            gbest_fitness = current_fitness

    sse_history.append(gbest_fitness)

    if (iteration + 1) % 20 == 0:
        print(
            "Iteration:", iteration + 1,
            "Best SSE:", round(gbest_fitness, 6)
        )

T0, Troom, k = gbest

print("\n========== BEST SOLUTION ==========")
print("Starting Temperature (T0):", round(T0, 4), "°C")
print("Room Temperature (Troom):", round(Troom, 4), "°C")
print("Cooling Rate (k):", round(k, 5))
print("Final SSE:", round(gbest_fitness, 6))

predicted_temp = (Troom + (T0 - Troom) * np.exp(-k * time))

print("\nTime    Measured    Predicted")
for i in range(len(time)):
    print(
        time[i],
        "      ",
        round(measured_temp[i], 2),
        "      ",
        round(predicted_temp[i], 2)
    )

target_temp = 60

if Troom < target_temp < T0:
    cooling_time = (
        -np.log(
            (target_temp - Troom) / (T0 - Troom)
        ) / k
    )
    print(
        "\nTime required to reach 60°C:",
        round(cooling_time, 2),
        "minutes"
    )
else:
    print("\n60°C is outside the cooling range.")

plt.figure(figsize=(9, 5))
plt.scatter(time, measured_temp, label="Measured Temperature", color="blue")
plt.plot(time, predicted_temp, label="PSO Predicted Temperature", color="red", linewidth=2)
plt.xlabel("Time (minutes)")
plt.ylabel("Temperature (°C)")
plt.title("Newton's Law of Cooling using PSO")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(9, 5))
plt.plot(sse_history)
plt.xlabel("Iteration")
plt.ylabel("Best SSE")
plt.title("PSO Convergence Curve")
plt.grid(True)
plt.show()
