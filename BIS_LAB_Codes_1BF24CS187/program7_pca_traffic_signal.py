import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor

print("Name:Sreekar Reddy | USN: 1BF24CS187")

cells = ["C1", "C2", "C3", "C4"]

vehicle_count = np.array([50, 30, 70, 40])
initial_green_time = np.array([20, 30, 40, 25])

total_vehicles = np.sum(vehicle_count)
total_green_time = 120

min_green_time = 10
max_green_time = 60

max_iterations = 5

traffic_density = (vehicle_count / total_vehicles) * 100

print("========== TRAFFIC DENSITY ==========")
print("Total Vehicles:", total_vehicles)

for i in range(4):
    print(
        cells[i],
        "Vehicle Count:", vehicle_count[i],
        "Density:", round(traffic_density[i], 2), "%"
    )


def calculate_green_time(vehicle, total):
    green_time = (vehicle / total) * total_green_time
    return green_time


green_times = initial_green_time.astype(float)

print("\n========== INITIAL GREEN TIMES ==========")
for i in range(4):
    print(cells[i], ":", green_times[i], "seconds")


def update_cell(i):
    # Calculate proportional green time
    new_time = calculate_green_time(
        vehicle_count[i],
        total_vehicles
    )

    # Apply minimum and maximum limits
    new_time = np.clip(
        new_time,
        min_green_time,
        max_green_time
    )
    return new_time


history = []

print("\n========== PARALLEL EXECUTION ==========")

for iteration in range(max_iterations):
    with ThreadPoolExecutor(max_workers=4) as executor:
        updated_times = list(
            executor.map(update_cell, range(4))
        )

    updated_times = np.array(updated_times)

    updated_times = (
        updated_times
        / np.sum(updated_times)
    ) * total_green_time

    green_times = updated_times
    history.append(green_times.copy())

    print("\nIteration:", iteration + 1)
    for i in range(4):
        print(
            cells[i],
            "Optimized Green Time:",
            round(green_times[i], 2),
            "seconds"
        )

optimized_times = np.rint(green_times).astype(int)

print("\n========== FINAL OPTIMIZED TIMES ==========")
for i in range(4):
    print(
        cells[i],
        "Initial:", initial_green_time[i],
        "seconds",
        "Optimized:", optimized_times[i],
        "seconds"
    )

print("\nTotal Initial Green Time:", np.sum(initial_green_time), "seconds")
print("Total Optimized Green Time:", np.sum(optimized_times), "seconds")

print("\n========== FINAL RESULTS ==========")
for i in range(4):
    print(
        cells[i],
        "| Density:", round(traffic_density[i], 2), "%",
        "| Green Time:", optimized_times[i], "seconds"
    )

x = np.arange(len(cells))
width = 0.35

plt.figure(figsize=(9, 5))
plt.bar(x - width / 2, initial_green_time, width, label="Initial Green Time")
plt.bar(x + width / 2, optimized_times, width, label="Optimized Green Time")
plt.xlabel("Traffic Cells")
plt.ylabel("Green Signal Time (Seconds)")
plt.title("Traffic Signal Optimization")
plt.xticks(x, cells)
plt.legend()
plt.grid(axis="y")
plt.show()

plt.figure(figsize=(8, 5))
plt.bar(cells, traffic_density)
plt.xlabel("Traffic Cells")
plt.ylabel("Traffic Density (%)")
plt.title("Traffic Density at Road Intersections")
plt.grid(axis="y")
plt.show()

history = np.array(history)

plt.figure(figsize=(9, 5))
for i in range(4):
    plt.plot(
        range(1, max_iterations + 1),
        history[:, i],
        marker="o",
        label=cells[i]
    )

plt.xlabel("Iterations")
plt.ylabel("Green Signal Time (Seconds)")
plt.title("Parallel Cellular Algorithm Convergence")
plt.legend()
plt.grid(True)
plt.show()

print("\nTraffic Signal Optimization Completed!")
