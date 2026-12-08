import csv
import matplotlib.pyplot as plt

procs, speedups, efficiencies = [], [], []

with open("results.csv", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        procs.append(int(row["Processes"]))
        speedups.append(float(row["Speedup"]))
        efficiencies.append(float(row["Efficiency_pct"]))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

# Speedup subplot
ax1.plot(procs, speedups, marker="o", linewidth=2, label="Measured Speedup")
ax1.plot(procs, procs, linestyle="--", color="gray", label="Ideal Linear Speedup")
ax1.set_title("MPI Matrix Multiplication Speedup")
ax1.set_xlabel("Number of MPI Processes")
ax1.set_ylabel("Speedup (x)")
ax1.set_xticks(procs)
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend()

# Efficiency subplot
ax2.plot(procs, efficiencies, marker="s", color="tab:green", linewidth=2)
ax2.set_title("Parallel Efficiency (%)")
ax2.set_xlabel("Number of MPI Processes")
ax2.set_ylabel("Efficiency (%)")
ax2.set_ylim(0, 110)
ax2.set_xticks(procs)
ax2.grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig("scaling_report.png", dpi=150)
print("Saved scaling_report.png")
