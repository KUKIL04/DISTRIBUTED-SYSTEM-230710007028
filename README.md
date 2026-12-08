# Distributed Matrix Multiplication Using MPI in C-

# KUKIL NATH-  230710007028

A distributed-memory implementation of matrix multiplication ($C_{M \times N} = A_{M \times K} \times B_{K \times N}$) built in C with **Open MPI**. It uses **row-wise domain decomposition**, prints a **live per-rank execution trail**, audits parallel results against a sequential baseline, exports metrics to **CSV**, and generates **scaling charts** in Python.

## 1. Logic & Core Definitions

### Mathematical Definition

Given matrix $A$ of size $M \times K$ and matrix $B$ of size $K \times N$, the product $C = A \times B$ is an $M \times N$ matrix where each element is:

$$C[i][j] = \sum_{k=0}^{K-1} A[i][k] \cdot B[k][j]$$

Total floating-point operations (FLOPs) required: $2 \times M \times K \times N$ (one multiply and one add per inner step).

### Distributed Computing Model (SPMD & Row-Wise Decomposition)

- **SPMD (Single Program, Multiple Data):** Every MPI process executes the same compiled binary (`matrix_mul_mpi`), branching on its rank (`MPI_Comm_rank`). **Rank 0** initializes data, coordinates collectives, and runs the final audit; all ranks compute.
- **Row-Wise Partitioning:** Because each row $i$ of $C$ depends only on row $i$ of $A$ and the full matrix $B$, $A$ is split horizontally across $P$ processes:
  - Base rows per process: $\lfloor M / P \rfloor$
  - Remainder rows ($M \bmod P$): distributed one each to the first $M \bmod P$ ranks.
  - Using `MPI_Scatterv` and `MPI_Gatherv` allows **any** matrix dimension $M$ and **any** process count $P$ (even when $M$ is not divisible by $P$).
- **Cache-Optimized Loop Order (`i-k-j`):** Inner multiplication iterates `i -> k -> j` instead of `i -> j -> k` so elements of $B[k][j]$ and $C[i][j]$ are accessed sequentially in row-major memory, reducing CPU cache misses.

### Performance Metrics

- **MPI Wall Time ($T_{\text{MPI}}$):** Maximum elapsed time across all ranks (`MPI_MAX`), representing the true bottleneck.
- **Compute Time ($T_{\text{comp}}$) & Comm Time ($T_{\text{comm}}$):** Separates arithmetic work from `MPI_Scatterv`, `MPI_Bcast`, and `MPI_Gatherv` overhead.
- **Speedup ($S$):** Ratio of single-core sequential time to parallel MPI time:

  $$S = \frac{T_{\text{seq}}}{T_{\text{MPI}}}$$

- **Parallel Efficiency ($E$):** Percentage of ideal linear speedup achieved per process:

  $$E = \frac{S}{P} \times 100\%$$

- **Throughput (GFLOPS):** Billions of floating-point operations per second:

  $$\text{GFLOPS} = \frac{2 \times M \times K \times N}{T_{\text{MPI}} \times 10^9}$$

---

## 2. Step-by-Step Process Flow

1. **Initialization (`MPI_Init`):** Rank 0 allocates $A(M \times K)$, $B(K \times N)$, and $C(M \times N)$, populating $A$ and $B$ with deterministic random values (`srand(42)`). All ranks compute `sendcounts_A`, `displs_A`, `recvcounts_C`, and `displs_C`.
2. **Synchronization & Live Trail (`MPI_Barrier` + `MPI_Wtime`):** All ranks synchronize at a barrier so `t0` is shared. `LOG_LIVE` prints timestamped rank events with `fflush(stdout)` for real-time terminal visibility.
3. **Distribution (`MPI_Scatterv` + `MPI_Bcast`):**
   - Rank 0 scatters horizontal row strips of $A$ into each rank's `local_A`.
   - Rank 0 broadcasts the full matrix $B$ to all ranks via tree-based `MPI_Bcast`.
4. **Local Computation (`multiply_ikj`):** Each rank computes its assigned strip `local_C` independently with zero inter-worker communication.
5. **Aggregation (`MPI_Gatherv` + `MPI_Reduce`):** All ranks return `local_C` to Rank 0 to assemble $C$. `MPI_Reduce(..., MPI_MAX, 0, ...)` collects the slowest rank's compute, communication, and total times.
6. **Sequential Audit & CSV Export:** Rank 0 runs `multiply_ikj` on 1 core to produce $C_{\text{seq}}$, checks every element (`|C[i] - C_seq[i]| <= 1e-6`), prints `[PASS]` or `[FAIL]`, and optionally appends a row to `results.csv`.

---

## 3. Comparison & Scaling Analysis

### Sequential vs. MPI Row-Wise

| Aspect | Sequential (1 Core) | Distributed MPI (`P` Processes) |
| :--- | :--- | :--- |
| Memory per Process | Holds full $A$, $B$, $C$ | Holds $B$, `local_A` ($1/P$ of $A$), `local_C` ($1/P$ of $C$) on workers |
| Communication Overhead | None | `Scatterv` ($A$), `Bcast` ($B$), `Gatherv` ($C$) |
| Execution Time | $O(M \cdot K \cdot N)$ on 1 core | $O((M \cdot K \cdot N)/P) + T_{\text{comm}}$ |
| Bottleneck | Single-core compute & cache | Network/IPC latency, memory bandwidth, slowest rank |

### Observed Strong-Scaling Results (`1024 x 1024`)

| Processes | Total Time (s) | Compute (s) | Comm (s) | GFLOPS | Speedup | Efficiency | Audit |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.9156 | 0.9045 | 0.0110 | 2.345 | 1.01x | 100.67% | PASS |
| 2 | 0.4640 | 0.4492 | 0.0150 | 4.628 | 1.88x | 93.95% | PASS |
| 4 | 0.2433 | 0.2188 | 0.0275 | 8.825 | 3.43x | 85.68% | PASS |
| 8 | 0.2648 | 0.2453 | 0.1280 | 8.110 | 3.23x | 40.31% | PASS |

### Why Efficiency Decreases as Processes Increase

1. **Problem Size vs. Communication Ratio:** For `1024 x 1024`, total compute finishes in under 1 second. Splitting it further shrinks compute time while `MPI_Bcast` still transfers the full 8 MB matrix $B$ to every rank. On larger matrices (e.g., `2048 x 2048`), compute grows 8x ($O(N^3)$) while data grows only 4x ($O(N^2)$), keeping efficiency higher.
2. **Physical CPU Core Limit (4 to 8 Processes):** Exceeding fast physical cores forces OS context-switching (and scheduling onto slower E-cores on hybrid CPUs). Because `MPI_Gatherv` waits for the slowest rank, one delayed process slows the entire run.
3. **Memory Bandwidth Saturation:** All ranks stream $B$ concurrently from shared RAM/L3 cache, saturating the memory bus at higher process counts.
4. **Amdahl's Law:** Collective synchronization and data packing create fixed serial overhead that limits theoretical maximum speedup.

---

## 4. Setup & Execution Guide

### Prerequisites (Ubuntu)

```bash
sudo apt update
sudo apt install -y build-essential openmpi-bin libopenmpi-dev
```

### Compile

```bash
cd ~/mpi_matrix_mul
mpicc -O2 -Wall -Wextra matrix_mul_mpi.c -o matrix_mul_mpi -lm
```

### Ways to Execute (Different Matrix Sizes & Modes)

```bash
# 1. Small visual test (prints A, B, C + live rank trail; dims <= 10)
mpirun --oversubscribe -np 4 ./matrix_mul_mpi 6 --print

# 2. Medium square matrix (512 x 512)
mpirun --oversubscribe -np 4 ./matrix_mul_mpi 512

# 3. Standard benchmark size (1024 x 1024)
mpirun --oversubscribe -np 4 ./matrix_mul_mpi 1024

# 4. Large matrix (2048 x 2048) with sequential audit skipped for speed
mpirun --oversubscribe -np 4 ./matrix_mul_mpi 2048 --no-verify

# 5. Non-square matrix: A(512 x 1024) * B(1024 x 256) = C(512 x 256)
mpirun --oversubscribe -np 4 ./matrix_mul_mpi 512 1024 256

# 6. Non-divisible row count (e.g., 1000 rows across 6 processes) + CSV export
mpirun --oversubscribe -np 6 ./matrix_mul_mpi 1000 --csv
```

### CLI Flags Summary

| Argument / Flag | Behavior |
| :--- | :--- |
| `[N]` | Sets square dimensions $N \times N$ (default: `512`). |
| `[M] [K] [N]` | Sets rectangular dimensions $A(M \times K) \times B(K \times N)$. |
| `--print` | Prints matrices $A$, $B$, and $C$ to stdout (when all dims $\le 10$). |
| `--no-verify` | Skips Rank 0 sequential multiplication and element-wise audit. |
| `--csv` | Appends run metrics to `results.csv` (creates header if missing). |

---

## 5. CSV Export & Python Performance Analysis

### Automated Scaling Benchmark (`run_benchmark.sh`)

Run a full sweep across `1, 2, 4, 8` processes for any matrix size:

```bash
chmod +x run_benchmark.sh
./run_benchmark.sh 1024    # Test 1024x1024 -> writes results.csv
./run_benchmark.sh 2048    # Compare against 2048x2048
```

### `results.csv` Schema

Each `--csv` run appends one row with 12 columns:

```text
M,K,N,Processes,MPI_Total_s,MPI_Comp_s,MPI_Comm_s,GFLOPS,Seq_s,Speedup,Efficiency_pct,Audit
```

### Visualizing Performance in Python

**Zero-Dependency SVG Plotter (Recommended — no `pip` or `matplotlib` needed):**

```bash
python3 plot_svg.py
xdg-open scaling_report.svg
```

This reads `results.csv` using Python's built-in `csv` module and generates `scaling_report.svg` with side-by-side **Speedup vs. Ideal Linear Speedup** and **Parallel Efficiency (%)** plots.

**Matplotlib PNG Plotter (Optional):**

```bash
sudo apt install -y python3-matplotlib
python3 plot_results.py
```

This generates `scaling_report.png` for embedding directly into reports or slides.
