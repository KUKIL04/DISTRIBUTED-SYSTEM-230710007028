#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LOG_LIVE(rank, t0, fmt, ...)                                      \
    do {                                                                  \
        printf("[t +%7.4fs][Rank %2d] " fmt "\n", MPI_Wtime() - (t0),     \
               (rank), ##__VA_ARGS__);                                    \
        fflush(stdout);                                                   \
    } while (0)

static void print_matrix(const char *name, const double *Mat, int rows, int cols) {
    printf("\n--- %s (%dx%d) ---\n", name, rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            printf("%8.2f ", Mat[i * cols + j]);
        }
        printf("\n");
    }
}

static void multiply_ikj(const double *A, const double *B, double *C,
                         int rows_a, int cols_a, int cols_b) {
    for (int i = 0; i < rows_a; i++) {
        for (int k = 0; k < cols_a; k++) {
            double a_ik = A[i * cols_a + k];
            for (int j = 0; j < cols_b; j++) {
                C[i * cols_b + j] += a_ik * B[k * cols_b + j];
            }
        }
    }
}

static void append_csv(const char *filename, int M, int K, int N, int procs,
                       double total_t, double comp_t, double comm_t,
                       double gflops, double seq_t, double speedup,
                       double eff, const char *status) {
    FILE *fp = fopen(filename, "r");
    int exists = (fp != NULL);
    if (fp) fclose(fp);

    fp = fopen(filename, "a");
    if (!fp) {
        fprintf(stderr, "Warning: could not open %s for writing.\n", filename);
        return;
    }
    if (!exists) {
        fprintf(fp, "M,K,N,Processes,MPI_Total_s,MPI_Comp_s,MPI_Comm_s,"
                    "GFLOPS,Seq_s,Speedup,Efficiency_pct,Audit\n");
    }
    fprintf(fp, "%d,%d,%d,%d,%.6f,%.6f,%.6f,%.3f,%.6f,%.3f,%.2f,%s\n",
            M, K, N, procs, total_t, comp_t, comm_t, gflops, seq_t,
            speedup, eff, status);
    fclose(fp);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int dims[3] = {512, 512, 512};
    int dim_count = 0;
    int do_print = 0;
    int do_verify = 1;
    int do_csv = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--print") == 0) {
            do_print = 1;
        } else if (strcmp(argv[i], "--no-verify") == 0) {
            do_verify = 0;
        } else if (strcmp(argv[i], "--csv") == 0) {
            do_csv = 1;
        } else {
            int val = atoi(argv[i]);
            if (val > 0 && dim_count < 3) {
                dims[dim_count++] = val;
            }
        }
    }

    int M = dims[0];
    int K = (dim_count == 1) ? dims[0] : dims[1];
    int N = (dim_count == 1) ? dims[0] : dims[2];

    if (rank == 0) {
        printf("============================================================\n");
        printf("  Distributed Matrix Multiplication (MPI Row-Wise)\n");
        printf("  A(%dx%d) x B(%dx%d) = C(%dx%d)  |  MPI Processes: %d\n",
               M, K, K, N, M, N, size);
        printf("============================================================\n");
        fflush(stdout);
    }

    int *sendcounts_A = malloc(size * sizeof(int));
    int *displs_A     = malloc(size * sizeof(int));
    int *recvcounts_C = malloc(size * sizeof(int));
    int *displs_C     = malloc(size * sizeof(int));
    int *row_counts   = malloc(size * sizeof(int));
    int *row_starts   = malloc(size * sizeof(int));

    int base_rows = M / size;
    int extra_rows = M % size;
    int offset = 0;
    for (int r = 0; r < size; r++) {
        row_counts[r]   = base_rows + (r < extra_rows ? 1 : 0);
        row_starts[r]   = offset;
        sendcounts_A[r] = row_counts[r] * K;
        displs_A[r]     = offset * K;
        recvcounts_C[r] = row_counts[r] * N;
        displs_C[r]     = offset * N;
        offset += row_counts[r];
    }

    int local_rows = row_counts[rank];
    int my_start = row_starts[rank];
    int my_end = my_start + local_rows - 1;

    double *A = NULL;
    double *B = malloc((size_t)K * N * sizeof(double));
    double *C = NULL;
    double *C_seq = NULL;

    double *local_A = (local_rows > 0) ? malloc((size_t)local_rows * K * sizeof(double)) : NULL;
    double *local_C = (local_rows > 0) ? calloc((size_t)local_rows * N, sizeof(double)) : NULL;

    if (rank == 0) {
        A = malloc((size_t)M * K * sizeof(double));
        C = calloc((size_t)M * N, sizeof(double));
        if (do_verify) {
            C_seq = calloc((size_t)M * N, sizeof(double));
        }

        srand(42);
        for (int i = 0; i < M * K; i++) A[i] = (double)((rand() % 9) + 1);
        for (int i = 0; i < K * N; i++) B[i] = (double)((rand() % 9) + 1);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    if (rank == 0) {
        LOG_LIVE(rank, t0, "Initialized A(%dx%d) and B(%dx%d). Distributing...", M, K, K, N);
    }

    if (local_rows > 0) {
        LOG_LIVE(rank, t0, "Assigned rows [%d .. %d] (%d rows).", my_start, my_end, local_rows);
    } else {
        LOG_LIVE(rank, t0, "Assigned 0 rows (idle worker, M < processes).");
    }

    double t_comm_start = MPI_Wtime();
    MPI_Scatterv(A, sendcounts_A, displs_A, MPI_DOUBLE,
                 local_A, local_rows * K, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(B, K * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double t_comm_dist = MPI_Wtime() - t_comm_start;

    LOG_LIVE(rank, t0, "Data received (Scatterv + Bcast). Computing local C...");

    double t_comp_start = MPI_Wtime();
    if (local_rows > 0) {
        multiply_ikj(local_A, B, local_C, local_rows, K, N);
    }
    double t_comp = MPI_Wtime() - t_comp_start;

    LOG_LIVE(rank, t0, "Computation complete in %.4fs. Sending rows back...", t_comp);

    double t_gather_start = MPI_Wtime();
    MPI_Gatherv(local_C, local_rows * N, MPI_DOUBLE,
                C, recvcounts_C, displs_C, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double t_comm_gather = MPI_Wtime() - t_gather_start;

    double t_total_mpi = MPI_Wtime() - t0;
    double t_comm_total = t_comm_dist + t_comm_gather;

    double max_comp = 0.0, max_comm = 0.0, max_total = 0.0;
    MPI_Reduce(&t_comp, &max_comp, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comm_total, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_total_mpi, &max_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        LOG_LIVE(rank, t0, "All rows gathered into matrix C.");

        if (do_print && M <= 10 && K <= 10 && N <= 10) {
            print_matrix("Matrix A", A, M, K);
            print_matrix("Matrix B", B, K, N);
            print_matrix("Matrix C (MPI)", C, M, N);
        } else if (do_print) {
            printf("\n[Note] --print skipped because dimensions exceed 10.\n");
        }

        double t_seq = 0.0, max_err = 0.0, speedup = 0.0, efficiency = 0.0;
        int mismatches = 0;
        const char *status = "SKIPPED";

        if (do_verify) {
            printf("\nRunning sequential reference on Rank 0 for audit...\n");
            fflush(stdout);
            double t_seq_start = MPI_Wtime();
            multiply_ikj(A, B, C_seq, M, K, N);
            t_seq = MPI_Wtime() - t_seq_start;

            for (int i = 0; i < M * N; i++) {
                double err = fabs(C[i] - C_seq[i]);
                if (err > max_err) max_err = err;
                if (err > 1e-6) mismatches++;
            }
            speedup = t_seq / max_total;
            efficiency = (speedup / size) * 100.0;
            status = (mismatches == 0) ? "PASS" : "FAIL";
        }

        double gflops = (2.0 * (double)M * (double)K * (double)N) / (max_total * 1e9);

        printf("\n==================== PERFORMANCE REPORT ====================\n");
        printf("  MPI Total Wall Time      : %.6f s\n", max_total);
        printf("  MPI Max Compute Time     : %.6f s\n", max_comp);
        printf("  MPI Max Comm Time        : %.6f s\n", max_comm);
        printf("  Throughput               : %.3f GFLOPS\n", gflops);
        if (do_verify) {
            printf("  Sequential Time (1 core) : %.6f s\n", t_seq);
            printf("  Speedup                  : %.2fx\n", speedup);
            printf("  Parallel Efficiency      : %.2f%%\n", efficiency);
            printf("---------------------- AUDIT RESULT ------------------------\n");
            printf("  Max Absolute Error       : %.3e\n", max_err);
            printf("  Mismatched Elements      : %d / %d\n", mismatches, M * N);
            printf("  Status                   : [%s]\n", status);
        }
        printf("============================================================\n");

        if (do_csv) {
            append_csv("results.csv", M, K, N, size, max_total, max_comp,
                       max_comm, gflops, t_seq, speedup, efficiency, status);
            printf("Appended metrics to results.csv\n");
        }
    }

    free(sendcounts_A);
    free(displs_A);
    free(recvcounts_C);
    free(displs_C);
    free(row_counts);
    free(row_starts);
    free(B);
    free(local_A);
    free(local_C);
    if (rank == 0) {
        free(A);
        free(C);
        free(C_seq);
    }

    MPI_Finalize();
    return 0;
}
