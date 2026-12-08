#!/bin/bash
set -e

SIZE=${1:-1024}
rm -f results.csv

echo "Running MPI Scaling Benchmark for ${SIZE}x${SIZE}..."
for P in 1 2 4 8; do
    echo ""
    echo ">>> Testing with $P MPI process(es)..."
    mpirun --oversubscribe -np "$P" ./matrix_mul_mpi "$SIZE" --csv
done

echo ""
echo "=== Saved results.csv ==="
column -t -s',' results.csv
