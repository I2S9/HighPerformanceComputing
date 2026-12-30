# Matrix multiplication with OpenMP, MPI and CUDA

Final project of the High Performance Computing course, University of Genoa, 2026/2027 (9 credits).

The goal is to parallelise the matrix multiplication program given by the professor with OpenMP, MPI and CUDA, and to measure and explain the performance of each version.

## Starting point

`matrixmult.c` is the original sequential program, not modified. It computes C = A x B for two 5000 x 5000 matrices of doubles and writes a part of C to `mat-res.txt`.

```
icx -O3 -xHost matrixmult.c -o matrixmult
./matrixmult
```

## Sequential version

`src/mm_seq.c` contains three versions of the same computation, to find the best sequential time:

- `ijk`: textbook loop order, slow because it reads B by columns
- `ikj`: loop order of the original program
- `block`: `ikj` with cache tiles and loop unrolling

```
cd src
icx -O3 -xHost mm_seq.c -o mm_seq
./mm_seq 5000 block
```

Add `-DFP32` to compile in single precision. Each run checks its own result: the last number printed is the count of wrong rows and must be 0.

## OpenMP version

`src/mm_omp.c` has two versions: `ikj` (parallel loop on the rows of the original code) and `block` (groups of rows computed with the optimised kernel).

```
cd src
icx -O3 -xHost -qopenmp mm_omp.c -o mm_omp
OMP_NUM_THREADS=8 OMP_SCHEDULE=dynamic OMP_PLACES=cores OMP_PROC_BIND=spread ./mm_omp 5000 block
```

## MPI version

`src/mm_mpi.c` shares the rows among the processes. `bcast` sends a full copy of B to every process; `ring` splits B too and moves its pieces from one process to the next.

```
cd src
mpiicx -O3 -xHost mm_mpi.c -o mm_mpi
mpirun -np 8 ./mm_mpi 5000 ring
```

## CUDA version

`src/mm_cuda.cu` has three versions: `naive` (one thread per element of C), `tiled` (tiles of A and B in shared memory) and `cublas` (NVIDIA library). The last two arguments are the block size.

```
cd src
nvcc -O3 -arch=sm_75 mm_cuda.cu -o mm_cuda -lcublas
./mm_cuda 5000 tiled 16 16
```

All the GPU measurements are done by `notebooks/mm_cuda.ipynb` on Google Colab with a T4 GPU. The notebook contains its own copy of the source files.

## Measurements on the workstation

`src/run_lab.sh` compiles and measures everything that runs on the CPU: sequential, OpenMP, MPI and the Intel MKL library (`src/mm_blas.c`). It also measures the memory bandwidth (`src/bandwidth.c`).

```
source /opt/intel/oneapi/setvars.sh
cd src
nohup bash run_lab.sh > lab.log 2>&1 &
```

The results are written to `src/results_lab/`. If the script stops, the same command continues from the last finished run.

## Report

The report is in `report/report.tex`. To build the PDF, run this command twice:

```
cd report
pdflatex report.tex
```
