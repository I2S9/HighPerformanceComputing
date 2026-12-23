# Matrix multiplication with OpenMP, MPI and CUDA

Final project of the High Performance Computing course, University of Genoa, 2026/2027 (9 credits).

The goal is to parallelise the matrix multiplication program given by the professor with OpenMP, MPI and CUDA, and to measure and explain the performance of each version.

## Starting point

`matrixmult.c` is the original sequential program, not modified. It computes C = A x B for two 5000 x 5000 matrices of doubles and writes a part of C to `mat-res.txt`.

```
icx -O3 -xHost matrixmult.c -o matrixmult
./matrixmult
```
