/*
 * mm_common.h - pieces shared by all the versions.
 * Compile with -DFP32 for single precision (default: double, as in matrixmult.c).
 */
#ifndef MM_COMMON_H
#define MM_COMMON_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __cplusplus
#define restrict __restrict__ /* nvcc compiles C++ */
#endif

#ifdef FP32
typedef float REAL;
#define PREC "FP32"
#else
typedef double REAL;
#define PREC "FP64"
#endif

/* Tile of B kept in cache: BK rows x BJ columns (64 x 512 doubles = 256 KB). */
#ifndef BK
#define BK 64
#endif
#ifndef BJ
#define BJ 512
#endif

static inline double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static inline REAL *mat_alloc(size_t rows, size_t n)
{
    REAL *m = (REAL *)malloc(rows * n * sizeof(REAL));
    if (!m) { fprintf(stderr, "malloc failed (%zu x %zu)\n", rows, n); exit(1); }
    return m;
}

/*
 * Input data. The original program uses 2.0 and 3.0 everywhere, so C is 6n in
 * every cell: a version that mixes up rows or columns still looks correct.
 * Small integers that change with i and j make such errors visible, and all the
 * sums stay exact in both FP32 and FP64. The number of operations is the same.
 */
static inline REAL init_a(size_t i, size_t j) { return (REAL)((3*i + 5*j) % 7); }
static inline REAL init_b(size_t i, size_t j) { return (REAL)((2*i + 3*j) % 5); }

/*
 * Freivalds check: C = A*B implies C*x = A*(B*x) for any vector x.
 * It costs O(n^2) instead of O(n^3). Returns the number of wrong rows.
 */
static inline long mm_check(size_t n, const REAL *a, const REAL *b, const REAL *c)
{
    double *x = (double *)malloc(n * sizeof(double));
    double *bx = (double *)malloc(n * sizeof(double));
    long wrong = 0;
    if (!x || !bx) { fprintf(stderr, "malloc failed\n"); exit(1); }
    srand(12345);
    for (size_t i = 0; i < n; i++) x[i] = rand() % 10;
    for (size_t i = 0; i < n; i++) {
        double s = 0;
        for (size_t j = 0; j < n; j++) s += (double)b[i*n + j] * x[j];
        bx[i] = s;
    }
    for (size_t i = 0; i < n; i++) {
        double l = 0, r = 0;
        for (size_t j = 0; j < n; j++) {
            l += (double)c[i*n + j] * x[j];
            r += (double)a[i*n + j] * bx[j];
        }
        if (l != r) wrong++;
    }
    free(x); free(bx);
    return wrong;
}

/*
 * C += A*B for `rows` rows of A and `kn` rows of B (row length n everywhere).
 * Loop order i-k-j as in matrixmult.c, plus:
 *  - tiles of B (BK x BJ) that stay in cache while all the rows of A use them;
 *  - k unrolled by 4: each c[j] is loaded and stored once for 4 updates.
 */
static inline void mm_kernel(size_t rows, size_t kn, size_t n,
                             const REAL *restrict a, const REAL *restrict b,
                             REAL *restrict c)
{
    for (size_t kk = 0; kk < kn; kk += BK) {
        const size_t kend = kk + BK < kn ? kk + BK : kn;
        for (size_t jj = 0; jj < n; jj += BJ) {
            const size_t jend = jj + BJ < n ? jj + BJ : n;
            for (size_t i = 0; i < rows; i++) {
                REAL *restrict ci = c + i*n;
                size_t k = kk;
                for (; k + 4 <= kend; k += 4) {
                    const REAL a0 = a[i*n + k],     a1 = a[i*n + k + 1];
                    const REAL a2 = a[i*n + k + 2], a3 = a[i*n + k + 3];
                    const REAL *restrict b0 = b + k*n;
                    const REAL *restrict b1 = b0 + n;
                    const REAL *restrict b2 = b1 + n;
                    const REAL *restrict b3 = b2 + n;
                    for (size_t j = jj; j < jend; j++)
                        ci[j] += a0*b0[j] + a1*b1[j] + a2*b2[j] + a3*b3[j];
                }
                for (; k < kend; k++) {
                    const REAL a0 = a[i*n + k];
                    const REAL *restrict b0 = b + k*n;
                    for (size_t j = jj; j < jend; j++)
                        ci[j] += a0*b0[j];
                }
            }
        }
    }
}
#endif
