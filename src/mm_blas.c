/*
 * mm_blas.c - the same product with the library routine GEMM (Intel MKL or OpenBLAS).
 * Usage: OMP_NUM_THREADS=1 ./mm_blas n      (1 thread = library sequential time)
 */
#include "mm_common.h"
#ifdef USE_MKL
#include <mkl.h>
#define LIB "mkl"
#else
#include <cblas.h>
#define LIB "openblas"
#endif

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s n\n", argv[0]); return 1; }
    const size_t n = strtoul(argv[1], NULL, 10);
    const char *th = getenv("OMP_NUM_THREADS");

    double t0 = now();
    REAL *a = mat_alloc(n, n), *b = mat_alloc(n, n), *c = mat_alloc(n, n);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            a[i*n + j] = init_a(i, j);
            b[i*n + j] = init_b(i, j);
            c[i*n + j] = 0;
        }
    double t1 = now();
#ifdef FP32
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0f, a, n, b, n, 0.0f, c, n);
#else
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, a, n, b, n, 0.0, c, n);
#endif
    double t2 = now();
    printf("RES,blas,%s,%s,%zu,%s,%.4f,%.4f,0,%ld\n", LIB, PREC, n, th ? th : "0",
           t1-t0, t2-t1, mm_check(n, a, b, c));
    free(a); free(b); free(c);
    return 0;
}
