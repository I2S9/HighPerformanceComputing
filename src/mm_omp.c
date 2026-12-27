/*
 * mm_omp.c - OpenMP matrix multiplication.
 * Usage: OMP_NUM_THREADS=8 OMP_SCHEDULE=static ./mm_omp n version
 *   ikj   : "parallel for" on the i loop of the original code
 *   block : "parallel for" on groups of ROWS rows, each one computed by mm_kernel
 * No race condition: B and A are only read, and each thread writes its own rows of C.
 */
#include <omp.h>
#include "mm_common.h"

#ifndef ROWS
#define ROWS 40 /* rows of C per loop iteration in the block version */
#endif

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s n ikj|block\n", argv[0]); return 1; }
    const size_t n = strtoul(argv[1], NULL, 10);
    const char *v = argv[2];
    const int block = !strcmp(v, "block");
    if (!block && strcmp(v, "ikj")) { fprintf(stderr, "unknown version %s\n", v); return 1; }

    double t0 = now();
    REAL *a = mat_alloc(n, n), *b = mat_alloc(n, n), *c = mat_alloc(n, n);
    /* first touch: each page is placed near the thread that initializes it */
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            a[i*n + j] = init_a(i, j);
            b[i*n + j] = init_b(i, j);
            c[i*n + j] = 0;
        }
    double t1 = now();
    if (block) {
        #pragma omp parallel for schedule(runtime)
        for (size_t i = 0; i < n; i += ROWS) {
            const size_t rows = i + ROWS < n ? ROWS : n - i;
            mm_kernel(rows, n, n, a + i*n, b, c + i*n);
        }
    } else {
        #pragma omp parallel for schedule(runtime)
        for (size_t i = 0; i < n; i++)
            for (size_t k = 0; k < n; k++)
                for (size_t j = 0; j < n; j++)
                    c[i*n + j] += a[i*n + k] * b[k*n + j];
    }
    double t2 = now();

    printf("RES,omp,%s,%s,%zu,%d,%.4f,%.4f,0,%ld\n", v, PREC, n, omp_get_max_threads(),
           t1-t0, t2-t1, mm_check(n, a, b, c));
    free(a); free(b); free(c);
    return 0;
}
