/*
 * mm_seq.c - sequential matrix multiplication, used to find the best reference.
 * Usage: ./mm_seq n version
 *   ijk   : textbook order, column access on B (only to show the problem)
 *   ikj   : loop order of the original matrixmult.c
 *   block : ikj + cache tiles + unrolling (mm_kernel in mm_common.h)
 */
#include "mm_common.h"

static void mm_ijk(size_t n, const REAL *a, const REAL *b, REAL *c)
{
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            REAL s = 0;
            for (size_t k = 0; k < n; k++) s += a[i*n + k] * b[k*n + j];
            c[i*n + j] += s;
        }
}

static void mm_ikj(size_t n, const REAL *a, const REAL *b, REAL *c)
{
    for (size_t i = 0; i < n; i++)
        for (size_t k = 0; k < n; k++)
            for (size_t j = 0; j < n; j++)
                c[i*n + j] += a[i*n + k] * b[k*n + j];
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s n ijk|ikj|block\n", argv[0]); return 1; }
    const size_t n = strtoul(argv[1], NULL, 10);
    const char *v = argv[2];

    double t0 = now();
    REAL *a = mat_alloc(n, n), *b = mat_alloc(n, n), *c = mat_alloc(n, n);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            a[i*n + j] = init_a(i, j);
            b[i*n + j] = init_b(i, j);
            c[i*n + j] = 0;
        }
    double t1 = now();
    if      (!strcmp(v, "ijk"))   mm_ijk(n, a, b, c);
    else if (!strcmp(v, "ikj"))   mm_ikj(n, a, b, c);
    else if (!strcmp(v, "block")) mm_kernel(n, n, n, a, b, c);
    else { fprintf(stderr, "unknown version %s\n", v); return 1; }
    double t2 = now();

    /* RES,program,version,precision,n,workers,init_s,multiply_s,comm_s,wrong_rows */
    printf("RES,seq,%s,%s,%zu,1,%.4f,%.4f,0,%ld\n", v, PREC, n, t1-t0, t2-t1, mm_check(n, a, b, c));
    free(a); free(b); free(c);
    return 0;
}
