/*
 * bandwidth.c - memory bandwidth, needed for the roofline model.
 * Usage: OMP_NUM_THREADS=8 ./bandwidth
 * Same kernel as the STREAM triad, on arrays much larger than the caches.
 */
#include <omp.h>
#include "mm_common.h"

#define N 80000000UL /* 640 MB per array */

int main(void)
{
    double *x = (double *)malloc(N * sizeof(double));
    double *y = (double *)malloc(N * sizeof(double));
    double *z = (double *)malloc(N * sizeof(double));
    double best = 1e30;
    if (!x || !y || !z) { fprintf(stderr, "malloc failed\n"); return 1; }

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; i++) { x[i] = 0; y[i] = 1; z[i] = 2; }

    for (int r = 0; r < 10; r++) {
        double t = now();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; i++) x[i] = y[i] + 3.0 * z[i];
        t = now() - t;
        if (t < best) best = t;
    }
    /* 3 x 8 bytes per element; x is used so that the loop cannot be removed */
    printf("BW,%d,%.2f,GB/s,%s\n", omp_get_max_threads(), 24e-9 * N / best,
           x[N/2] == 7.0 ? "ok" : "wrong");
    free(x); free(y); free(z);
    return 0;
}
