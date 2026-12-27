/*
 * mm_mpi.c - MPI matrix multiplication, rows of the matrices split among processes.
 * Usage: mpirun -np 8 ./mm_mpi n version
 *   bcast : every process gets its rows of A and a full copy of B (MPI_Bcast)
 *   ring  : B is split too. At each of the P steps a process multiplies with the
 *           rows of B it owns, then passes them to its neighbour. Memory per
 *           process is 4n^2/P (A, C, B and a receive buffer) instead of n^2 + 2n^2/P.
 * Rank 0 owns the full matrices at the start and at the end, as in the original.
 */
#include <mpi.h>
#include "mm_common.h"

#ifdef FP32
#define MPI_REAL_T MPI_FLOAT
#else
#define MPI_REAL_T MPI_DOUBLE
#endif

/* Rows are the counting unit of all messages: n*n does not have to fit in an int. */
static size_t first_row(size_t n, int p, int r) { return n / p * r + ((size_t)r < n % p ? (size_t)r : n % p); }

int main(int argc, char **argv)
{
    int rank, np;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &np);
    const size_t n = argc > 2 ? strtoul(argv[1], NULL, 10) : 0;
    const int ring = argc > 2 && !strcmp(argv[2], "ring");
    if (n < (size_t)np || (!ring && strcmp(argv[2], "bcast"))) {
        if (rank == 0) fprintf(stderr, "usage: mm_mpi n bcast|ring   (n >= processes)\n");
        MPI_Finalize();
        return 1;
    }

    MPI_Datatype row;
    MPI_Type_contiguous((int)n, MPI_REAL_T, &row);
    MPI_Type_commit(&row);

    int *cnt = malloc(np * sizeof(int)), *dsp = malloc(np * sizeof(int)), maxrows = 0;
    for (int r = 0; r < np; r++) {
        dsp[r] = (int)first_row(n, np, r);
        cnt[r] = (int)first_row(n, np, r + 1) - dsp[r];
        if (cnt[r] > maxrows) maxrows = cnt[r];
    }
    const size_t rows = cnt[rank];

    double t0 = now();
    REAL *a = NULL, *b = NULL, *c = NULL;
    if (rank == 0) {
        a = mat_alloc(n, n); b = mat_alloc(n, n); c = mat_alloc(n, n);
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) {
                a[i*n + j] = init_a(i, j);
                b[i*n + j] = init_b(i, j);
                c[i*n + j] = 0; /* touches the pages before the timed part */
            }
    }
    REAL *la = mat_alloc(rows, n), *lc = mat_alloc(rows, n);
    REAL *lb = NULL, *nb = NULL;
    if (ring) { lb = mat_alloc(maxrows, n); nb = mat_alloc(maxrows, n); }
    else      { lb = rank == 0 ? b : mat_alloc(n, n); }
    memset(la, 0, rows * n * sizeof(REAL));
    memset(lc, 0, rows * n * sizeof(REAL));

    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = now(), comm = 0, tc = now();
    MPI_Scatterv(a, cnt, dsp, row, la, (int)rows, row, 0, MPI_COMM_WORLD);
    if (ring) MPI_Scatterv(b, cnt, dsp, row, lb, (int)rows, row, 0, MPI_COMM_WORLD);
    else      MPI_Bcast(lb, (int)n, row, 0, MPI_COMM_WORLD);
    comm += now() - tc;

    if (ring) {
        const int left = (rank + np - 1) % np, right = (rank + 1) % np;
        for (int s = 0; s < np; s++) {
            const int owner = (rank + s) % np; /* whose rows of B are in lb now */
            mm_kernel(rows, cnt[owner], n, la + dsp[owner], lb, lc);
            if (s < np - 1) {
                const int next = (owner + 1) % np;
                tc = now();
                MPI_Sendrecv(lb, cnt[owner], row, left, 0, nb, cnt[next], row, right, 0,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                comm += now() - tc;
                REAL *t = lb; lb = nb; nb = t;
            }
        }
    } else {
        mm_kernel(rows, n, n, la, lb, lc);
    }

    tc = now();
    MPI_Gatherv(lc, (int)rows, row, c, cnt, dsp, row, 0, MPI_COMM_WORLD);
    comm += now() - tc;
    double t2 = now(), commmax;
    /* comm_s = largest time in MPI calls; it includes the wait for slower processes */
    MPI_Reduce(&comm, &commmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("RES,mpi,%s,%s,%zu,%d,%.4f,%.4f,%.4f,%ld\n", argv[2], PREC, n, np,
               t1-t0, t2-t1, commmax, mm_check(n, a, b, c));
        free(a); free(c);
        if (ring) free(b);
    }
    free(lb); free(nb); free(la); free(lc); free(cnt); free(dsp);
    MPI_Type_free(&row);
    MPI_Finalize();
    return 0;
}
