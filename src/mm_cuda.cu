/*
 * mm_cuda.cu - matrix multiplication on the GPU.
 * Usage: ./mm_cuda n version bx by
 *   naive  : one thread per element of C, dot product read from global memory;
 *            bx x by = threads per block
 *   tiled  : square blocks (bx = by = 8, 16 or 32). The block copies one tile of A
 *            and one tile of B to shared memory, then all its threads reuse them
 *   cublas : GEMM of the NVIDIA library (bx and by are ignored)
 */
#include <cublas_v2.h>
#include "mm_common.h"

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) {        \
    fprintf(stderr, "CUDA error line %d: %s\n", __LINE__, cudaGetErrorString(e)); \
    exit(1); } } while (0)

__global__ void mm_naive(int n, const REAL *a, const REAL *b, REAL *c)
{
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;
    REAL s = 0;
    for (int k = 0; k < n; k++)
        s += a[(size_t)i*n + k] * b[(size_t)k*n + j];
    c[(size_t)i*n + j] = s;
}

template <int T>
__global__ void mm_tiled(int n, const REAL *a, const REAL *b, REAL *c)
{
    __shared__ REAL ta[T][T], tb[T][T];
    const int x = threadIdx.x, y = threadIdx.y;
    const int i = blockIdx.y * T + y;
    const int j = blockIdx.x * T + x;
    REAL s = 0;
    for (int kk = 0; kk < n; kk += T) {
        /* each thread loads one element of each tile (0 outside the matrix) */
        ta[y][x] = (i < n && kk + x < n) ? a[(size_t)i*n + kk + x] : 0;
        tb[y][x] = (j < n && kk + y < n) ? b[(size_t)(kk + y)*n + j] : 0;
        __syncthreads();
        for (int k = 0; k < T; k++) s += ta[y][k] * tb[k][x];
        __syncthreads(); /* nobody may overwrite the tiles before all have finished */
    }
    if (i < n && j < n) c[(size_t)i*n + j] = s;
}

int main(int argc, char **argv)
{
    if (argc < 5) { fprintf(stderr, "usage: %s n naive|tiled|cublas bx by\n", argv[0]); return 1; }
    const int n = atoi(argv[1]), bx = atoi(argv[3]), by = atoi(argv[4]);
    const char *v = argv[2];
    const size_t nn = n, bytes = nn * nn * sizeof(REAL);

    double t0 = now();
    REAL *a = mat_alloc(nn, nn), *b = mat_alloc(nn, nn), *c = mat_alloc(nn, nn);
    for (size_t i = 0; i < nn; i++)
        for (size_t j = 0; j < nn; j++) {
            a[i*nn + j] = init_a(i, j);
            b[i*nn + j] = init_b(i, j);
            c[i*nn + j] = 0;
        }
    CHECK(cudaFree(0)); /* creates the CUDA context now, outside the timers */
    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasCreate failed\n"); return 1; }

    double t1 = now();
    REAL *da, *db, *dc;
    CHECK(cudaMalloc(&da, bytes)); CHECK(cudaMalloc(&db, bytes)); CHECK(cudaMalloc(&dc, bytes));
    CHECK(cudaMemcpy(da, a, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(db, b, bytes, cudaMemcpyHostToDevice));

    double t2 = now();
    const dim3 threads(bx, by), blocks((n + bx - 1) / bx, (n + by - 1) / by);
    if (!strcmp(v, "naive")) {
        mm_naive<<<blocks, threads>>>(n, da, db, dc);
    } else if (!strcmp(v, "tiled") && bx == by && (bx == 8 || bx == 16 || bx == 32)) {
        if (bx == 8)       mm_tiled<8><<<blocks, threads>>>(n, da, db, dc);
        else if (bx == 16) mm_tiled<16><<<blocks, threads>>>(n, da, db, dc);
        else               mm_tiled<32><<<blocks, threads>>>(n, da, db, dc);
    } else if (!strcmp(v, "cublas")) {
        /* cuBLAS stores matrices by columns: with row-major data, C = A*B
           is computed as C^T = B^T * A^T, i.e. A and B are swapped */
        const REAL one = 1, zero = 0;
#ifdef FP32
        cublasStatus_t st = cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, db, n, da, n, &zero, dc, n);
#else
        cublasStatus_t st = cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, db, n, da, n, &zero, dc, n);
#endif
        if (st != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublas gemm failed\n"); return 1; }
    } else {
        fprintf(stderr, "unknown version or block shape: %s %d %d\n", v, bx, by);
        return 1;
    }
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize()); /* kernel launches are asynchronous */
    double t3 = now();
    CHECK(cudaMemcpy(c, dc, bytes, cudaMemcpyDeviceToHost));
    double t4 = now();

    /* RES,cuda,version,precision,n,bx x by,init_s,total_s,copy_s,wrong_rows
       total_s = allocation + copies + kernel;  copy_s = everything but the kernel */
    printf("RES,cuda,%s,%s,%d,%dx%d,%.4f,%.4f,%.4f,%ld\n", v, PREC, n, bx, by,
           t1-t0, t4-t1, (t4-t1) - (t3-t2), mm_check(nn, a, b, c));
    cublasDestroy(h);
    CHECK(cudaFree(da)); CHECK(cudaFree(db)); CHECK(cudaFree(dc));
    free(a); free(b); free(c);
    return 0;
}
