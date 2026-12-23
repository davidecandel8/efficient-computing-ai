#include "kernels.h"

void gemm_tiled(const float *a, const float *b, float *c,
                size_t m, size_t n, size_t k, size_t tile) {
    /* TODO 6 — Tiled GEMM
       Arguments/layout: same A[M,K] * B[K,N] -> C[M,N] as gemm_scalar;
       tile is the positive tile width. Divide the i, j, and reduction q
       ranges into blocks. Clamp the final block in each dimension to M, N,
       or K (for example with min(block_start+tile, dimension)). This keeps
       a smaller working set active and can improve data reuse.
       Pseudocode:
         for ii in blocks of tile over M:
           for jj in blocks of tile over N:
             for qq in blocks of tile over K:
               for i in ii .. min(ii+tile,M):
                 for j in jj .. min(jj+tile,N):
                   for q in qq .. min(qq+tile,K):
                     accumulate a[i*K+q]*b[q*N+j] into c[i*N+j]
       Initialize C to zero before these accumulation loops. Compare tiles
       4, 8, 16, and 32. */
    /* The placeholder does not read these inputs/options yet. The casts
       suppress unused-parameter warnings; remove them when implementing. */
    (void)a;
    (void)b;
    (void)k;
    (void)tile;
    // Inizializza l’output: dopo useremo +=.
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            C[i * N + j] = 0.0f;
        }
    }

    for (size_t ii = 0; ii < M; ii += T) {
        for (size_t jj = 0; jj < N; jj += T) {
            for (size_t kk = 0; kk < K; kk += T) {

                size_t i_end = (ii + T < M) ? ii + T : M;
                size_t j_end = (jj + T < N) ? jj + T : N;
                size_t k_end = (kk + T < K) ? kk + T : K;

                for (size_t i = ii; i < i_end; ++i) {
                    for (size_t k = kk; k < k_end; ++k) {
                        float a = A[i * K + k];

                        for (size_t j = jj; j < j_end; ++j) {
                            C[i * N + j] += a * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}
