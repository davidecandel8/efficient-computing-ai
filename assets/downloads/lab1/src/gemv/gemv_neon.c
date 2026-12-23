#include "kernels.h"
#include <arm_neon.h>

void gemv_neon(const float *a, const float *x, float *y, size_t m, size_t k) {
    /* TODO 4 — NEON GEMV
       Arguments and result layout are the same as gemv_scalar: row-major
       A[M,K], vector x[K], and output y[M]. For each row, multiply groups of
       four A values and x values and accumulate in a float32x4_t; horizontally
       sum its four lanes, then include any K%4 remaining columns.
       Pseudocode:
         for each row i:
             vector_sum = [0,0,0,0]; j = 0
             while j+4 <= K: vector_sum += load4(Arow+j) * load4(x+j); j += 4
             sum = horizontal_sum(vector_sum)
             while j < K: sum += Arow[j] * x[j]; j += 1
             y[i] = sum */
    /* The placeholder does not read these inputs/dimensions yet. The casts
       suppress unused-parameter warnings; remove them when implementing. */
    (void)a;
    (void)x;
    (void)k;

    // mantiene il ciclo sulle righe, ma elabora quattro colonne alla volta:
    for (size_t i = 0; i < M; ++i) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        size_t j = 0;

        //loop da 4 colonne alla volta
        for (; K - j >= 4; j += 4) {
            float32x4_t va = vld1q_f32(A + i * K + j); //carichi 4 elem di A
            float32x4_t vx = vld1q_f32(x + j); // carichi 4 elem di X

            // moltiplica un elemento con il suo corrispettivo e li aggiunge nell accumulatore da 4
            acc = vfmaq_f32(acc, va, vx); 
        }

        float sum = vaddvq_f32(acc); //somma dei valori dell accumulatore

        //per aggiungere gli eventuali residui fuori dai gruppi da 4
        for (; j < K; ++j) {
            sum += A[i * K + j] * x[j];
        }

        y[i] = sum;
    }
}


