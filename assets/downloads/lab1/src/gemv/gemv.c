#include "kernels.h"

void gemv_scalar(const float *a, const float *x, float *y, size_t m, size_t k) {
    /* TODO 3 — Scalar GEMV
       Arguments: a is row-major A[M,K], x has K elements, and y has M
       writable elements. Each result is the dot product of one matrix row
       with x: y[i] = sum(j=0..K-1) A[i,j] * x[j].
       Pseudocode:
         for i = 0 .. M-1:
             sum = 0
             for j = 0 .. K-1: sum += a[i*K+j] * x[j]
             y[i] = sum */
    /* The placeholder does not read these inputs/dimensions yet. The casts
       suppress unused-parameter warnings; remove them when implementing. */
    (void)a;
    (void)x;
    (void)k;
    for (size_t i = 0; i < m; ++i) { // OUTER LOOP lungo le righe (seleziona una riga)
        float sum = 0.0f; //accumulatore del valore di una riga di A per una colonna di X

        for (size_t j = 0; j < k; ++j) { // INNER LOOP lungo le colonne (scorre gli elem della riga)
            sum += A[i * K + j] * x[j];
        }

        y[i] = sum;
    }
    
}

// la matrice A in memoria è salvata come un vettore unidimensionale
//i * K salta le righe precedenti; + j raggiunge la colonna desiderata.
// ES riga 1 colonna 2
// A[1 * 3 + 2] salta la riga 0 (3 elementi) e seleziona l elemento 2 
// = A[5] = 6
