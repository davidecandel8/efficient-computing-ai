#include "kernels.h"
#include <arm_neon.h>
#include <stddef.h>


void vector_add_neon(const float *a, const float *b, float *y, size_t n) {
    /* TODO 2 — NEON vector addition
       Arguments: a and b are read-only FP32 arrays of n elements; y is the
       writable FP32 result array. A NEON vector holds four FP32 values.
       Use vld1q_f32 to load, vaddq_f32 to add, and vst1q_f32 to store four
       elements per iteration. Then process any remaining elements scalarly.
       Pseudocode:
         i = 0
         while i + 4 <= n:
             va = load4(a+i); vb = load4(b+i); store4(y+i, va+vb)
             i += 4
         while i < n: y[i] = a[i] + b[i]; i += 1 */
    /* The placeholder does not read a or b yet. These casts mark the
       parameters as intentionally unused so the compiler does not warn. */
    size_t i = 0;

    // Somma quattro coppie di elementi per iterazione.
    for (; n - i >= 4; i += 4) {
        float32x4_t va = vld1q_f32(a + i); //load
        float32x4_t vb = vld1q_f32(b + i);

        float32x4_t result = vaddq_f32(va, vb); //add corresponding lanes (posizioni del vettore)

        vst1q_f32(y + i, result); //store
    }

    // Somma gli eventuali elementi rimasti.
    for (; i < n; ++i) {
        y[i] = a[i] + b[i];
    }
}

