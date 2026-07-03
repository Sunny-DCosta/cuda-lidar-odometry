#pragma once

#include <cuda_runtime.h>
#include <stddef.h>

/* Grow-only device scratch allocation. The full-sequence odometry loop
 * was paying ~13 cudaMalloc/cudaFree pairs per registration (each on
 * the order of 0.1-1ms of driver time); holding process-lifetime,
 * grow-only buffers at each allocation site removes all of it. Buffers
 * are deliberately never freed -- the driver reclaims them at process
 * exit, and this program registers one sequence per process. Not
 * thread-safe (neither is the rest of the pipeline). */
typedef struct {
    void *ptr;
    size_t cap;
} Scratch;

static inline void *scratch_get(Scratch *s, size_t bytes) {
    if (s->cap < bytes) {
        if (s->ptr) cudaFree(s->ptr);
        s->ptr = NULL;
        s->cap = 0;
        /* Grow by 25% over the request so tiny frame-to-frame size
         * variations don't cause a realloc every pair. */
        size_t grown = bytes + bytes / 4;
        if (cudaMalloc(&s->ptr, grown) != cudaSuccess) return NULL;
        s->cap = grown;
    }
    return s->ptr;
}
