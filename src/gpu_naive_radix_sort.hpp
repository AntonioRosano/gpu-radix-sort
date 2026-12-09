#ifndef GPU_NAIVE_RADIX_SORT_HPP
#define GPU_NAIVE_RADIX_SORT_HPP

#include <stddef.h>
#include <stdint.h>

int gpu_naive_lws_valid(unsigned lws);
size_t gpu_naive_radix_sort_temp_bytes(size_t nels, unsigned lws);

// Sorts nels uint32_t keys from d_in into d_out on the GPU (d_in is unchanged).
// If elapsed_ms != NULL, runs 1 warm-up sort first and writes the timed GPU
// sort duration (ms, via cudaEvent_t, excluding malloc/free and copies) to *elapsed_ms.
void radix_sort_gpu_naive(size_t nels, const uint32_t *d_in, uint32_t *d_out,
	unsigned lws, float *elapsed_ms);

#endif
