#ifndef GPU_OPT_RADIX_SORT_HPP
#define GPU_OPT_RADIX_SORT_HPP

#include <stddef.h>
#include <stdint.h>

int gpu_opt_lws_valid(unsigned lws);
int gpu_opt_radix_bits_valid(unsigned radix_bits);
size_t gpu_opt_radix_sort_temp_bytes(size_t nels, unsigned lws, unsigned radix_bits);

// Sorts nels uint32_t keys from d_in into d_out on the GPU (d_in is unchanged)
// using Reduce-then-Scan LSD Radix Sort with radix_bits in {4, 8}.
// If elapsed_ms != NULL, runs 1 warm-up sort first and writes the timed GPU
// sort duration (ms, via cudaEvent_t, excluding malloc/free and copies) to *elapsed_ms.
void radix_sort_gpu_opt(size_t nels, const uint32_t *d_in, uint32_t *d_out,
	unsigned lws, unsigned radix_bits, float *elapsed_ms);

#endif
