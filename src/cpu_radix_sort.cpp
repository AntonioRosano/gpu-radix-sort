#include "cpu_radix_sort.hpp"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RADIX_BITS 8u
#define RADIX_BUCKETS (1u << RADIX_BITS)
#define RADIX_MASK (RADIX_BUCKETS - 1u)
#define RADIX_PASSES 4u

static int error(const char *msg)
{
	fprintf(stderr, "%s\n", msg);
	exit(1);
}

size_t radix_sort_temp_bytes(size_t nels)
{
	if (nels <= 1) {
		return 0;
	}
	return nels * sizeof(uint32_t);
}

int radix_sort_has_omp(void)
{
#ifdef _OPENMP
	return 1;
#else
	return 0;
#endif
}

void radix_sort_serial(size_t nels, uint32_t *h_keys)
{
	if (nels <= 1) {
		return;
	}

	uint32_t *h_tmp = (uint32_t *)malloc(nels * sizeof(uint32_t));
	if (!h_tmp) {
		error("malloc failed");
	}

	uint32_t *h_in = h_keys;
	uint32_t *h_out = h_tmp;

	for (unsigned int pass = 0; pass < RADIX_PASSES; ++pass) {
		unsigned int shift = pass * RADIX_BITS;
		size_t count[RADIX_BUCKETS];
		size_t offset[RADIX_BUCKETS];

		memset(count, 0, sizeof(count));

		// 1. Histogram: count occurrences of each 8-bit digit.
		for (size_t i = 0; i < nels; ++i) {
			unsigned int bucket = (h_in[i] >> shift) & RADIX_MASK;
			++count[bucket];
		}

		// 2. Exclusive prefix sum: starting write position for each bucket.
		size_t sum = 0;
		for (unsigned int b = 0; b < RADIX_BUCKETS; ++b) {
			offset[b] = sum;
			sum += count[b];
		}

		// 3. Stable scatter: place each key and advance its bucket cursor.
		for (size_t i = 0; i < nels; ++i) {
			uint32_t key = h_in[i];
			unsigned int bucket = (key >> shift) & RADIX_MASK;
			h_out[offset[bucket]++] = key;
		}

		// Ping-pong buffers for the next pass (4 passes -> result ends in h_keys).
		uint32_t *h_swap = h_in;
		h_in = h_out;
		h_out = h_swap;
	}

	free(h_tmp);
}

void radix_sort_omp(size_t nels, uint32_t *h_keys)
{
	(void)nels;
	(void)h_keys;
}
