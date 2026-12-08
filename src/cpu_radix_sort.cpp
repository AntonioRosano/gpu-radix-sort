#include "cpu_radix_sort.hpp"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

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
	if (nels > SIZE_MAX / sizeof(uint32_t)) {
		error("nels too large");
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

#ifdef _OPENMP
void radix_sort_omp(size_t nels, uint32_t *h_keys)
{
	if (nels <= 1) {
		return;
	}
	if (nels > SIZE_MAX / sizeof(uint32_t)) {
		error("nels too large");
	}

	uint32_t *h_tmp = (uint32_t *)malloc(nels * sizeof(uint32_t));
	if (!h_tmp) {
		error("malloc failed");
	}

	int max_threads = omp_get_max_threads();
	if (max_threads < 1) {
		max_threads = 1;
	}

	size_t table_nels = (size_t)max_threads * RADIX_BUCKETS;
	size_t *h_counts = (size_t *)malloc(table_nels * sizeof(size_t));
	size_t *h_offsets = (size_t *)malloc(table_nels * sizeof(size_t));
	if (!h_counts || !h_offsets) {
		free(h_counts);
		free(h_offsets);
		free(h_tmp);
		error("malloc failed");
	}

	uint32_t *h_in = h_keys;
	uint32_t *h_out = h_tmp;

	#pragma omp parallel
	{
		int tid = omp_get_thread_num();
		int nthreads = omp_get_num_threads();

		// Contiguous slice [start, end) assigned to thread tid.
		size_t chunk = (nels + (size_t)nthreads - 1) / (size_t)nthreads;
		size_t start = (size_t)tid * chunk;
		size_t end = start + chunk;
		if (start > nels) {
			start = nels;
		}
		if (end > nels) {
			end = nels;
		}

		size_t *my_count = h_counts + (size_t)tid * RADIX_BUCKETS;
		size_t *my_offset = h_offsets + (size_t)tid * RADIX_BUCKETS;

		for (unsigned int pass = 0; pass < RADIX_PASSES; ++pass) {
			unsigned int shift = pass * RADIX_BITS;
			memset(my_count, 0, RADIX_BUCKETS * sizeof(size_t));

			// 1. Local histogram for this thread's slice.
			for (size_t i = start; i < end; ++i) {
				unsigned int bucket = (h_in[i] >> shift) & RADIX_MASK;
				++my_count[bucket];
			}

			#pragma omp barrier

			// 2. Column-major exclusive prefix sum over (bucket, thread).
			#pragma omp single
			{
				size_t sum = 0;
				for (unsigned int b = 0; b < RADIX_BUCKETS; ++b) {
					for (int t = 0; t < nthreads; ++t) {
						size_t idx = (size_t)t * RADIX_BUCKETS + b;
						h_offsets[idx] = sum;
						sum += h_counts[idx];
					}
				}
			}

			// 3. Stable parallel scatter using private per-thread offsets.
			for (size_t i = start; i < end; ++i) {
				uint32_t key = h_in[i];
				unsigned int bucket = (key >> shift) & RADIX_MASK;
				h_out[my_offset[bucket]++] = key;
			}

			#pragma omp barrier

			// Ping-pong buffers before the next pass.
			#pragma omp single
			{
				uint32_t *h_swap = h_in;
				h_in = h_out;
				h_out = h_swap;
			}
		}
	}

	free(h_counts);
	free(h_offsets);
	free(h_tmp);
}
#else
void radix_sort_omp(size_t nels, uint32_t *h_keys)
{
	radix_sort_serial(nels, h_keys);
}
#endif
