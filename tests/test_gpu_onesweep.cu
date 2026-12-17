#include "gpu_onesweep_radix_sort.hpp"

#include <algorithm>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void checkCuda(cudaError_t err, const char *msg)
{
	if (err != cudaSuccess) {
		fprintf(stderr, "CUDA error %s: %d - %s\n", msg, err,
			cudaGetErrorString(err));
		exit(1);
	}
}

static uint32_t xorshift32(uint32_t *state)
{
	uint32_t x = *state;
	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	*state = x;
	return x;
}

static void fill_dist(size_t nels, uint32_t *h_buf, int dist)
{
	uint32_t rng = 0xCAFEBABEu + (uint32_t)nels + (uint32_t)dist;
	for (size_t i = 0; i < nels; ++i) {
		switch (dist) {
		case 0: // uniform random
			h_buf[i] = xorshift32(&rng);
			break;
		case 1: // pre-sorted
			h_buf[i] = (uint32_t)i;
			break;
		case 2: // reverse-sorted
			h_buf[i] = (uint32_t)(nels - 1 - i);
			break;
		case 3: // duplicate-heavy
			h_buf[i] = xorshift32(&rng) & 0xFu;
			break;
		case 4: // all-equal
			h_buf[i] = 0xDEADBEEFu;
			break;
		default: // extremes (0 and UINT32_MAX)
			h_buf[i] = (xorshift32(&rng) & 1u) ? UINT32_MAX : 0u;
			break;
		}
	}
}

static int verify(size_t nels, const uint32_t *h_got, const uint32_t *h_ref,
	const char *label, unsigned lws, int dist)
{
	for (size_t i = 0; i < nels; ++i) {
		if (h_got[i] != h_ref[i]) {
			fprintf(stderr,
				"FAIL %s (nels=%zu, lws=%u, dist=%d) mismatch @ %zu: %u != %u\n",
				label, nels, lws, dist, i, h_got[i], h_ref[i]);
			return 1;
		}
	}
	return 0;
}

int main(void)
{
	// Sanity-check helper API
	if (gpu_onesweep_lws_valid(128) || !gpu_onesweep_lws_valid(256) ||
		!gpu_onesweep_lws_valid(512) || !gpu_onesweep_lws_valid(1024) ||
		gpu_onesweep_lws_valid(2048)) {
		fprintf(stderr, "FAIL gpu_onesweep_lws_valid sanity check\n");
		return 1;
	}
	if (gpu_onesweep_radix_sort_temp_bytes(0, 256) != 0 ||
		gpu_onesweep_radix_sort_temp_bytes(1, 256) != 0 ||
		gpu_onesweep_radix_sort_temp_bytes(10000, 256) <= 10000 * sizeof(uint32_t)) {
		fprintf(stderr, "FAIL gpu_onesweep_radix_sort_temp_bytes sanity check\n");
		return 1;
	}

	const unsigned lws_list[] = {256, 512, 1024};
	const size_t sizes[] = {
		0, 1, 2, 3, 5, 17, 255, 256, 257, 1023, 1024, 1025,
		4095, 4096, 4097, 65536, 100003
	};
	const size_t num_lws = sizeof(lws_list) / sizeof(lws_list[0]);
	const size_t num_sizes = sizeof(sizes) / sizeof(sizes[0]);
	const int num_dists = 6;

	int passed = 0;

	for (size_t si = 0; si < num_sizes; ++si) {
		size_t nels = sizes[si];
		size_t bytes = nels * sizeof(uint32_t);

		uint32_t *h_src = NULL;
		uint32_t *h_ref = NULL;
		uint32_t *h_got = NULL;
		uint32_t *d_in = NULL;
		uint32_t *d_out = NULL;

		if (bytes > 0) {
			checkCuda(cudaMallocHost(&h_src, bytes), "mallocHost h_src");
			checkCuda(cudaMallocHost(&h_ref, bytes), "mallocHost h_ref");
			checkCuda(cudaMallocHost(&h_got, bytes), "mallocHost h_got");
			checkCuda(cudaMalloc(&d_in, bytes), "malloc d_in");
			checkCuda(cudaMalloc(&d_out, bytes), "malloc d_out");
		}

		for (int dist = 0; dist < num_dists; ++dist) {
			if (nels > 0) {
				fill_dist(nels, h_src, dist);
				memcpy(h_ref, h_src, bytes);
				std::sort(h_ref, h_ref + nels);
				checkCuda(cudaMemcpy(d_in, h_src, bytes, cudaMemcpyHostToDevice),
					"memcpy H2D");
			}

			for (size_t li = 0; li < num_lws; ++li) {
				unsigned lws = lws_list[li];

				if (bytes > 0) {
					checkCuda(cudaMemset(d_out, 0xA5, bytes), "memset d_out");
				}

				radix_sort_gpu_onesweep(nels, d_in, d_out, lws, NULL);

				if (nels > 0) {
					checkCuda(cudaMemcpy(h_got, d_out, bytes,
						cudaMemcpyDeviceToHost), "memcpy D2H");
				}

				if (verify(nels, h_got, h_ref, "gpu_onesweep", lws, dist) != 0) {
					if (d_in) cudaFree(d_in);
					if (d_out) cudaFree(d_out);
					if (h_src) cudaFreeHost(h_src);
					if (h_ref) cudaFreeHost(h_ref);
					if (h_got) cudaFreeHost(h_got);
					return 1;
				}
				++passed;
			}
		}

		if (d_in) checkCuda(cudaFree(d_in), "free d_in");
		if (d_out) checkCuda(cudaFree(d_out), "free d_out");
		if (h_src) checkCuda(cudaFreeHost(h_src), "freeHost h_src");
		if (h_ref) checkCuda(cudaFreeHost(h_ref), "freeHost h_ref");
		if (h_got) checkCuda(cudaFreeHost(h_got), "freeHost h_got");
	}

	// Verify warm-up + cudaEvent_t timed path and d_in immutability across all lws.
	for (size_t li = 0; li < num_lws; ++li) {
		const unsigned lws = lws_list[li];
		const size_t nels = 100003;
		const size_t bytes = nels * sizeof(uint32_t);

		uint32_t *h_src = NULL;
		uint32_t *h_ref = NULL;
		uint32_t *h_got = NULL;
		uint32_t *d_in = NULL;
		uint32_t *d_out = NULL;

		checkCuda(cudaMallocHost(&h_src, bytes), "mallocHost timed h_src");
		checkCuda(cudaMallocHost(&h_ref, bytes), "mallocHost timed h_ref");
		checkCuda(cudaMallocHost(&h_got, bytes), "mallocHost timed h_got");
		checkCuda(cudaMalloc(&d_in, bytes), "malloc timed d_in");
		checkCuda(cudaMalloc(&d_out, bytes), "malloc timed d_out");

		fill_dist(nels, h_src, 0);
		memcpy(h_ref, h_src, bytes);
		std::sort(h_ref, h_ref + nels);
		checkCuda(cudaMemcpy(d_in, h_src, bytes, cudaMemcpyHostToDevice),
			"memcpy timed H2D");

		int failed = 0;
		float ms = -1.0f;
		checkCuda(cudaMemset(d_out, 0xA5, bytes), "memset timed d_out");
		radix_sort_gpu_onesweep(nels, d_in, d_out, lws, &ms);
		if (ms < 0.0f) {
			fprintf(stderr, "FAIL gpu_onesweep_timed (lws=%u): invalid elapsed_ms=%f\n",
				lws, ms);
			failed = 1;
		}

		if (!failed) {
			checkCuda(cudaMemcpy(h_got, d_out, bytes, cudaMemcpyDeviceToHost),
				"memcpy timed D2H");
			if (verify(nels, h_got, h_ref, "gpu_onesweep_timed", lws, 0) != 0) {
				failed = 1;
			}
		}

		if (!failed) {
			checkCuda(cudaMemcpy(h_got, d_in, bytes, cudaMemcpyDeviceToHost),
				"memcpy d_in check");
			if (verify(nels, h_got, h_src, "gpu_onesweep_d_in_const", lws, 0) != 0) {
				failed = 1;
			}
		}

		checkCuda(cudaFree(d_in), "free timed d_in");
		checkCuda(cudaFree(d_out), "free timed d_out");
		checkCuda(cudaFreeHost(h_src), "freeHost timed h_src");
		checkCuda(cudaFreeHost(h_ref), "freeHost timed h_ref");
		checkCuda(cudaFreeHost(h_got), "freeHost timed h_got");
		if (failed) {
			return 1;
		}
		++passed;
	}

	printf("test_gpu_onesweep: %d/%d cases OK\n", passed,
		(int)(num_lws * num_sizes * (size_t)num_dists + num_lws));
	return 0;
}
