#include "gpu_opt_radix_sort.hpp"

#include <algorithm>
#include <cuda_runtime.h>
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int error(const char *msg)
{
	fprintf(stderr, "%s\n", msg);
	exit(1);
}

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

static int is_valid_dist(const char *dist)
{
	return strcmp(dist, "random") == 0 ||
		strcmp(dist, "sorted") == 0 ||
		strcmp(dist, "reverse") == 0 ||
		strcmp(dist, "dup") == 0;
}

static void fill_keys(size_t nels, uint32_t *h_keys, const char *dist)
{
	uint32_t rng = 0x12345678u;

	if (strcmp(dist, "random") == 0) {
		for (size_t i = 0; i < nels; ++i) {
			h_keys[i] = xorshift32(&rng);
		}
	} else if (strcmp(dist, "sorted") == 0) {
		for (size_t i = 0; i < nels; ++i) {
			h_keys[i] = (uint32_t)i;
		}
	} else if (strcmp(dist, "reverse") == 0) {
		for (size_t i = 0; i < nels; ++i) {
			h_keys[i] = (uint32_t)(nels - 1 - i);
		}
	} else if (strcmp(dist, "dup") == 0) {
		for (size_t i = 0; i < nels; ++i) {
			h_keys[i] = xorshift32(&rng) & 0xFu;
		}
	} else {
		error("unknown distribution (use: random, sorted, reverse, dup)");
	}
}

static unsigned long long parse_pos_ull(const char *arg, const char *name)
{
	if (arg[0] < '0' || arg[0] > '9') {
		fprintf(stderr, "%s must be a positive integer\n", name);
		exit(1);
	}
	errno = 0;
	char *endptr = NULL;
	unsigned long long val = strtoull(arg, &endptr, 10);
	if (errno == ERANGE || !endptr || *endptr != '\0' || val == 0) {
		fprintf(stderr, "%s must be a positive integer\n", name);
		exit(1);
	}
	return val;
}

static int verify(size_t nels, const uint32_t *h_got, const uint32_t *h_ref)
{
	for (size_t i = 0; i < nels; ++i) {
		if (h_got[i] != h_ref[i]) {
			fprintf(stderr, "mismatch @ %zu: %u != %u\n", i, h_got[i], h_ref[i]);
			return 1;
		}
	}
	puts("OK");
	return 0;
}

int main(int argc, char *argv[])
{
	if (argc < 3 || argc > 5) {
		error("usage: bench_gpu_opt <nels> <lws> [random|sorted|reverse|dup] [4|8]");
	}

	unsigned long long parsed_nels = parse_pos_ull(argv[1], "nels");
	if (parsed_nels > UINT32_MAX || parsed_nels > SIZE_MAX / sizeof(uint32_t)) {
		error("nels too large");
	}
	size_t nels = (size_t)parsed_nels;

	unsigned long long parsed_lws = parse_pos_ull(argv[2], "lws");
	if (parsed_lws > UINT_MAX || !gpu_opt_lws_valid((unsigned)parsed_lws)) {
		error("lws must be a power of 2 in [32, 1024]");
	}
	unsigned lws = (unsigned)parsed_lws;

	const char *dist = (argc >= 4) ? argv[3] : "random";
	if (!is_valid_dist(dist)) {
		error("unknown distribution (use: random, sorted, reverse, dup)");
	}

	unsigned radix_bits = 4;
	if (argc == 5) {
		unsigned long long parsed_bits = parse_pos_ull(argv[4], "radix_bits");
		if (parsed_bits > UINT_MAX || !gpu_opt_radix_bits_valid((unsigned)parsed_bits)) {
			error("radix_bits must be 4 or 8");
		}
		radix_bits = (unsigned)parsed_bits;
	}

	size_t bytes = nels * sizeof(uint32_t);

	uint32_t *h_src = NULL;
	uint32_t *h_ref = NULL;
	uint32_t *h_got = NULL;
	uint32_t *d_in = NULL;
	uint32_t *d_out = NULL;

	checkCuda(cudaMallocHost(&h_src, bytes), "mallocHost h_src");
	checkCuda(cudaMallocHost(&h_ref, bytes), "mallocHost h_ref");
	checkCuda(cudaMallocHost(&h_got, bytes), "mallocHost h_got");
	checkCuda(cudaMalloc(&d_in, bytes), "malloc d_in");
	checkCuda(cudaMalloc(&d_out, bytes), "malloc d_out");

	fill_keys(nels, h_src, dist);
	memcpy(h_ref, h_src, bytes);
	std::sort(h_ref, h_ref + nels);

	checkCuda(cudaMemcpy(d_in, h_src, bytes, cudaMemcpyHostToDevice), "memcpy H2D");

	float gpu_ms = 0.0f;
	radix_sort_gpu_opt(nels, d_in, d_out, lws, radix_bits, &gpu_ms);

	checkCuda(cudaMemcpy(h_got, d_out, bytes, cudaMemcpyDeviceToHost), "memcpy D2H");

	double ms = (double)gpu_ms;
	double gkeys_s = (ms > 0.0) ? ((double)nels / ms / 1e6) : 0.0;
	// (32 / radix_bits) passes * (read d_in in histogram + read d_in + write d_out in scatter)
	double passes = (double)(32u / radix_bits);
	double eff_gb_s = (ms > 0.0)
		? (passes * 3.0 * (double)nels * (double)sizeof(uint32_t) / ms / 1e6)
		: 0.0;
	double temp_mb = (double)gpu_opt_radix_sort_temp_bytes(nels, lws, radix_bits) /
		(1024.0 * 1024.0);

	char label[32];
	snprintf(label, sizeof(label), "gpu_opt_%ub:", radix_bits);

	printf("nels=%zu lws=%u dist=%s bits=%u\n", nels, lws, dist, radix_bits);
	printf("%-13s %8.3fms %6.2fGB/s %6.3fGKeys/s %6.2fMB ",
		label, ms, eff_gb_s, gkeys_s, temp_mb);
	int rc = verify(nels, h_got, h_ref);

	checkCuda(cudaFree(d_in), "free d_in");
	checkCuda(cudaFree(d_out), "free d_out");
	checkCuda(cudaFreeHost(h_src), "freeHost h_src");
	checkCuda(cudaFreeHost(h_ref), "freeHost h_ref");
	checkCuda(cudaFreeHost(h_got), "freeHost h_got");

	return rc;
}
