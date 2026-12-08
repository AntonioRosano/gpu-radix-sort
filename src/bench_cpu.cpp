#include "cpu_radix_sort.hpp"

#include <algorithm>
#include <chrono>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int error(const char *msg)
{
	fprintf(stderr, "%s\n", msg);
	exit(1);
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

static double run_timed(size_t nels, const uint32_t *h_src, uint32_t *h_work,
	void (*sort_fn)(size_t, uint32_t *))
{
	size_t bytes = nels * sizeof(uint32_t);

	// 1 warm-up run (not timed).
	memcpy(h_work, h_src, bytes);
	sort_fn(nels, h_work);

	// Timed run.
	memcpy(h_work, h_src, bytes);
	auto t0 = std::chrono::steady_clock::now();
	sort_fn(nels, h_work);
	auto t1 = std::chrono::steady_clock::now();

	return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static void std_sort_wrapper(size_t nels, uint32_t *h_keys)
{
	std::sort(h_keys, h_keys + nels);
}

static int is_valid_dist(const char *dist)
{
	return strcmp(dist, "random") == 0 ||
		strcmp(dist, "sorted") == 0 ||
		strcmp(dist, "reverse") == 0 ||
		strcmp(dist, "dup") == 0;
}

static void report_radix(const char *label, size_t nels, double ms,
	const uint32_t *h_got, const uint32_t *h_ref)
{
	double gkeys_s = (ms > 0.0) ? ((double)nels / ms / 1e6) : 0.0;
	// 4 passes * (2 reads + 1 write) * 4 bytes per uint32_t key.
	double eff_gb_s = (ms > 0.0)
		? (4.0 * 3.0 * (double)nels * (double)sizeof(uint32_t) / ms / 1e6)
		: 0.0;
	double temp_mb = (double)radix_sort_temp_bytes(nels) / (1024.0 * 1024.0);

	printf("%-13s %8.3fms %6.2fGB/s %6.3fGKeys/s %6.2fMB ",
		label, ms, eff_gb_s, gkeys_s, temp_mb);
	if (verify(nels, h_got, h_ref) != 0) {
		exit(1);
	}
}

int main(int argc, char *argv[])
{
	if (argc < 2 || argc > 3) {
		error("usage: bench_cpu <nels> [random|sorted|reverse|dup]");
	}

	if (argv[1][0] < '0' || argv[1][0] > '9') {
		error("nels must be a positive integer");
	}
	errno = 0;
	char *endptr = NULL;
	unsigned long long parsed = strtoull(argv[1], &endptr, 10);
	if (errno == ERANGE || !endptr || *endptr != '\0' || parsed == 0) {
		error("nels must be a positive integer");
	}
	if (parsed > SIZE_MAX / sizeof(uint32_t)) {
		error("nels too large");
	}

	size_t nels = (size_t)parsed;
	const char *dist = (argc == 3) ? argv[2] : "random";
	if (!is_valid_dist(dist)) {
		error("unknown distribution (use: random, sorted, reverse, dup)");
	}
	size_t bytes = nels * sizeof(uint32_t);

	uint32_t *h_src = (uint32_t *)malloc(bytes);
	uint32_t *h_ref = (uint32_t *)malloc(bytes);
	uint32_t *h_work = (uint32_t *)malloc(bytes);
	if (!h_src || !h_ref || !h_work) {
		free(h_src);
		free(h_ref);
		free(h_work);
		error("malloc failed");
	}

	fill_keys(nels, h_src, dist);
	printf("nels=%zu dist=%s\n", nels, dist);

	// 1. std::sort baseline (also produces h_ref for verification).
	double ms_std = run_timed(nels, h_src, h_ref, std_sort_wrapper);
	double gkeys_std = (ms_std > 0.0) ? ((double)nels / ms_std / 1e6) : 0.0;
	printf("%-13s %8.3fms      -    %6.3fGKeys/s   0.00MB OK\n",
		"std::sort:", ms_std, gkeys_std);

	// 2. Serial 8-bit LSD radix sort.
	double ms_serial = run_timed(nels, h_src, h_work, radix_sort_serial);
	report_radix("radix_serial:", nels, ms_serial, h_work, h_ref);

	// 3. OpenMP 8-bit LSD radix sort (when enabled at compile time).
	if (radix_sort_has_omp()) {
		double ms_omp = run_timed(nels, h_src, h_work, radix_sort_omp);
		report_radix("radix_omp:", nels, ms_omp, h_work, h_ref);
	} else {
		puts("radix_omp:    skipped (OpenMP not enabled)");
	}

	free(h_src);
	free(h_ref);
	free(h_work);
	return 0;
}
