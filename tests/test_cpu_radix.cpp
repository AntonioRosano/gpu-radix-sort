#include "cpu_radix_sort.hpp"

#include <algorithm>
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
	} else if (strcmp(dist, "all_equal") == 0) {
		for (size_t i = 0; i < nels; ++i) {
			h_keys[i] = 0xCAFEBABEu;
		}
	} else if (strcmp(dist, "extremes") == 0) {
		const uint32_t vals[4] = {0u, UINT32_MAX, 0x80000000u, 0x7FFFFFFFu};
		for (size_t i = 0; i < nels; ++i) {
			h_keys[i] = vals[xorshift32(&rng) & 3u];
		}
	} else {
		error("unknown distribution");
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
	return 0;
}

static int run_case(const char *label, void (*sort_fn)(size_t, uint32_t *),
	size_t nels, const char *dist)
{
	uint32_t *h_got = NULL;
	uint32_t *h_ref = NULL;

	if (nels > 0) {
		h_got = (uint32_t *)malloc(nels * sizeof(uint32_t));
		h_ref = (uint32_t *)malloc(nels * sizeof(uint32_t));
		if (!h_got || !h_ref) {
			free(h_got);
			free(h_ref);
			error("malloc failed");
		}
		fill_keys(nels, h_got, dist);
		memcpy(h_ref, h_got, nels * sizeof(uint32_t));
	}

	std::sort(h_ref, h_ref + nels);
	sort_fn(nels, h_got);

	int rc = verify(nels, h_got, h_ref);
	if (rc != 0) {
		fprintf(stderr, "FAIL %s nels=%zu dist=%s\n", label, nels, dist);
	}

	free(h_got);
	free(h_ref);
	return rc;
}

int main(void)
{
	const size_t sizes[] = {0, 1, 2, 17, 256, 100000};
	const char *dists[] = {"random", "sorted", "reverse", "dup", "all_equal", "extremes"};
	const size_t nsizes = sizeof(sizes) / sizeof(sizes[0]);
	const size_t ndists = sizeof(dists) / sizeof(dists[0]);

	for (size_t s = 0; s < nsizes; ++s) {
		for (size_t d = 0; d < ndists; ++d) {
			if (run_case("radix_serial", radix_sort_serial, sizes[s], dists[d]) != 0) {
				return 1;
			}
		}
	}

	for (size_t s = 0; s < nsizes; ++s) {
		for (size_t d = 0; d < ndists; ++d) {
			if (run_case("radix_omp", radix_sort_omp, sizes[s], dists[d]) != 0) {
				return 1;
			}
		}
	}

	puts("OK");
	return 0;
}
