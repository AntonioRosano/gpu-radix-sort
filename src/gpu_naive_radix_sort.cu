#include "gpu_naive_radix_sort.hpp"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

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

// Returns 1 if lws is a valid power of 2 in [32, 1024], 0 otherwise.
int gpu_naive_lws_valid(unsigned lws)
{
	return lws >= 32 && lws <= 1024 && (lws & (lws - 1)) == 0;
}

// Computes total uint32_t slots needed across all levels of d_block_sums.
// Example: nels=17, lws=4 -> n=5, then n=2, then n=1 -> total = 5 + 2 + 1 = 8.
static size_t block_sums_len(size_t nels, unsigned lws)
{
	size_t total = 0;
	size_t n = (nels + lws - 1) / lws;
	while (1) {
		total += n;
		if (n <= 1) {
			break;
		}
		n = (n + lws - 1) / lws;
	}
	return total;
}

// Computes temporary VRAM (in bytes) required by radix_sort_gpu_naive:
//   2 * nels for d_tmp and d_scan,
//   block_sums_len(nels, lws) for d_block_sums,
//   1 for d_total_zeros.
size_t gpu_naive_radix_sort_temp_bytes(size_t nels, unsigned lws)
{
	if (!gpu_naive_lws_valid(lws)) {
		error("lws must be a power of 2 in [32, 1024]");
	}
	if (nels > UINT32_MAX) {
		error("nels exceeds UINT32_MAX");
	}
	if (nels <= 1) {
		return 0;
	}

	size_t elems = 2 * nels + block_sums_len(nels, lws) + 1;
	return elems * sizeof(uint32_t);
}

// In-place Blelloch exclusive scan in shared memory.
// Returns the block's total sum on thread 0.
__device__
static inline uint32_t blelloch_scan(uint32_t *shmem, unsigned lws)
{
	unsigned tid = threadIdx.x;

	// Up-sweep (parallel reduction tree)
	for (unsigned step = 1; step < lws; step <<= 1) {
		__syncthreads();
		unsigned idx = (tid + 1) * (step << 1) - 1;
		if (idx < lws) {
			shmem[idx] += shmem[idx - step];
		}
	}

	__syncthreads();
	uint32_t total = 0u;
	if (tid == 0) {
		total = shmem[lws - 1];
		shmem[lws - 1] = 0u;
	}

	// Down-sweep (propagate exclusive prefix sums)
	for (unsigned step = lws >> 1; step >= 1; step >>= 1) {
		__syncthreads();
		unsigned idx = (tid + 1) * (step << 1) - 1;
		if (idx < lws) {
			uint32_t left = shmem[idx - step];
			shmem[idx - step] = shmem[idx];
			shmem[idx] += left;
		}
	}

	__syncthreads();
	return total;
}

// Kernel 1: per-block exclusive scan of zero flags for `bit`; saves block totals.
__global__
void local_scan_k(uint32_t nels, const uint32_t * __restrict__ d_in,
	uint32_t * __restrict__ d_scan, uint32_t * __restrict__ d_block_sums,
	unsigned bit)
{
	extern __shared__ uint32_t shmem[];
	unsigned tid = threadIdx.x;
	size_t i = (size_t)blockIdx.x * blockDim.x + tid;

	shmem[tid] = (i < nels) ? (1u - ((d_in[i] >> bit) & 1u)) : 0u;

	uint32_t block_total = blelloch_scan(shmem, blockDim.x);

	if (i < nels) {
		d_scan[i] = shmem[tid];
	}
	if (tid == 0) {
		d_block_sums[blockIdx.x] = block_total;
	}
}

// Kernel 2: in-place exclusive scan on current block-sum level; saves totals to next level.
__global__
void scan_blocks_k(uint32_t n, uint32_t * __restrict__ d_lvl,
	uint32_t * __restrict__ d_next_lvl)
{
	extern __shared__ uint32_t shmem[];
	unsigned tid = threadIdx.x;
	size_t i = (size_t)blockIdx.x * blockDim.x + tid;

	shmem[tid] = (i < n) ? d_lvl[i] : 0u;

	uint32_t block_total = blelloch_scan(shmem, blockDim.x);

	if (i < n) {
		d_lvl[i] = shmem[tid];
	}
	if (tid == 0) {
		d_next_lvl[blockIdx.x] = block_total;
	}
}

// Kernel 3: adds parent-level block offsets back into the current level.
__global__
void add_offsets_k(uint32_t n, uint32_t * __restrict__ d_lvl,
	const uint32_t * __restrict__ d_offsets)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) {
		d_lvl[i] += d_offsets[blockIdx.x];
	}
}

// Kernel 4: computes each key's stable destination for `bit` and writes it to d_out.
__global__
void scatter_k(uint32_t nels, const uint32_t * __restrict__ d_in,
	const uint32_t * __restrict__ d_scan,
	const uint32_t * __restrict__ d_block_offsets,
	const uint32_t * __restrict__ d_total_zeros,
	uint32_t * __restrict__ d_out, unsigned bit)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= nels) {
		return;
	}

	uint32_t key = d_in[i];
	uint32_t bit_val = (key >> bit) & 1u;
	uint32_t zeros_before = d_scan[i] + d_block_offsets[blockIdx.x];

	uint32_t dest;
	if (bit_val == 0u) {
		dest = zeros_before;
	} else {
		dest = *d_total_zeros + ((uint32_t)i - zeros_before);
	}
	d_out[dest] = key;
}

// Recursively scans all levels of d_block_sums in-place; writes grand total to *d_total_zeros.
static void scan_blocks_rec(uint32_t n, uint32_t *d_lvl, uint32_t *d_next_lvl,
	uint32_t *d_total_zeros, unsigned lws)
{
	unsigned num_blocks = (unsigned)(((size_t)n + lws - 1) / lws);
	size_t shmem_size = (size_t)lws * sizeof(uint32_t);

	if (num_blocks == 1) {
		scan_blocks_k<<<1, lws, shmem_size>>>(n, d_lvl, d_total_zeros);
		return;
	}

	scan_blocks_k<<<num_blocks, lws, shmem_size>>>(n, d_lvl, d_next_lvl);
	scan_blocks_rec(num_blocks, d_next_lvl, d_next_lvl + num_blocks,
		d_total_zeros, lws);
	add_offsets_k<<<num_blocks, lws>>>(n, d_lvl, d_next_lvl);
}

// Runs all 32 1-bit LSD passes via ping-pong between d_buf_a and d_buf_b.
// After 32 (even) passes, sorted keys reside in d_buf_a.
static void sort_32_bits(uint32_t nels, uint32_t *d_buf_a, uint32_t *d_buf_b,
	uint32_t *d_scan, uint32_t *d_block_sums, uint32_t *d_total_zeros, unsigned lws)
{
	unsigned num_blocks = (unsigned)(((size_t)nels + lws - 1) / lws);
	size_t shmem_size = (size_t)lws * sizeof(uint32_t);
	uint32_t *d_src = d_buf_a;
	uint32_t *d_dst = d_buf_b;

	for (unsigned bit = 0; bit < 32; ++bit) {
		local_scan_k<<<num_blocks, lws, shmem_size>>>(
			nels, d_src, d_scan, d_block_sums, bit);

		scan_blocks_rec(num_blocks, d_block_sums,
			d_block_sums + num_blocks, d_total_zeros, lws);

		scatter_k<<<num_blocks, lws>>>(
			nels, d_src, d_scan, d_block_sums, d_total_zeros, d_dst, bit);

		// Ping-pong pointer swap (zero VRAM copy).
		uint32_t *tmp = d_src;
		d_src = d_dst;
		d_dst = tmp;
	}
}

void radix_sort_gpu_naive(size_t nels, const uint32_t *d_in, uint32_t *d_out,
	unsigned lws, float *elapsed_ms)
{
	if (!gpu_naive_lws_valid(lws)) {
		error("lws must be a power of 2 in [32, 1024]");
	}
	if (nels > UINT32_MAX) {
		error("nels exceeds UINT32_MAX");
	}
	if (nels > 0 && d_in == d_out) {
		error("d_in and d_out must not alias");
	}
	if (nels <= 1) {
		if (nels == 1) {
			checkCuda(cudaMemcpy(d_out, d_in, sizeof(uint32_t),
				cudaMemcpyDeviceToDevice), "memcpy nels=1");
		}
		if (elapsed_ms) {
			*elapsed_ms = 0.0f;
		}
		return;
	}

	size_t bytes = nels * sizeof(uint32_t);
	size_t block_sums_bytes = block_sums_len(nels, lws) * sizeof(uint32_t);

	uint32_t *d_tmp = NULL;
	uint32_t *d_scan = NULL;
	uint32_t *d_block_sums = NULL;
	uint32_t *d_total_zeros = NULL;

	checkCuda(cudaMalloc(&d_tmp, bytes), "malloc d_tmp");
	checkCuda(cudaMalloc(&d_scan, bytes), "malloc d_scan");
	checkCuda(cudaMalloc(&d_block_sums, block_sums_bytes), "malloc d_block_sums");
	checkCuda(cudaMalloc(&d_total_zeros, sizeof(uint32_t)), "malloc d_total_zeros");

	if (elapsed_ms) {
		// 1 warm-up run (not timed)
		checkCuda(cudaMemcpy(d_out, d_in, bytes, cudaMemcpyDeviceToDevice),
			"memcpy warmup");
		sort_32_bits((uint32_t)nels, d_out, d_tmp, d_scan, d_block_sums,
			d_total_zeros, lws);
		checkCuda(cudaGetLastError(), "warmup launch");
		checkCuda(cudaDeviceSynchronize(), "warmup sync");

		// Reset d_out from d_in and time only the 32 GPU sort passes
		checkCuda(cudaMemcpy(d_out, d_in, bytes, cudaMemcpyDeviceToDevice),
			"memcpy timed");
		cudaEvent_t before, after;
		checkCuda(cudaEventCreate(&before), "event before");
		checkCuda(cudaEventCreate(&after), "event after");

		checkCuda(cudaEventRecord(before), "record before");
		sort_32_bits((uint32_t)nels, d_out, d_tmp, d_scan, d_block_sums,
			d_total_zeros, lws);
		checkCuda(cudaGetLastError(), "timed launch");
		checkCuda(cudaEventRecord(after), "record after");
		checkCuda(cudaEventSynchronize(after), "sync after");
		checkCuda(cudaEventElapsedTime(elapsed_ms, before, after), "elapsed time");

		checkCuda(cudaEventDestroy(before), "destroy before");
		checkCuda(cudaEventDestroy(after), "destroy after");
	} else {
		checkCuda(cudaMemcpy(d_out, d_in, bytes, cudaMemcpyDeviceToDevice),
			"memcpy input");
		sort_32_bits((uint32_t)nels, d_out, d_tmp, d_scan, d_block_sums,
			d_total_zeros, lws);
		checkCuda(cudaGetLastError(), "sort launch");
		checkCuda(cudaDeviceSynchronize(), "sort sync");
	}

	checkCuda(cudaFree(d_tmp), "free d_tmp");
	checkCuda(cudaFree(d_scan), "free d_scan");
	checkCuda(cudaFree(d_block_sums), "free d_block_sums");
	checkCuda(cudaFree(d_total_zeros), "free d_total_zeros");
}
