#include "gpu_opt_radix_sort.hpp"

#include <cuda_runtime.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

#define WARP_SIZE 32
#define ITEMS_PER_THREAD 4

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
int gpu_opt_lws_valid(unsigned lws)
{
	return lws >= 32 && lws <= 1024 && (lws & (lws - 1)) == 0;
}

// Returns 1 if radix_bits is 4 or 8, 0 otherwise.
int gpu_opt_radix_bits_valid(unsigned radix_bits)
{
	return radix_bits == 4 || radix_bits == 8;
}

// Computes total uint32_t slots needed for parent block-sum levels when
// recursively scanning n elements with block size lws.
static size_t scan_aux_len(size_t n, unsigned lws)
{
	size_t total = 0;
	size_t cur = n;
	while (cur > lws) {
		cur = (cur + lws - 1) / lws;
		total += cur;
	}
	return total;
}

// Computes temporary VRAM (in bytes) required by radix_sort_gpu_opt:
//   nels for d_tmp,
//   buckets * num_blocks for d_hist (scanned in-place to d_offs),
//   scan_aux_len(buckets * num_blocks, lws) for hierarchical scan block sums.
size_t gpu_opt_radix_sort_temp_bytes(size_t nels, unsigned lws, unsigned radix_bits)
{
	if (!gpu_opt_lws_valid(lws)) {
		error("lws must be a power of 2 in [32, 1024]");
	}
	if (!gpu_opt_radix_bits_valid(radix_bits)) {
		error("radix_bits must be 4 or 8");
	}
	if (nels > UINT32_MAX) {
		error("nels exceeds UINT32_MAX");
	}
	if (nels <= 1) {
		return 0;
	}

	size_t tile_size = (size_t)ITEMS_PER_THREAD * lws;
	size_t num_blocks = (nels + tile_size - 1) / tile_size;
	size_t buckets = (size_t)1u << radix_bits;
	size_t hist_len = buckets * num_blocks;
	if (hist_len > UINT32_MAX) {
		error("histogram size exceeds UINT32_MAX");
	}

	size_t elems = nels + hist_len + scan_aux_len(hist_len, lws);
	return elems * sizeof(uint32_t);
}

// Warp-level inclusive prefix sum using __shfl_up_sync.
__device__
static inline uint32_t warp_inclusive_scan(uint32_t val, unsigned lane)
{
	for (unsigned offset = 1; offset < WARP_SIZE; offset <<= 1) {
		uint32_t n = __shfl_up_sync(UINT_MAX, val, offset);
		if (lane >= offset) {
			val += n;
		}
	}
	return val;
}

// Block-level exclusive prefix sum using warp shuffles.
// s_warp_totals must have at least (blockDim.x / WARP_SIZE + 1) uint32_t slots.
// Writes the block's grand total to *block_total_out for all threads.
__device__
static inline uint32_t block_exclusive_scan(uint32_t val, uint32_t *s_warp_totals,
	uint32_t *block_total_out)
{
	unsigned tid = threadIdx.x;
	unsigned warp_index = tid / WARP_SIZE;
	unsigned lane = tid - warp_index * WARP_SIZE;
	unsigned num_warps = blockDim.x / WARP_SIZE;

	uint32_t warp_incl = warp_inclusive_scan(val, lane);
	uint32_t warp_excl = warp_incl - val;

	//last thread of each warp writes the total sum of the warp to shared memory
	if (lane == WARP_SIZE - 1) {
		s_warp_totals[warp_index] = warp_incl;
	}
	__syncthreads();

	//only the 32 threads of the first warp scan EXCLUSIVELY the warp totals
	if (warp_index == 0) {
		//if the block has fewer than 32 warps, the remaining lanes of warp 0 are set to 0
		uint32_t w = (lane < num_warps) ? s_warp_totals[lane] : 0u;
		uint32_t w_incl = warp_inclusive_scan(w, lane);
		if (lane < num_warps) {
			//store exclusive sum of warp in shared memory
			s_warp_totals[lane] = w_incl - w;
		}
		if (lane == num_warps - 1) {
			s_warp_totals[num_warps] = w_incl;
		}
	}
	__syncthreads();

	//store the block's grand total to *block_total_out for all threads
	if (block_total_out) {
		*block_total_out = s_warp_totals[num_warps];
	}

	//get the exclusive sum of the block by adding the warp's exclusive sum to the exclusive sum of the previous warps
	return warp_excl + s_warp_totals[warp_index];
}

// Kernel 1 (Reduce): computes per-block digit histogram in Shared Memory and
// writes counts to d_hist in digit-major layout: d_hist[digit * num_blocks + blockIdx.x].
__global__
void histogram_k(uint32_t nels, const uint32_t * __restrict__ d_src,
	uint32_t * __restrict__ d_hist, unsigned shift, unsigned buckets,
	unsigned num_blocks)
{
	extern __shared__ uint32_t s_hist[];

	unsigned tid = threadIdx.x;
	unsigned tile_size = ITEMS_PER_THREAD * blockDim.x;	//how many elements a block can process
	size_t block_base = (size_t)blockIdx.x * tile_size;
	unsigned mask = buckets - 1u;

	for (unsigned d = tid; d < buckets; d += blockDim.x) {
		s_hist[d] = 0u;
	}
	__syncthreads();

	//compute per-block histogram using vector instructions when possible
	//if a block is full
	if (block_base + tile_size <= nels && (((uintptr_t)d_src & 15u) == 0u)) {
		const uint4 *d_src_vec = reinterpret_cast<const uint4 *>(d_src);
		uint4 v = d_src_vec[(size_t)blockIdx.x * blockDim.x + tid];
		atomicAdd(&s_hist[(v.x >> shift) & mask], 1u);
		atomicAdd(&s_hist[(v.y >> shift) & mask], 1u);
		atomicAdd(&s_hist[(v.z >> shift) & mask], 1u);
		atomicAdd(&s_hist[(v.w >> shift) & mask], 1u);
	} else {		//if a block is not full
		unsigned valid = (block_base < nels) ? (unsigned)(nels - block_base) : 0u;
		if (valid > tile_size) {
			valid = tile_size;
		}
		unsigned base = ITEMS_PER_THREAD * tid;
		for (unsigned k = 0; k < ITEMS_PER_THREAD; ++k) {
			unsigned idx = base + k;
			if (idx < valid) {
				uint32_t key = d_src[block_base + idx];
				atomicAdd(&s_hist[(key >> shift) & mask], 1u);
			}
		}
	}
	__syncthreads();

	//write digit histograms to d_hist in digit-major layout: d_hist[digit * num_blocks + blockIdx.x]
	//e.g. d_hist[0 .. num_blocks-1] = digit 0 for all blocks, d_hist[num_blocks .. 2*num_blocks-1] = digit 1, etc.
	for (unsigned d = tid; d < buckets; d += blockDim.x) {
		d_hist[(size_t)d * num_blocks + blockIdx.x] = s_hist[d];
	}
}

// Kernel 2 (Scan): in-place block exclusive scan; saves per-block totals to d_next_lvl.
__global__
void scan_blocks_k(uint32_t n, uint32_t * __restrict__ d_lvl,
	uint32_t * __restrict__ d_next_lvl)
{
	extern __shared__ uint32_t s_warp_totals[];

	unsigned tid = threadIdx.x;
	size_t i = (size_t)blockIdx.x * blockDim.x + tid;
	uint32_t val = (i < n) ? d_lvl[i] : 0u;

	uint32_t block_total = 0u;
	uint32_t excl = block_exclusive_scan(val, s_warp_totals, &block_total);

	if (i < n) {
		d_lvl[i] = excl;
	}
	if (tid == 0 && d_next_lvl != NULL) {
		d_next_lvl[blockIdx.x] = block_total;
	}
}

// Kernel 3 (Scan): adds parent-level block offsets back into the current level.
__global__
void add_offsets_k(uint32_t n, uint32_t * __restrict__ d_lvl,
	const uint32_t * __restrict__ d_offsets)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) {
		d_lvl[i] += d_offsets[blockIdx.x];
	}
}

// Kernel 4 (Local Sort + Scatter): stably sorts each block's tile in Shared Memory
// across radix_bits (4 or 8) 1-bit passes, then scatters coalesced runs to d_out.
//NOTE d_offs is the old d_hist scanned and adjusted with add_offsets_k
__global__
void scatter_k(uint32_t nels, const uint32_t * __restrict__ d_src,
	const uint32_t * __restrict__ d_offs, uint32_t * __restrict__ d_out,
	unsigned shift, unsigned radix_bits, unsigned num_blocks)
{
	extern __shared__ uint32_t s_mem[];

	unsigned tid = threadIdx.x;
	unsigned tile_size = ITEMS_PER_THREAD * blockDim.x;
	unsigned buckets = 1u << radix_bits;
	unsigned mask = buckets - 1u;
	size_t block_base = (size_t)blockIdx.x * tile_size;

	uint32_t *s_keys_a = s_mem; 						// src keys for each radix pass (contains all the values of the block)
	uint32_t *s_keys_b = s_keys_a + tile_size; 			// dst keys for each radix pass (contains all the values of the block)
	uint32_t *s_global_offs = s_keys_b + tile_size;		// global offsets for each bucket (contains the global offsets of the block)
	uint32_t *s_local_start = s_global_offs + buckets;	// local start for each bucket (contains the local start of the block)
	uint32_t *s_warp_totals = s_local_start + buckets;	// warp totals for each warp (num_warps + 1 slots)

	//how many elements this block has to process (valid)
	unsigned valid = (block_base < nels) ? (unsigned)(nels - block_base) : 0u;
	if (valid > tile_size) {
		valid = tile_size;
	}

	//base is the local index of the element in the block
	unsigned base = ITEMS_PER_THREAD * tid;

	//if a block is full and d_src is multiple of 16 (it can load 4 elements at once)
	if (valid == tile_size && (((uintptr_t)d_src & 15u) == 0u)) {
		const uint4 *d_src_vec = reinterpret_cast<const uint4 *>(d_src);
		//each thread takes 4 elements from d_src and loads them into shared memory (s_keys_a)
		uint4 v = d_src_vec[(size_t)blockIdx.x * blockDim.x + tid];
		s_keys_a[base + 0] = v.x;
		s_keys_a[base + 1] = v.y;
		s_keys_a[base + 2] = v.z;
		s_keys_a[base + 3] = v.w;
	} else {
		// if a block is not full, pads with 0xFFFFFFFFu (highest digit) so stable sorting
		// keeps all padding strictly at indices [valid .. tile_size - 1].
		for (unsigned k = 0; k < ITEMS_PER_THREAD; ++k) {
			unsigned idx = base + k;
			s_keys_a[idx] = (idx < valid) ? d_src[block_base + idx] : 0xFFFFFFFFu;
		}
	}

	//copy the global offsets from d_offs to s_global_offs (digit major)
	//e.g. 18 blocks, blockIdx.x = 2: d = 0 => d_offs[0*18+2] = offset of block 2 in bucket 0
	//                                d = 1 => d_offs[1*18+2] = offset of block 2 in bucket 1
	//                                etc.
	for (unsigned d = tid; d < buckets; d += blockDim.x) {
		s_global_offs[d] = d_offs[(size_t)d * num_blocks + blockIdx.x];
	}
	__syncthreads();

	// Stable local sort in Shared Memory via radix_bits (even) 1-bit split passes.

	//ping pong buffer for the local sort
	uint32_t *s_src = s_keys_a;
	uint32_t *s_dst = s_keys_b;

	for (unsigned b = 0; b < radix_bits; ++b) {

		//each thread reads 4 elements from s_src
		unsigned bit_pos = shift + b;
		uint32_t k0 = s_src[base + 0];
		uint32_t k1 = s_src[base + 1];
		uint32_t k2 = s_src[base + 2];
		uint32_t k3 = s_src[base + 3];

		//z_i is 1 if the bit is 0, 0 if the bit is 1
		uint32_t z0 = 1u - ((k0 >> bit_pos) & 1u);
		uint32_t z1 = 1u - ((k1 >> bit_pos) & 1u);
		uint32_t z2 = 1u - ((k2 >> bit_pos) & 1u);
		uint32_t z3 = 1u - ((k3 >> bit_pos) & 1u);

		uint32_t total_zeros = 0u;
		uint32_t z_off = block_exclusive_scan(z0 + z1 + z2 + z3, s_warp_totals,
			&total_zeros);

		//if z_i is 1, the element goes to the left (zeros), if z_i is 0, the element goes to the right (ones)
		s_dst[z0 ? z_off : (total_zeros + (base + 0 - z_off))] = k0;
		z_off += z0;
		s_dst[z1 ? z_off : (total_zeros + (base + 1 - z_off))] = k1;
		z_off += z1;
		s_dst[z2 ? z_off : (total_zeros + (base + 2 - z_off))] = k2;
		z_off += z2;
		s_dst[z3 ? z_off : (total_zeros + (base + 3 - z_off))] = k3;

		__syncthreads();
		uint32_t *tmp = s_src;
		s_src = s_dst;
		s_dst = tmp;
	}

	// s_keys_a[0 .. valid - 1] is now stably sorted by digit.
	// Record the starting index of every digit present in this block.
	for (unsigned idx = tid; idx < valid; idx += blockDim.x) {
		unsigned d = (s_keys_a[idx] >> shift) & mask;
		if (idx == 0 || d != ((s_keys_a[idx - 1] >> shift) & mask)) {
			s_local_start[d] = idx;
		}
	}
	__syncthreads();

	// Coalesced Global Memory scatter: adjacent threads write consecutive keys
	// belonging to the same digit bucket.
	for (unsigned idx = tid; idx < valid; idx += blockDim.x) {
		uint32_t key = s_keys_a[idx];
		unsigned d = (key >> shift) & mask;
		uint32_t local_rank = idx - s_local_start[d];
		d_out[s_global_offs[d] + local_rank] = key;
	}
}

// Recursively scans d_lvl[0 .. n - 1] in-place using d_aux for parent block sums.
static void scan_blocks_rec(uint32_t n, uint32_t *d_lvl, uint32_t *d_aux,
	unsigned lws)
{
	unsigned num_blocks = (unsigned)(((size_t)n + lws - 1) / lws);
	size_t shmem_bytes = ((size_t)(lws / WARP_SIZE) + 1) * sizeof(uint32_t);

	//base case: only one block
	if (num_blocks == 1) {
		scan_blocks_k<<<1, lws, shmem_bytes>>>(n, d_lvl, NULL);
		return;
	}

	scan_blocks_k<<<num_blocks, lws, shmem_bytes>>>(n, d_lvl, d_aux);
	scan_blocks_rec(num_blocks, d_aux, d_aux + num_blocks, lws);
	add_offsets_k<<<num_blocks, lws>>>(n, d_lvl, d_aux);
}

// Runs all (32 / radix_bits) LSD passes via ping-pong between d_buf_a and d_buf_b.
// Since 32 / 4 = 8 and 32 / 8 = 4 are both even, sorted keys end in d_buf_a (which is d_out in the calling function).
static void sort_passes(uint32_t nels, uint32_t *d_buf_a, uint32_t *d_buf_b,
	uint32_t *d_hist, uint32_t *d_scan_aux, unsigned lws, unsigned radix_bits)
{
	//recalculate number of blocks for clarity
	size_t tile_size = (size_t)ITEMS_PER_THREAD * lws;
	unsigned num_blocks = (unsigned)(((size_t)nels + tile_size - 1) / tile_size);
	unsigned buckets = 1u << radix_bits;
	uint32_t hist_len = (uint32_t)((size_t)buckets * num_blocks);

	// Shared memory required for histogram and scatter kernels
	size_t hist_shmem = (size_t)buckets * sizeof(uint32_t);

	//2 * tile_size:keys_a and keys_b.
	//2*buckets:global_offs and local_start
	//lws/warps+1:warp_totals
	size_t scatter_shmem = (2 * tile_size + 2 * (size_t)buckets +
		(size_t)(lws / WARP_SIZE) + 1) * sizeof(uint32_t);

	uint32_t *d_src = d_buf_a;
	uint32_t *d_dst = d_buf_b;

	for (unsigned shift = 0; shift < 32; shift += radix_bits) {
		histogram_k<<<num_blocks, lws, hist_shmem>>>(
			nels, d_src, d_hist, shift, buckets, num_blocks);

		scan_blocks_rec(hist_len, d_hist, d_scan_aux, lws);

		scatter_k<<<num_blocks, lws, scatter_shmem>>>(
			nels, d_src, d_hist, d_dst, shift, radix_bits, num_blocks);

		uint32_t *tmp = d_src;
		d_src = d_dst;
		d_dst = tmp;
	}
}

void radix_sort_gpu_opt(size_t nels, const uint32_t *d_in, uint32_t *d_out,
	unsigned lws, unsigned radix_bits, float *elapsed_ms)
{
	if (!gpu_opt_lws_valid(lws)) {
		error("lws must be a power of 2 in [32, 1024]");
	}
	if (!gpu_opt_radix_bits_valid(radix_bits)) {
		error("radix_bits must be 4 or 8");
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

	size_t tile_size = (size_t)ITEMS_PER_THREAD * lws;
	size_t num_blocks = (nels + tile_size - 1) / tile_size;
	size_t buckets = (size_t)1u << radix_bits;
	size_t hist_len = buckets * num_blocks;
	if (hist_len > UINT32_MAX) {
		error("histogram size exceeds UINT32_MAX");
	}
	size_t aux_len = scan_aux_len(hist_len, lws);

	size_t bytes = nels * sizeof(uint32_t);
	uint32_t *d_tmp = NULL;
	uint32_t *d_hist = NULL;
	uint32_t *d_scan_aux = NULL;

	checkCuda(cudaMalloc(&d_tmp, bytes), "malloc d_tmp");

	//d_hist has a double use: first for histogram (kernel 1) then for prefix sum of histograms (kernel 2 and 3)
	checkCuda(cudaMalloc(&d_hist, hist_len * sizeof(uint32_t)), "malloc d_hist");
	
	//d_scan_aux is used for recursive prefix sum (kernel 2 and 3)
	//used only if aux_len > 0, to avoid allocation when 1 block is sufficient for prefix sum
	if (aux_len > 0) {
		checkCuda(cudaMalloc(&d_scan_aux, aux_len * sizeof(uint32_t)),
			"malloc d_scan_aux");
	}

	//if who called the function wants to time the execution
	if (elapsed_ms) {
		// 1 warm-up run (not timed)
		checkCuda(cudaMemcpy(d_out, d_in, bytes, cudaMemcpyDeviceToDevice),
			"memcpy warmup");
		sort_passes((uint32_t)nels, d_out, d_tmp, d_hist, d_scan_aux, lws,
			radix_bits);
		checkCuda(cudaGetLastError(), "warmup launch");
		checkCuda(cudaDeviceSynchronize(), "warmup sync");

		// Reset d_out from d_in and time only the GPU sort passes
		checkCuda(cudaMemcpy(d_out, d_in, bytes, cudaMemcpyDeviceToDevice),
			"memcpy timed");
		cudaEvent_t before, after;
		checkCuda(cudaEventCreate(&before), "event before");
		checkCuda(cudaEventCreate(&after), "event after");

		checkCuda(cudaEventRecord(before), "record before");
		sort_passes((uint32_t)nels, d_out, d_tmp, d_hist, d_scan_aux, lws,
			radix_bits);
		checkCuda(cudaGetLastError(), "timed launch");
		checkCuda(cudaEventRecord(after), "record after");
		checkCuda(cudaEventSynchronize(after), "sync after");
		checkCuda(cudaEventElapsedTime(elapsed_ms, before, after), "elapsed time");

		checkCuda(cudaEventDestroy(before), "destroy before");
		checkCuda(cudaEventDestroy(after), "destroy after");
	} else { //the caller wanted only to sort the input array
		checkCuda(cudaMemcpy(d_out, d_in, bytes, cudaMemcpyDeviceToDevice),
			"memcpy input");
		sort_passes((uint32_t)nels, d_out, d_tmp, d_hist, d_scan_aux, lws,
			radix_bits);
		checkCuda(cudaGetLastError(), "sort launch");
		checkCuda(cudaDeviceSynchronize(), "sort sync");
	}

	if (d_scan_aux) {
		checkCuda(cudaFree(d_scan_aux), "free d_scan_aux");
	}
	checkCuda(cudaFree(d_hist), "free d_hist");
	checkCuda(cudaFree(d_tmp), "free d_tmp");
}
