#include "gpu_onesweep_radix_sort.hpp"

#include <cuda_runtime.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

#define WARP_SIZE 32
#define ITEMS_PER_THREAD 4
#define RADIX_BITS 8
#define BUCKETS 256
#define PASSES 4
#define MAX_NELS (1u << 30)

// 32-bit status counter layout (Adinets & Merrill, Fig. 6):
//   bits [31:30] = status (0 = N not ready, 1 = L local count, 2 = G global inclusive sum)
//   bits [29:0]  = 30-bit value
#define STATUS_SHIFT 30u
#define STATUS_NOT_READY 0u
#define STATUS_LOCAL 1u
#define STATUS_GLOBAL 2u
#define VALUE_MASK 0x3FFFFFFFu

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

// Returns 1 if lws is in {256, 512, 1024}, 0 otherwise.
int gpu_onesweep_lws_valid(unsigned lws)
{
	return lws == 256 || lws == 512 || lws == 1024;
}

// Computes temporary VRAM (in bytes) required by radix_sort_gpu_onesweep:
//   nels for d_tmp,
//   PASSES * BUCKETS for d_global_hist,
//   num_tiles * BUCKETS for d_status (linear decoupled look-back table),
//   1 for d_tile_counter.
size_t gpu_onesweep_radix_sort_temp_bytes(size_t nels, unsigned lws)
{
	if (!gpu_onesweep_lws_valid(lws)) {
		error("lws must be 256, 512, or 1024");
	}
	if (nels >= MAX_NELS) {
		error("nels must be < 2^30 (30-bit look-back counter limit)");
	}
	if (nels <= 1) {
		return 0;
	}

	size_t tile_size = (size_t)ITEMS_PER_THREAD * lws;
	size_t num_tiles = (nels + tile_size - 1) / tile_size;
	size_t elems = nels + (size_t)PASSES * BUCKETS + num_tiles * BUCKETS + 1;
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

	if (lane == WARP_SIZE - 1) {
		s_warp_totals[warp_index] = warp_incl;
	}
	__syncthreads();

	if (warp_index == 0) {
		uint32_t w = (lane < num_warps) ? s_warp_totals[lane] : 0u;
		uint32_t w_incl = warp_inclusive_scan(w, lane);
		if (lane < num_warps) {
			s_warp_totals[lane] = w_incl - w;
		}
		if (lane == num_warps - 1) {
			s_warp_totals[num_warps] = w_incl;
		}
	}
	__syncthreads();

	if (block_total_out) {
		*block_total_out = s_warp_totals[num_warps];
	}

	return warp_excl + s_warp_totals[warp_index];
}

// Kernel 1 (Upfront Histogram, paper Fig. 5): computes global digit counts for
// all 4 8-bit digit places in a single tile-cyclic pass over d_in.
// Global histogram is a 4x256 grid: rows are the 4 radixes (8-bit digits),
// columns are the 256 possible byte values.
// Kernel 1 is launched with <<<hist_blocks, BUCKETS>>>:
// - Grid size (hist_blocks ≈ sm_count * 4): decoupled from input length; uses
//   just enough blocks to saturate all SMs via a grid-stride loop while
//   keeping final global atomicAdd contention on d_global_hist low.
// - Block size (BUCKETS = 256 threads): matches the histogram width so each
//   thread cleanly zeroes and flushes 4 entries of s_hist[4 * 256] (one per pass).
__global__
void global_histogram_k(uint32_t nels, const uint32_t * __restrict__ d_in,
	uint32_t * __restrict__ d_global_hist)
{
	//copy of the global histogram into shared memory (size PASSES * BUCKETS = 1024, same as global histogram)
	__shared__ uint32_t s_hist[PASSES * BUCKETS];

	//initialize shared memory to 0
	unsigned tid = threadIdx.x;
	for (unsigned i = tid; i < PASSES * BUCKETS; i += blockDim.x) {
		s_hist[i] = 0u;
	}
	__syncthreads();

	//grid-stride loop: each thread processes elements idx, idx + stride, idx + 2*stride, ... 
	size_t stride = (size_t)gridDim.x * blockDim.x; //total number of threads in the grid
	size_t idx = (size_t)blockIdx.x * blockDim.x + tid; //global idx of the current thread
	
	if (((uintptr_t)d_in & 15u) == 0u) { //d_in is multiple of 16 bytes? (d_in is aligned to 16 bytes?)
		size_t nquarts = nels / 4u;
		const uint4 *d_in_vec = reinterpret_cast<const uint4 *>(d_in);
		for (size_t q = idx; q < nquarts; q += stride) { //grid-stride loop over quads of d_in
			uint4 v = d_in_vec[q];
			uint32_t keys[4] = {v.x, v.y, v.z, v.w};
			for (unsigned k = 0; k < 4; ++k) { //for each key
				uint32_t key = keys[k];
				atomicAdd(&s_hist[0 * BUCKETS + (key & 0xFFu)], 1u); //for the first byte
				atomicAdd(&s_hist[1 * BUCKETS + ((key >> 8) & 0xFFu)], 1u); //for the second byte
				atomicAdd(&s_hist[2 * BUCKETS + ((key >> 16) & 0xFFu)], 1u); //for the third byte
				atomicAdd(&s_hist[3 * BUCKETS + (key >> 24)], 1u); //for the fourth byte
			}
		}

		// Handle remaining tail elements by threads of block 0
		size_t tail_base = nquarts * 4u;
		if (blockIdx.x == 0 && tail_base + tid < nels) {
			uint32_t key = d_in[tail_base + tid];
			atomicAdd(&s_hist[0 * BUCKETS + (key & 0xFFu)], 1u); //for the first byte
			atomicAdd(&s_hist[1 * BUCKETS + ((key >> 8) & 0xFFu)], 1u); //for the second byte
			atomicAdd(&s_hist[2 * BUCKETS + ((key >> 16) & 0xFFu)], 1u); //for the third byte
			atomicAdd(&s_hist[3 * BUCKETS + (key >> 24)], 1u); //for the fourth byte
		}
	} else { //d_in is not multiple of 16 bytes
		for (size_t i = idx; i < nels; i += stride) {
			uint32_t key = d_in[i];
			atomicAdd(&s_hist[0 * BUCKETS + (key & 0xFFu)], 1u);
			atomicAdd(&s_hist[1 * BUCKETS + ((key >> 8) & 0xFFu)], 1u);
			atomicAdd(&s_hist[2 * BUCKETS + ((key >> 16) & 0xFFu)], 1u);
			atomicAdd(&s_hist[3 * BUCKETS + (key >> 24)], 1u);
		}
	}
	__syncthreads();

	//copy shared memory to global memory
	for (unsigned i = tid; i < PASSES * BUCKETS; i += blockDim.x) {
		uint32_t count = s_hist[i];
		if (count > 0u) {
			atomicAdd(&d_global_hist[i], count);
		}
	}
}

// Kernel 2 (Exclusive Sum, paper Fig. 5): computes exclusive prefix sums
// independently for each of the 4 global digit histograms (launch <<<4, 256>>>).
// each block handles a row of the global histogram (256 elements, one per PASS)
__global__
void global_hist_scan_k(uint32_t * __restrict__ d_global_hist)
{
	__shared__ uint32_t s_warp_totals[(BUCKETS / WARP_SIZE) + 1];

	unsigned idx = blockIdx.x * BUCKETS + threadIdx.x;
	uint32_t val = d_global_hist[idx];
	uint32_t excl = block_exclusive_scan(val, s_warp_totals, NULL);
	d_global_hist[idx] = excl;
}

// Kernel 3 (Chained Scan Digit-Binning, paper Figs. 6-8):
//   1. Dynamic tile_id allocation via atomicAdd (forward-progress guarantee).
//   2. Tile load + stable 8-pass 1-bit local sort in Shared Memory (Step 3 reuse).
//   3. Atomic-free local bucket start & count boundary scan.
//   4. 256 concurrent Decoupled Look-Back prefix sums (1 thread per digit).
//   5. Coalesced Global Memory scatter into d_dst.
//  Kernel 3 is launched with <<<num_tiles, lws>>>: 

__global__
void onesweep_pass_k(uint32_t nels, const uint32_t * __restrict__ d_src,
	uint32_t * __restrict__ d_dst, const uint32_t * __restrict__ d_global_offs, //global offsets is the old global histogram
	uint32_t * __restrict__ d_status, uint32_t * __restrict__ d_tile_counter,
	unsigned pass)
{
	extern __shared__ uint32_t s_mem[];

	unsigned tid = threadIdx.x;
	unsigned tile_size = ITEMS_PER_THREAD * blockDim.x; // 4 * lws (1024, 2048 o 4096)
	unsigned shift = pass * RADIX_BITS;                 // 0, 8, 16 o 24 bit
	unsigned num_warps = blockDim.x / WARP_SIZE;        // 8, 16 o 32 warp

	uint32_t *s_keys_a = s_mem;                         //ping pong buffers for sorting (size tile_size)
	uint32_t *s_keys_b = s_keys_a + tile_size;          //ping pong buffers for sorting (size tile_size)
	uint32_t *s_local_start = s_keys_b + tile_size;     //where a digit starts in the current tile (size 256)
	uint32_t *s_local_end = s_local_start + BUCKETS;    //where a digit ends in the current tile (size 256)
	uint32_t *s_tile_offset = s_local_end + BUCKETS;    //tile offset for each bucket (size 256)
	uint32_t *s_warp_totals = s_tile_offset + BUCKETS; 	//warp totals for each bucket (size num_warps + 1)
	uint32_t *s_tile_id = s_warp_totals + num_warps + 1;

	// Step 1: dynamically assign tile_id so active blocks process tiles in order.
	// each block adds 1 to d_tile_counter, so each block gets a unique tile_id.
	// this is done using atomicAdd to avoid race conditions.
	// why not s_tile_id[0] = blockIdx.x ?
	// because CUDA does not guarantee block scheduling order: if higher-indexed
	// blocks were scheduled first while lower-indexed blocks waited in queue,
	// active blocks spinning in decoupled look-back (Step 4) for earlier tiles
	// would occupy all SMs and prevent those tiles from ever running (deadlock).
	// Dynamic assignment ensures lower tile_ids always belong to already-active blocks.
	if (tid == 0) {
		s_tile_id[0] = atomicAdd(d_tile_counter, 1u);
	}
	__syncthreads();
	unsigned tile_id = s_tile_id[0];

	// Step 2: load tile into Shared Memory and run stable 8-pass 1-bit local sort.
	size_t block_base = (size_t)tile_id * tile_size;	//global index of the first element in the current tile
	unsigned valid = (block_base < nels) ? (unsigned)(nels - block_base) : 0u;
	if (valid > tile_size) {
		valid = tile_size;
	}

	unsigned base = ITEMS_PER_THREAD * tid;
	//full and aligned block -> load 4 words at a time (16 bytes)
	if (valid == tile_size && (((uintptr_t)d_src & 15u) == 0u)) {
		const uint4 *d_src_vec = reinterpret_cast<const uint4 *>(d_src);
		uint4 v = d_src_vec[(size_t)tile_id * blockDim.x + tid];
		s_keys_a[base + 0] = v.x;
		s_keys_a[base + 1] = v.y;
		s_keys_a[base + 2] = v.z;
		s_keys_a[base + 3] = v.w;
	} else { //padding
		for (unsigned k = 0; k < ITEMS_PER_THREAD; ++k) {
			unsigned idx = base + k;
			s_keys_a[idx] = (idx < valid) ? d_src[block_base + idx] : UINT_MAX;
		}
	}

	//initializing to 0 s_local_start and s_local_end for each bucket
	if (tid < BUCKETS) {
		s_local_start[tid] = 0u;
		s_local_end[tid] = 0u;
	}
	__syncthreads();

	uint32_t *s_src = s_keys_a;
	uint32_t *s_dst = s_keys_b;
	//1-bit local stable sort 
	for (unsigned b = 0; b < RADIX_BITS; ++b) {
		unsigned bit_pos = shift + b;
		uint32_t k0 = s_src[base + 0];
		uint32_t k1 = s_src[base + 1];
		uint32_t k2 = s_src[base + 2];
		uint32_t k3 = s_src[base + 3];

		//1 if bit is 0, 0 if bit is 1
		uint32_t z0 = 1u - ((k0 >> bit_pos) & 1u);
		uint32_t z1 = 1u - ((k1 >> bit_pos) & 1u);
		uint32_t z2 = 1u - ((k2 >> bit_pos) & 1u);
		uint32_t z3 = 1u - ((k3 >> bit_pos) & 1u);

		uint32_t total_zeros = 0u;
		uint32_t z_off = block_exclusive_scan(z0 + z1 + z2 + z3, s_warp_totals,
			&total_zeros);

		//if bit is 0, place it in the first part of the tile (z_off)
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

	// Step 3: record local start and end index for every digit present in this tile.
	// valid is the number of elements in the current tile (4*bloclDim)
	// each thread examines 4 elements at a time (block-stride loop)
	for (unsigned idx = tid; idx < valid; idx += blockDim.x) {
		unsigned d = (s_keys_a[idx] >> shift) & 0xFFu;
		// a digit is the first of his group if it is the first element in the tile or if it is different from the previous element
		if (idx == 0 || d != ((s_keys_a[idx - 1] >> shift) & 0xFFu)) {
			s_local_start[d] = idx;
		}
		// a digit is the last of his group if it is the last element in the tile or if it is different from the next element
		if (idx + 1 == valid || d != ((s_keys_a[idx + 1] >> shift) & 0xFFu)) {
			s_local_end[d] = idx + 1;
		}
	}
	__syncthreads();

	// Step 4: Decoupled Look-Back (thread i handles digit i for i in 0..255).
	// d_status stores a 32-bit word for each (tile, digit) pair, packed as:
	//   - bits [31:30] (2 bits):  publication status of the tile
	//   - bits [29:0]  (30 bits): digit count (either local or global inclusive)
	// States:
	//   0: STATUS_NOT_READY (tile has not published its local count yet; spin-wait)
	//   1: STATUS_LOCAL     (tile published only its own local_count; accumulate and keep looking back)
	//   2: STATUS_GLOBAL    (tile published the inclusive sum from tile 0 up to itself; accumulate and stop)
	
	// Only the first 256 threads participate (thread tid handles digit tid).
	if (tid < BUCKETS) {
		//how many times my digit appear in the current tile?
		uint32_t local_count = s_local_end[tid] - s_local_start[tid];
		uint32_t excl_prefix = 0u;

		//the first tile has no previous tile, so exclusive prefix is 0
		if (tile_id == 0) {
			//write the word [STATUS_GLOBAL | LOCAL_COUNT]
			uint32_t word = (STATUS_GLOBAL << STATUS_SHIFT) | (local_count & VALUE_MASK);
			atomicExch(&d_status[tid], word);
		} else {
			//write the word [STATUS_LOCAL | LOCAL_COUNT]
			uint32_t local_word = (STATUS_LOCAL << STATUS_SHIFT) | (local_count & VALUE_MASK);
			atomicExch(&d_status[(size_t)tile_id * BUCKETS + tid], local_word);
			int pred = (int)tile_id - 1;
			//accumulate counts from previous tiles
			//go back up one tile at a time and sum until finding a tile with STATUS_GLOBAL
			while (pred >= 0) {
				uint32_t word = atomicAdd(&d_status[(size_t)pred * BUCKETS + tid], 0u);
				uint32_t status = word >> STATUS_SHIFT;
				if (status == STATUS_NOT_READY) {
					continue;
				}
				excl_prefix += (word & VALUE_MASK);
				if (status == STATUS_GLOBAL) {
					break;
				}
				--pred;
			}
			//update with STATUS_GLOBAL and the total count (inclusive prefix sum)
			uint32_t global_word = (STATUS_GLOBAL << STATUS_SHIFT) | ((excl_prefix + local_count) & VALUE_MASK);
			atomicExch(&d_status[(size_t)tile_id * BUCKETS + tid], global_word);
		}

		//update the starting address for each digit in the current tile
		s_tile_offset[tid] = d_global_offs[pass * BUCKETS + tid] + excl_prefix;
	}
	__syncthreads();

	// Step 5: coalesced Global Memory scatter.
	//each thread reads 4 elements from the local shared memory tile and write them to global memory in the correct position
	for (unsigned idx = tid; idx < valid; idx += blockDim.x) {
		uint32_t key = s_keys_a[idx];
		unsigned d = (key >> shift) & 0xFFu;
		uint32_t local_rank = idx - s_local_start[d];
		d_dst[s_tile_offset[d] + local_rank] = key;
	}
}

// Runs the complete Onesweep pipeline (upfront histogram, exclusive sum, and
// 4 chained-scan passes) with zero host-device sync inside the pass loop.
// d_in is read-only; final sorted output lands in d_out (4 is even).
static void run_onesweep(uint32_t nels, const uint32_t *d_in, uint32_t *d_out,
	uint32_t *d_tmp, uint32_t *d_global_hist, uint32_t *d_status,
	uint32_t *d_tile_counter, unsigned lws, unsigned hist_blocks)
{
	size_t tile_size = (size_t)ITEMS_PER_THREAD * lws;
	unsigned num_tiles = (unsigned)(((size_t)nels + tile_size - 1) / tile_size);
	size_t status_bytes = (size_t)num_tiles * BUCKETS * sizeof(uint32_t);
	size_t pass_shmem = (2 * tile_size + 3 * (size_t)BUCKETS +
		(size_t)(lws / WARP_SIZE) + 2) * sizeof(uint32_t);

	// Phase 1 & 2: upfront global histogram + exclusive prefix sum.
	//setting d_global_hist to zero
	checkCuda(cudaMemsetAsync(d_global_hist, 0, PASSES * BUCKETS * sizeof(uint32_t)),
		"memset d_global_hist");
	global_histogram_k<<<hist_blocks, BUCKETS>>>(nels, d_in, d_global_hist);
	global_hist_scan_k<<<PASSES, BUCKETS>>>(d_global_hist);

	// Phase 3: 4 single-pass chained-scan binning iterations.
	// Pass 0: d_in -> d_tmp, Pass 1: d_tmp -> d_out,
	// Pass 2: d_out -> d_tmp, Pass 3: d_tmp -> d_out.
	for (unsigned pass = 0; pass < PASSES; ++pass) {
		const uint32_t *d_src = (pass == 0) ? d_in : ((pass & 1u) ? d_tmp : d_out);
		uint32_t *d_dst = (pass & 1u) ? d_out : d_tmp;

		checkCuda(cudaMemsetAsync(d_status, 0, status_bytes), "memset d_status");
		checkCuda(cudaMemsetAsync(d_tile_counter, 0, sizeof(uint32_t)),
			"memset d_tile_counter");

		onesweep_pass_k<<<num_tiles, lws, pass_shmem>>>(
			nels, d_src, d_dst, d_global_hist, d_status, d_tile_counter, pass);
	}
}

void radix_sort_gpu_onesweep(size_t nels, const uint32_t *d_in, uint32_t *d_out,
	unsigned lws, float *elapsed_ms)
{
	if (!gpu_onesweep_lws_valid(lws)) {
		error("lws must be 256, 512, or 1024");
	}
	if (nels >= MAX_NELS) {
		error("nels must be < 2^30 (30-bit look-back counter limit)");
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
	unsigned num_tiles = (unsigned)((nels + tile_size - 1) / tile_size);

	int dev = 0;
	int sm_count = 0;	//number of streaming multiprocessors in the device
	checkCuda(cudaGetDevice(&dev), "get device");
	checkCuda(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev),
		"get sm count");
	//launch global histogram on 4 blocks per sm
	unsigned hist_blocks = (unsigned)sm_count * 4;
	if (hist_blocks > num_tiles) {
		hist_blocks = num_tiles;
	}
	if (hist_blocks == 0) {
		hist_blocks = 1;
	}

	uint32_t *d_tmp = NULL;
	uint32_t *d_global_hist = NULL;
	uint32_t *d_status = NULL;
	uint32_t *d_tile_counter = NULL;

	checkCuda(cudaMalloc(&d_tmp, nels * sizeof(uint32_t)), "malloc d_tmp");
	checkCuda(cudaMalloc(&d_global_hist, PASSES * BUCKETS * sizeof(uint32_t)),
		"malloc d_global_hist");
	checkCuda(cudaMalloc(&d_status, (size_t)num_tiles * BUCKETS * sizeof(uint32_t)),
		"malloc d_status");
	checkCuda(cudaMalloc(&d_tile_counter, sizeof(uint32_t)), "malloc d_tile_counter");

	if (elapsed_ms) {
		// 1 warm-up run (not timed)
		run_onesweep((uint32_t)nels, d_in, d_out, d_tmp, d_global_hist,
			d_status, d_tile_counter, lws, hist_blocks);
		checkCuda(cudaGetLastError(), "warmup launch");
		checkCuda(cudaDeviceSynchronize(), "warmup sync");

		// Timed run (d_in is untouched)
		cudaEvent_t before, after;
		checkCuda(cudaEventCreate(&before), "event before");
		checkCuda(cudaEventCreate(&after), "event after");

		checkCuda(cudaEventRecord(before), "record before");
		run_onesweep((uint32_t)nels, d_in, d_out, d_tmp, d_global_hist,
			d_status, d_tile_counter, lws, hist_blocks);
		checkCuda(cudaGetLastError(), "timed launch");
		checkCuda(cudaEventRecord(after), "record after");
		checkCuda(cudaEventSynchronize(after), "sync after");
		checkCuda(cudaEventElapsedTime(elapsed_ms, before, after), "elapsed time");

		checkCuda(cudaEventDestroy(before), "destroy before");
		checkCuda(cudaEventDestroy(after), "destroy after");
	} else {
		run_onesweep((uint32_t)nels, d_in, d_out, d_tmp, d_global_hist,
			d_status, d_tile_counter, lws, hist_blocks);
		checkCuda(cudaGetLastError(), "sort launch");
		checkCuda(cudaDeviceSynchronize(), "sort sync");
	}

	checkCuda(cudaFree(d_tile_counter), "free d_tile_counter");
	checkCuda(cudaFree(d_status), "free d_status");
	checkCuda(cudaFree(d_global_hist), "free d_global_hist");
	checkCuda(cudaFree(d_tmp), "free d_tmp");
}
