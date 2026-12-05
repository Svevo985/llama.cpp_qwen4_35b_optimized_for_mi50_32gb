#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

// Kernel radix top-k a singolo blocco per riga su GPU senza CUB (es. MI50 gfx906):
// per nrows <= 16 e ncols <= 65536 (score QSA da 31250 pool = 125 KB, residenti nella L2 da 4 MB),
// fonde init + 4 passate histogram/select + gather deterministico in 1 solo lancio anziche' 10 kernel,
// azzerando l'overhead di lancio (~80 us/layer) e le allocazioni temporanee dal pool.
template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_single_block(
        const float * __restrict__ src,
        int * __restrict__ dst,
        int ncols,
        int k) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;

    const float * row_src = src + (size_t) row * ncols;
    int         * row_dst = dst + (size_t) row * k;

    __shared__ int                 s_hist[NBINS];
    __shared__ int                 s_warp_eq[nwarps];
    __shared__ top_k_radix_state   s_state;
    __shared__ int                 s_gt_pos;
    __shared__ int                 s_eq_base;

    if (tid == 0) {
        s_state = {0, 0, k, 0};
        s_gt_pos = 0;
    }
    __syncthreads();

    for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
        if (tid < NBINS) {
            s_hist[tid] = 0;
        }
        __syncthreads();

        const uint32_t prefix      = s_state.prefix;
        const uint32_t prefix_mask = s_state.prefix_mask;
        for (int col = tid; col < ncols; col += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if ((key & prefix_mask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & (NBINS - 1)], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            top_k_radix_state st = s_state;
            int bin = NBINS - 1;
            while (bin > 0 && s_hist[bin] < st.rank) {
                st.rank -= s_hist[bin--];
            }
            st.prefix      |= (uint32_t) bin << shift;
            st.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
            s_state = st;
            if (shift == 0) {
                s_eq_base = k - st.rank;
            }
        }
        __syncthreads();
    }

    const uint32_t threshold = s_state.prefix;
    const ggml_cuda_thread_mask_t lt_mask = ((ggml_cuda_thread_mask_t) 1 << lane) - 1;

    // Raccolta in ordine deterministico sui pareggi (colonne piu' basse vincono)
    for (int tile = 0; tile < ncols; tile += BLOCK_SIZE) {
        const int      col   = tile + tid;
        const uint32_t key   = (col < ncols) ? top_k_float_to_ordered(row_src[col]) : 0;
        const bool     is_gt = (col < ncols) && (key > threshold);
        const bool     is_eq = (col < ncols) && (key == threshold);

        const ggml_cuda_thread_mask_t gt_ballot = ggml_cuda_ballot(is_gt);
        const int warp_gt = ggml_cuda_popc(gt_ballot);
        int warp_gt_base = 0;
        if (lane == 0 && warp_gt > 0) {
            warp_gt_base = atomicAdd(&s_gt_pos, warp_gt);
        }
        warp_gt_base = ggml_cuda_shfl(warp_gt_base, 0, warp_size);
        if (is_gt) {
            const int pos = warp_gt_base + ggml_cuda_popc(gt_ballot & lt_mask);
            row_dst[pos] = col;
        }

        if (s_eq_base < k) {
            const ggml_cuda_thread_mask_t eq_ballot = ggml_cuda_ballot(is_eq);
            const int warp_eq = ggml_cuda_popc(eq_ballot);
            if (lane == 0) {
                s_warp_eq[warp] = warp_eq;
            }
            __syncthreads();

            int eq_off = s_eq_base;
            for (int w = 0; w < warp; ++w) {
                eq_off += s_warp_eq[w];
            }
            if (is_eq) {
                const int pos = eq_off + ggml_cuda_popc(eq_ballot & lt_mask);
                if (pos < k) {
                    row_dst[pos] = col;
                }
            }
            __syncthreads();
            if (tid == 0) {
                int tot = 0;
                for (int w = 0; w < nwarps; ++w) {
                    tot += s_warp_eq[w];
                }
                s_eq_base += tot;
            }
            __syncthreads();
        }
    }
}

// Ottimizzazione D1 (MI50, 100% bit-exact): multi-CU coarse 11-bit histogram + filter + exact 21-bit refine
// con tie-breaker deterministico per colonna minima (6-bit radix su col <= 65535) sui pareggi esatti (es. 0.0f ReLU).
// Attivo esclusivamente per QSA di contesto lungo (ncols >= 4096, k >= 64) per non toccare il routing MoE (ncols=256, k=8).
// Usa array __device__ statici zero-initialized (2.03 MB totali): zero cudaMalloc/cudaMemset -> 100% compatibile con HIP Graph Capture/Replay!
static constexpr int D1_C_BITS   = 11;
static constexpr int D1_C_BINS   = 1 << D1_C_BITS; // 2048
static constexpr int D1_C_SHIFT  = 32 - D1_C_BITS; // 21
static constexpr int D1_MAX_ROWS = 4;
static constexpr int D1_MAX_CAND = 65536;

static __device__ int   d_d1_hist[D1_MAX_ROWS * D1_C_BINS];
static __device__ int   d_d1_meta[D1_MAX_ROWS * 8];
static __device__ float d_d1_cv[D1_MAX_ROWS * D1_MAX_CAND];
static __device__ int   d_d1_ci[D1_MAX_ROWS * D1_MAX_CAND];

static __global__ void top_k_d1_k1_hist11(
        const float * __restrict__ src,
        const int ncols,
        const int blocks_per_row) {
    const int row = blockIdx.x / blocks_per_row;
    const int b   = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;

    const int col_start = (int) (((int64_t) b * ncols) / blocks_per_row);
    const int col_end   = (int) (((int64_t) (b + 1) * ncols) / blocks_per_row);
    const float * row_src  = src       + (size_t) row * ncols;
    int         * row_hist = d_d1_hist + (size_t) row * D1_C_BINS;

    __shared__ int s_hist[D1_C_BINS];
    for (int i = tid; i < D1_C_BINS; i += blockDim.x) {
        s_hist[i] = 0;
    }
    __syncthreads();

    for (int col = col_start + tid; col < col_end; col += blockDim.x) {
        atomicAdd(&s_hist[top_k_float_to_ordered(row_src[col]) >> D1_C_SHIFT], 1);
    }
    __syncthreads();

    for (int i = tid; i < D1_C_BINS; i += blockDim.x) {
        const int c = s_hist[i];
        if (c > 0) {
            atomicAdd(&row_hist[i], c);
        }
    }
}

static __global__ void top_k_d1_k2_find_t11(const int k) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    int * row_hist = d_d1_hist + (size_t) row * D1_C_BINS;
    int * meta     = d_d1_meta + (size_t) row * 8;

    __shared__ int s_hist[D1_C_BINS];
    for (int i = tid; i < D1_C_BINS; i += blockDim.x) {
        s_hist[i]   = row_hist[i];
        row_hist[i] = 0; // self-reset per invocazioni successive e HIP Graph Replay
    }
    __syncthreads();

    if (tid == 0) {
        int rank = k;
        int bin  = D1_C_BINS - 1;
        while (bin > 0 && s_hist[bin] < rank) {
            rank -= s_hist[bin--];
        }
        meta[0] = bin;          // t11
        meta[1] = k - rank;     // gt_tot (strettamente > t11)
        meta[2] = rank;         // eq_need (da selezionare nel bin == t11)
        meta[3] = s_hist[bin];  // eq_tot (totale elementi nel bin == t11)
        meta[4] = 0;            // atomic gt_pos
        meta[5] = 0;            // atomic cand_pos
    }
}

static __global__ void top_k_d1_k3_filter(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int ncols,
        const int k,
        const int blocks_per_row) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int row  = blockIdx.x / blocks_per_row;
    const int b    = blockIdx.x % blocks_per_row;
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;

    int * meta = d_d1_meta + (size_t) row * 8;
    const uint32_t t11       = (uint32_t) meta[0];
    const int      gt_tot    = meta[1];
    const int      eq_need   = meta[2];
    const int      eq_tot    = meta[3];
    const bool     direct_eq = (eq_tot == eq_need);

    const int col_start = (int) (((int64_t) b * ncols) / blocks_per_row);
    const int col_end   = (int) (((int64_t) (b + 1) * ncols) / blocks_per_row);
    const float * row_src = src     + (size_t) row * ncols;
    int         * row_dst = dst     + (size_t) row * k;
    float       * row_cv  = d_d1_cv + (size_t) row * D1_MAX_CAND;
    int         * row_ci  = d_d1_ci + (size_t) row * D1_MAX_CAND;

    const ggml_cuda_thread_mask_t lt_mask = ((ggml_cuda_thread_mask_t) 1 << lane) - 1;
    for (int tile = col_start; tile < col_end; tile += blockDim.x) {
        const int      col   = tile + tid;
        const bool     valid = col < col_end;
        const float    val   = valid ? row_src[col] : 0.0f;
        const uint32_t bin   = valid ? (top_k_float_to_ordered(val) >> D1_C_SHIFT) : 0;
        const bool     is_gt = valid && (bin > t11);
        const bool     is_eq = valid && (bin == t11);

        const ggml_cuda_thread_mask_t gb = ggml_cuda_ballot(is_gt);
        const int w_gt = ggml_cuda_popc(gb);
        if (w_gt > 0) {
            int base = 0;
            if (lane == 0) {
                base = atomicAdd(&meta[4], w_gt);
            }
            base = ggml_cuda_shfl(base, 0, warp_size);
            if (is_gt) {
                row_dst[base + ggml_cuda_popc(gb & lt_mask)] = col;
            }
        }

        const ggml_cuda_thread_mask_t eb = ggml_cuda_ballot(is_eq);
        const int w_eq = ggml_cuda_popc(eb);
        if (w_eq > 0) {
            int base = 0;
            if (lane == 0) {
                base = atomicAdd(&meta[5], w_eq);
            }
            base = ggml_cuda_shfl(base, 0, warp_size);
            if (is_eq) {
                const int pos = base + ggml_cuda_popc(eb & lt_mask);
                if (direct_eq) {
                    if (gt_tot + pos < k) {
                        row_dst[gt_tot + pos] = col;
                    }
                } else if (pos < D1_MAX_CAND) {
                    row_cv[pos] = val;
                    row_ci[pos] = col;
                }
            }
        }
    }
}

static __global__ void top_k_d1_k4_refine21_exact(
        int * __restrict__ dst,
        const int k) {
    constexpr int BLOCK_SIZE = 512;
    constexpr int RBITS      = 7;
    constexpr int NBINS      = 1 << RBITS; // 128
    constexpr int warp_size  = ggml_cuda_get_physical_warp_size();

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;

    const int * meta = d_d1_meta + (size_t) row * 8;
    const uint32_t t11     = (uint32_t) meta[0];
    const int      gt_tot  = meta[1];
    const int      eq_need = meta[2];
    const int      eq_tot  = meta[3];
    if (eq_need <= 0 || eq_tot == eq_need) {
        return;
    }

    const int n_cand = min(eq_tot, D1_MAX_CAND);
    const float * row_cv  = d_d1_cv + (size_t) row * D1_MAX_CAND;
    const int   * row_ci  = d_d1_ci + (size_t) row * D1_MAX_CAND;
    int         * out_dst = dst     + (size_t) row * k + gt_tot;

    __shared__ int               s_hist[NBINS];
    __shared__ top_k_radix_state s_state;
    __shared__ int               s_out_pos;
    __shared__ int               s_eq_rem;
    __shared__ int               s_col_thresh;

    if (tid == 0) {
        s_state      = { t11 << D1_C_SHIFT, (~0u) << D1_C_SHIFT, eq_need, 0 };
        s_out_pos    = 0;
        s_eq_rem     = 0;
        s_col_thresh = 0x7fffffff;
    }
    __syncthreads();

    // 3 passate da 7 bit sui 21 bit residui (128 bin)
    for (int shift = 14; shift >= 0; shift -= RBITS) {
        if (tid < NBINS) {
            s_hist[tid] = 0;
        }
        __syncthreads();

        const uint32_t prefix      = s_state.prefix;
        const uint32_t prefix_mask = s_state.prefix_mask;
        for (int i = tid; i < n_cand; i += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(row_cv[i]);
            if ((key & prefix_mask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & (NBINS - 1)], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            top_k_radix_state st = s_state;
            int bin = NBINS - 1;
            while (bin > 0 && s_hist[bin] < st.rank) {
                st.rank -= s_hist[bin--];
            }
            st.prefix      |= (uint32_t) bin << shift;
            st.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
            s_state = st;
            if (shift == 0) {
                s_eq_rem = st.rank;
            }
        }
        __syncthreads();
    }

    const uint32_t threshold = s_state.prefix;
    const int      eq_rem    = s_eq_rem;

    // Tie-breaker esatto e deterministico per colonna minima (3 passate da 6 bit = 18 bit, copre col <= 262143)
    if (eq_rem > 0) {
        if (tid == 0) {
            s_state = { 0, 0, eq_rem, 0 };
        }
        __syncthreads();

        for (int cshift = 12; cshift >= 0; cshift -= 6) {
            if (tid < 64) {
                s_hist[tid] = 0;
            }
            __syncthreads();

            const uint32_t cpref = s_state.prefix;
            const uint32_t cmask = s_state.prefix_mask;
            for (int i = tid; i < n_cand; i += BLOCK_SIZE) {
                if (top_k_float_to_ordered(row_cv[i]) == threshold) {
                    const uint32_t c = (uint32_t) row_ci[i];
                    if ((c & cmask) == cpref) {
                        atomicAdd(&s_hist[(c >> cshift) & 63], 1);
                    }
                }
            }
            __syncthreads();

            if (tid == 0) {
                top_k_radix_state st = s_state;
                int bin = 0;
                while (bin < 63 && s_hist[bin] < st.rank) {
                    st.rank -= s_hist[bin++];
                }
                st.prefix      |= (uint32_t) bin << cshift;
                st.prefix_mask |= 63u << cshift;
                s_state = st;
            }
            __syncthreads();
        }
        if (tid == 0) {
            s_col_thresh = (int) s_state.prefix;
        }
        __syncthreads();
    }

    const int col_thresh = s_col_thresh;
    const ggml_cuda_thread_mask_t lt_mask = ((ggml_cuda_thread_mask_t) 1 << lane) - 1;
    for (int tile = 0; tile < n_cand; tile += BLOCK_SIZE) {
        const int i = tile + tid;
        bool take = false;
        if (i < n_cand) {
            const uint32_t key = top_k_float_to_ordered(row_cv[i]);
            take = (key > threshold) || (key == threshold && eq_rem > 0 && row_ci[i] <= col_thresh);
        }
        const ggml_cuda_thread_mask_t tb = ggml_cuda_ballot(take);
        const int w_tk = ggml_cuda_popc(tb);
        if (w_tk > 0) {
            int base = 0;
            if (lane == 0) {
                base = atomicAdd(&s_out_pos, w_tk);
            }
            base = ggml_cuda_shfl(base, 0, warp_size);
            if (take) {
                const int pos = base + ggml_cuda_popc(tb & lt_mask);
                if (pos < eq_need) {
                    out_dst[pos] = row_ci[i];
                }
            }
        }
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

#if !defined(CUB_TOP_K_AVAILABLE) && !defined(GGML_CUDA_USE_CUB)
    // Su HIP/MI50 senza CUB, per pochi token (nrows <= 16) e score residenti in L2 (ncols <= 65536),
    // usa il kernel single-block per evitare 10 lanci separati per layer QSA.
    if (nrows > 0 && nrows <= 16 && k > 0 && k <= ncols && ncols <= 65536) {
        static const bool opt_topk_multi_cu = []() {
            const char * v = std::getenv("GGML_MI50_OPT_TOPK_MULTI_CU");
            return v == nullptr || std::atoi(v) != 0;
        }();
        // Attiva D1 solo su vettori QSA lunghi (ncols >= 4096, k >= 64) lasciando intatto il routing MoE (ncols=256, k=8)
        if (opt_topk_multi_cu && nrows <= D1_MAX_ROWS && ncols >= 4096 && k >= 64 && k < ncols && k <= 4096) {
            const int blocks_per_row = (nrows <= 3) ? 20 : 15;
            top_k_d1_k1_hist11<<<(int) nrows * blocks_per_row, 256, 0, stream>>>(
                src0_d, (int) ncols, blocks_per_row);
            top_k_d1_k2_find_t11<<<(int) nrows, 256, 0, stream>>>((int) k);
            top_k_d1_k3_filter<<<(int) nrows * blocks_per_row, 256, 0, stream>>>(
                src0_d, dst_d, (int) ncols, (int) k, blocks_per_row);
            top_k_d1_k4_refine21_exact<<<(int) nrows, 512, 0, stream>>>(dst_d, (int) k);
            return;
        }
        constexpr int BLOCK_SIZE = 512;
        constexpr int RADIX_BITS = 8;
        top_k_radix_single_block<BLOCK_SIZE, RADIX_BITS><<<(int) nrows, BLOCK_SIZE, 0, stream>>>(
            src0_d, dst_d, (int) ncols, (int) k);
        return;
    }
#endif

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
