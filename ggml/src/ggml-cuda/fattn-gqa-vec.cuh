#pragma once

#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn.cuh"

// ═══════════════════════════════════════════════════════════════════════════════
// Dedicated GQA-Batched Vector FlashAttention Kernel for AMD gfx906 (Vega 20 / MI50)
// Reads Q4_0 K and V tiles (64 positions) from HBM2 once per G_sub query heads,
// eliminating F16 shadow KV allocation/conversion and redundant KV reads.
// Supports arbitrary gqa_ratio divisible by G_sub (e.g., G=8 via G_sub=8 for N<=4
// and G_sub=4 for N=5..9, G=6 via G_sub=6, G=4 via G_sub=4).
// ═══════════════════════════════════════════════════════════════════════════════

#if defined(GGML_USE_HIP)

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif

struct __align__(4) block_q4_0_pair_gfx906 {
    uint32_t w[9];
};

template <int D, int N, int G_sub, bool use_logit_softcap>
__launch_bounds__(256, 2)
static __global__ void flash_attn_ext_gqa_vec(
        const char * __restrict__ Q_ptr,
        const char * __restrict__ K_ptr,
        const char * __restrict__ V_ptr,
        const char * __restrict__ mask_ptr,
        const char * __restrict__ sinks_ptr,
        const int  * __restrict__ KV_max_ptr,
        float      * __restrict__ dst_ptr,
        float2     * __restrict__ dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int32_t nb32, const int64_t nb33) {
    ggml_cuda_pdl_lc();
#ifdef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(sinks_ptr);
    GGML_UNUSED(KV_max_ptr);
    GGML_UNUSED(max_bias);
    GGML_UNUSED(m0);
    GGML_UNUSED(m1);
    GGML_UNUSED(n_head_log2);
    GGML_UNUSED(ne00);
    GGML_UNUSED(ne03);
    GGML_UNUSED(ne10);
    GGML_UNUSED(ne13);
    GGML_UNUSED(ne31);
    GGML_UNUSED(ne32);
    GGML_UNUSED(nb32);

    constexpr int C = G_sub * N;
    constexpr int C_PAD = (C + 3) & ~3; // 16-byte aligned row stride for 128-bit LDS loads
    static_assert(C <= 36, "C must be <= 36");
    static_assert(D == 256, "D must be 256");

    const int tid = threadIdx.x; // 0..255 (4 Wave64)

    const int gqa_ratio         = ne02 / ne12;
    const int gqa_groups_per_kv = gqa_ratio / G_sub;
    const int kv_sub_total      = ne12 * gqa_groups_per_kv;

    // Grid mapping:
    // blockIdx.x = 0 (all N tokens evaluated together)
    // blockIdx.y = split-k partition index
    // blockIdx.z = (sequence * ne12 + kv_head) * gqa_groups_per_kv + sub_group
    const int sequence  = blockIdx.z / kv_sub_total;
    const int rem       = blockIdx.z - sequence * kv_sub_total;
    const int kv_head   = rem / gqa_groups_per_kv;
    const int sub_group = rem - kv_head * gqa_groups_per_kv;

    const char * K_base = K_ptr + nb13 * sequence + nb12 * kv_head;
    const char * V_base = V_ptr + nb23 * sequence + nb22 * kv_head;

    // K_qs_lds: 64 positions x 33 dwords (odd stride 33 avoids LDS bank conflicts)
    // K_d_lds:  64 positions x 8 half scales
    __shared__ uint32_t K_qs_lds[64][33];
    __shared__ half     K_d_lds[64][8];

    // Quantized Q in LDS for C columns
    __shared__ uint32_t Q_qs_lds[C][64];
    __shared__ float2   Q_ds_lds[C][8];

    // Running online softmax state in LDS across tiles
    __shared__ float running_KQ_max_lds[C];
    __shared__ float running_KQ_sum_lds[C];
    __shared__ float scale_prev_lds[C];

    // P_lds for PV phase with 16-byte aligned row stride
    union SharedP {
        char dummy;
        float P_lds[64][C_PAD];
    };
    __shared__ SharedP shared_p;
    float (*P_lds)[C_PAD] = shared_p.P_lds;

    // Phase 1: Quantize Q columns into Q_qs_lds and Q_ds_lds (once per launch)
    #pragma unroll
    for (int col = 0; col < C; ++col) {
        const int g    = col / N;
        const int j    = col % N;
        const int head = kv_head * gqa_ratio + sub_group * G_sub + g;

        const float * Q_col = (const float *)(Q_ptr + nb03 * sequence + nb02 * head + nb01 * j);
        const float val = Q_col[tid] * scale;

        const int ib   = tid / 32; // block 0..7
        const int lane = tid % 32; // lane 0..31

        float amax = fabsf(val);
        float sum  = val;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, mask, 32));
            sum  +=            __shfl_xor(sum,  mask, 32);
        }

        const float d = amax / 127.0f;
        const int8_t q8 = (d != 0.0f) ? (int8_t)roundf(val / d) : 0;

        if (lane == 0) {
            Q_ds_lds[col][ib] = make_float2(d, sum);
        }

        const int lane_in_wave = tid % 64;
        const int base_lane = (lane_in_wave & ~3);
        const int q0 = __shfl(q8, base_lane + 0, 64);
        const int q1 = __shfl(q8, base_lane + 1, 64);
        const int q2 = __shfl(q8, base_lane + 2, 64);
        const int q3 = __shfl(q8, base_lane + 3, 64);

        if ((lane & 3) == 0) {
            const uint32_t packed = ((uint32_t)(uint8_t)q0) |
                                   (((uint32_t)(uint8_t)q1) << 8) |
                                   (((uint32_t)(uint8_t)q2) << 16) |
                                   (((uint32_t)(uint8_t)q3) << 24);
            const int dw_in_blk = lane / 4; // 0..7
            Q_qs_lds[col][ib * 8 + dw_in_blk] = packed;
        }
    }

    if (tid < C) {
        running_KQ_max_lds[tid] = -1e30f;
        running_KQ_sum_lds[tid] = 0.0f;
        scale_prev_lds[tid]     = 1.0f;
    }
    __syncthreads();

    const int pg = tid & 15;
    const int cg = tid >> 4;

    const int pos[4] = { pg + 0, pg + 16, pg + 32, pg + 48 };
    constexpr int COLS_PER_CG = (C + 15) / 16;

    const int d = tid;
    float PV_acc[C] = { 0.0f };

    const int v_ib          = d / 32;
    const int v_ie          = d % 32;
    const int v_dw          = (v_ie >= 16 ? (v_ie - 16) : v_ie) / 4;
    const int v_qs_offset   = v_ib * 4 + v_dw;
    const int v_shift_total = (v_ie >= 16 ? 4 : 0) + (v_ie % 4) * 8;

    const int tile_step = 64 * gridDim.y;
    const int k_start   = blockIdx.y * 64;

    for (int k_VKQ_0 = k_start; k_VKQ_0 < ne11; k_VKQ_0 += tile_step) {

        // Step A: Load 64 positions of K tile from HBM2 into LDS (aligned)
        {
            const int p_pos    = tid / 4;
            const int p_pair   = tid % 4;
            const int k_global = k_VKQ_0 + p_pos;

            if (k_global < ne11) {
                const char * K_row = K_base + (int64_t) k_global * nb11;
                const auto * pairs = reinterpret_cast<const block_q4_0_pair_gfx906 *>(K_row);
                const uint32_t * p32 = pairs[p_pair].w;

                const uint16_t raw_d0 = static_cast<uint16_t>(p32[0] & 0x0000FFFFu);
                const uint16_t raw_d1 = static_cast<uint16_t>(p32[4] >> 16);
                K_d_lds[p_pos][p_pair * 2 + 0] = *reinterpret_cast<const half *>(&raw_d0);
                K_d_lds[p_pos][p_pair * 2 + 1] = *reinterpret_cast<const half *>(&raw_d1);

#if defined(__gfx906__)
                K_qs_lds[p_pos][p_pair * 8 + 0] = __builtin_amdgcn_alignbyte(p32[1], p32[0], 2);
                K_qs_lds[p_pos][p_pair * 8 + 1] = __builtin_amdgcn_alignbyte(p32[2], p32[1], 2);
                K_qs_lds[p_pos][p_pair * 8 + 2] = __builtin_amdgcn_alignbyte(p32[3], p32[2], 2);
                K_qs_lds[p_pos][p_pair * 8 + 3] = __builtin_amdgcn_alignbyte(p32[4], p32[3], 2);
#else
                K_qs_lds[p_pos][p_pair * 8 + 0] = (p32[0] >> 16) | (p32[1] << 16);
                K_qs_lds[p_pos][p_pair * 8 + 1] = (p32[1] >> 16) | (p32[2] << 16);
                K_qs_lds[p_pos][p_pair * 8 + 2] = (p32[2] >> 16) | (p32[3] << 16);
                K_qs_lds[p_pos][p_pair * 8 + 3] = (p32[3] >> 16) | (p32[4] << 16);
#endif
                K_qs_lds[p_pos][p_pair * 8 + 4] = p32[5];
                K_qs_lds[p_pos][p_pair * 8 + 5] = p32[6];
                K_qs_lds[p_pos][p_pair * 8 + 6] = p32[7];
                K_qs_lds[p_pos][p_pair * 8 + 7] = p32[8];
            } else {
                K_d_lds[p_pos][p_pair * 2 + 0] = __float2half(0.0f);
                K_d_lds[p_pos][p_pair * 2 + 1] = __float2half(0.0f);
                #pragma unroll
                for (int dw = 0; dw < 8; ++dw) {
                    K_qs_lds[p_pos][p_pair * 8 + dw] = 0;
                }
            }
        }
        __syncthreads();

        // Step B & C: Unified KQ Dot Product & Online Softmax
        #pragma unroll
        for (int sub_col = 0; sub_col < COLS_PER_CG; ++sub_col) {
            const int col = cg * COLS_PER_CG + sub_col;
            if (col >= C) continue;

            const int token_idx = col % N;

            float S_acc[4];

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float s = 0.0f;

                #pragma unroll 1
                for (int ib = 0; ib < 8; ++ib) {
                    const float kd = __half2float(K_d_lds[pos[i]][ib]);
                    const float2 q_ds = Q_ds_lds[col][ib];

                    int sum = 0;

                    #pragma unroll
                    for (int dw = 0; dw < 4; ++dw) {
                        const int qs_offset = ib * 4 + dw;
                        const uint32_t k_dw = K_qs_lds[pos[i]][qs_offset];
                        const uint32_t k_lo = (k_dw >> 0) & 0x0F0F0F0Fu;
                        const uint32_t k_hi = (k_dw >> 4) & 0x0F0F0F0Fu;

                        const uint32_t q_lo = Q_qs_lds[col][ib * 8 + dw];
                        const uint32_t q_hi = Q_qs_lds[col][ib * 8 + 4 + dw];

                        sum = ggml_cuda_dp4a(k_lo, q_lo, sum);
                        sum = ggml_cuda_dp4a(k_hi, q_hi, sum);
                    }

                    s += kd * (sum * q_ds.x - 8.0f * q_ds.y);
                }

                int k_global = k_VKQ_0 + pos[i];
#if defined(__AMDGCN__)
                asm volatile("" : "+v"(k_global));
#endif
                if (k_global < ne11) {
                    if constexpr (use_logit_softcap) {
                        s = logit_softcap * tanhf(s);
                    }
                    if (mask_ptr) {
                        const half * maskh = (const half *)(mask_ptr + nb33 * (sequence % ne33) + (int64_t) nb31 * token_idx);
                        s += __half2float(maskh[k_global]);
                    }
                } else {
                    s = -1e30f;
                }
                S_acc[i] = s;
            }

            float local_max = -1e30f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (S_acc[i] > -1e20f) {
                    local_max = fmaxf(local_max, S_acc[i]);
                }
            }
            local_max = warp_reduce_max<16>(local_max);

            const float prev_max = running_KQ_max_lds[col];
            float new_max;
            float scale_prev;

            if (local_max <= -1e20f) {
                new_max    = prev_max;
                scale_prev = 1.0f;
            } else if (prev_max <= -1e20f) {
                new_max    = local_max;
                scale_prev = 0.0f;
            } else {
                new_max = fmaxf(prev_max, local_max);
                scale_prev = expf(prev_max - new_max);
            }

            float exp_sum = 0.0f;
            float P_val[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (S_acc[i] > -1e20f) {
                    P_val[i] = expf(S_acc[i] - new_max);
                } else {
                    P_val[i] = 0.0f;
                }
                exp_sum += P_val[i];
            }
            exp_sum = warp_reduce_sum<16>(exp_sum);

            if (pg == 0) {
                running_KQ_max_lds[col] = new_max;
                scale_prev_lds[col]     = scale_prev;
                running_KQ_sum_lds[col] = running_KQ_sum_lds[col] * scale_prev + exp_sum;
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                P_lds[pos[i]][col] = P_val[i];
            }
        }
        __syncthreads();

        // Step D: Load 64 positions of V tile into LDS (overlaying K) & PV multiply
        {
            const int p_pos    = tid / 4;
            const int p_pair   = tid % 4;
            const int k_global = k_VKQ_0 + p_pos;

            if (k_global < ne11) {
                const char * V_row = V_base + (int64_t) k_global * nb21;
                const auto * pairs = reinterpret_cast<const block_q4_0_pair_gfx906 *>(V_row);
                const uint32_t * p32 = pairs[p_pair].w;

                const uint16_t raw_d0 = static_cast<uint16_t>(p32[0] & 0x0000FFFFu);
                const uint16_t raw_d1 = static_cast<uint16_t>(p32[4] >> 16);
                K_d_lds[p_pos][p_pair * 2 + 0] = *reinterpret_cast<const half *>(&raw_d0);
                K_d_lds[p_pos][p_pair * 2 + 1] = *reinterpret_cast<const half *>(&raw_d1);

#if defined(__gfx906__)
                K_qs_lds[p_pos][p_pair * 8 + 0] = __builtin_amdgcn_alignbyte(p32[1], p32[0], 2);
                K_qs_lds[p_pos][p_pair * 8 + 1] = __builtin_amdgcn_alignbyte(p32[2], p32[1], 2);
                K_qs_lds[p_pos][p_pair * 8 + 2] = __builtin_amdgcn_alignbyte(p32[3], p32[2], 2);
                K_qs_lds[p_pos][p_pair * 8 + 3] = __builtin_amdgcn_alignbyte(p32[4], p32[3], 2);
#else
                K_qs_lds[p_pos][p_pair * 8 + 0] = (p32[0] >> 16) | (p32[1] << 16);
                K_qs_lds[p_pos][p_pair * 8 + 1] = (p32[1] >> 16) | (p32[2] << 16);
                K_qs_lds[p_pos][p_pair * 8 + 2] = (p32[2] >> 16) | (p32[3] << 16);
                K_qs_lds[p_pos][p_pair * 8 + 3] = (p32[3] >> 16) | (p32[4] << 16);
#endif
                K_qs_lds[p_pos][p_pair * 8 + 4] = p32[5];
                K_qs_lds[p_pos][p_pair * 8 + 5] = p32[6];
                K_qs_lds[p_pos][p_pair * 8 + 6] = p32[7];
                K_qs_lds[p_pos][p_pair * 8 + 7] = p32[8];
            } else {
                K_d_lds[p_pos][p_pair * 2 + 0] = __float2half(0.0f);
                K_d_lds[p_pos][p_pair * 2 + 1] = __float2half(0.0f);
                #pragma unroll
                for (int dw = 0; dw < 8; ++dw) {
                    K_qs_lds[p_pos][p_pair * 8 + dw] = 0;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int c = 0; c < C; ++c) {
            PV_acc[c] *= scale_prev_lds[c];
        }

        #pragma unroll 1
        for (int p = 0; p < 64; ++p) {
            const int k_global = k_VKQ_0 + p;
            if (k_global >= ne11) break;

            const float vd = __half2float(K_d_lds[p][v_ib]);
            const uint32_t qs_val = K_qs_lds[p][v_qs_offset];
            const int q = (qs_val >> v_shift_total) & 0x0F;
            const float v_val = vd * float(q - 8);

            #pragma unroll
            for (int c4 = 0; c4 < C / 4; ++c4) {
                const float4 p_vec = *reinterpret_cast<const float4 *>(&P_lds[p][c4 * 4]);
                PV_acc[c4 * 4 + 0] = fmaf(p_vec.x, v_val, PV_acc[c4 * 4 + 0]);
                PV_acc[c4 * 4 + 1] = fmaf(p_vec.y, v_val, PV_acc[c4 * 4 + 1]);
                PV_acc[c4 * 4 + 2] = fmaf(p_vec.z, v_val, PV_acc[c4 * 4 + 2]);
                PV_acc[c4 * 4 + 3] = fmaf(p_vec.w, v_val, PV_acc[c4 * 4 + 3]);
            }
            if constexpr (C % 4 != 0) {
                #pragma unroll
                for (int rem_c = (C / 4) * 4; rem_c < C; ++rem_c) {
                    PV_acc[rem_c] = fmaf(P_lds[p][rem_c], v_val, PV_acc[rem_c]);
                }
            }
        }
        __syncthreads();
    }

    // Phase 4: Output Write-Back (Normalized or Split-K Partial)
    const int split_k_parts = gridDim.y;
    const int split_k_id    = blockIdx.y;

    #pragma unroll
    for (int c = 0; c < C; ++c) {
        const int g    = c / N;
        const int j    = c % N;
        const int head = kv_head * gqa_ratio + sub_group * G_sub + g;

        if (split_k_parts == 1) {
            const float inv_sum = (running_KQ_sum_lds[c] > 0.0f) ? (1.0f / running_KQ_sum_lds[c]) : 0.0f;
            const size_t out_idx = (((size_t) sequence * int(ne01.z) + j) * ne02 + head) * D;
            dst_ptr[out_idx + d] = PV_acc[c] * inv_sum;
        } else {
            const size_t out_meta_idx = (((size_t) sequence * int(ne01.z) + j) * ne02 + head) * split_k_parts + split_k_id;
            dst_ptr[out_meta_idx * D + d] = PV_acc[c];

            if (tid == 0) {
                dst_meta_ptr[out_meta_idx] = make_float2(running_KQ_max_lds[c], running_KQ_sum_lds[c]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, dst_ptr, dst_meta_ptr,
        scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03, nb01, nb02, nb03,
        ne10, ne11, ne12, ne13, nb11, nb12, nb13,
        nb21, nb22, nb23, ne31, ne32, ne33, nb31, nb32, nb33);
    NO_DEVICE_CODE;
#endif // FLASH_ATTN_AVAILABLE
}

template <int D, int N, int G_sub, bool use_logit_softcap>
static void launch_fattn_gqa_vec_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    ggml_tensor * KQV        = dst;

    cudaStream_t main_stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    float scale = 1.0f;
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) KQV->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) KQV->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head = Q->ne[2];
    const uint32_t n_head_log2 = 1u << uint32_t(floorf(log2f(float(n_head))));
    const float m0 = powf(2.0f, -(max_bias) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);
    const uint3 ne01 = init_fastdiv_values(Q->ne[1]);

    const int n_kv_tokens       = K->ne[1];
    const int gqa_ratio         = Q->ne[2] / K->ne[2];
    const int gqa_groups_per_kv = gqa_ratio / G_sub;
    const int n_tiles_z         = gqa_groups_per_kv * K->ne[2] * Q->ne[3];

    // Balance 60 CUs on gfx906 (1-2 WGs/CU) while keeping >= 4 KV tiles (256 tokens) per Split-K partition
    const int max_splits_by_work = std::max(1, n_kv_tokens / 256);
    const int target_wgs = (n_kv_tokens >= 16384) ? 120 : ((n_kv_tokens >= 4096) ? 60 : 30);
    int parallel_blocks = 1;
    if (n_kv_tokens >= 1024 && n_tiles_z > 0) {
        parallel_blocks = std::min(max_splits_by_work, std::max(1, (target_wgs + n_tiles_z - 1) / n_tiles_z));
        parallel_blocks = std::min(parallel_blocks, 64);
    }

    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);

    if (parallel_blocks > 1) {
        dst_tmp.alloc(parallel_blocks * ggml_nelements(KQV));
        dst_tmp_meta.alloc(parallel_blocks * ggml_nrows(KQV));
    }

    const dim3 block_dim(256, 1, 1);
    const dim3 blocks_num(1, parallel_blocks, n_tiles_z);

    auto kernel = flash_attn_ext_gqa_vec<D, N, G_sub, use_logit_softcap>;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num, block_dim, 0, main_stream);

    ggml_cuda_kernel_launch(kernel, launch_params,
        (const char *) Q->data,
        (const char *) K->data,
        (const char *) V->data,
        mask ? ((const char *) mask->data) : nullptr,
        nullptr,
        nullptr,
        parallel_blocks > 1 ? dst_tmp.ptr : (float *) KQV->data,
        dst_tmp_meta.ptr,
        scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        Q->ne[0], ne01,     Q->ne[2], Q->ne[3], Q->nb[1], Q->nb[2], Q->nb[3],
        K->ne[0], K->ne[1], K->ne[2], K->ne[3], K->nb[1], K->nb[2], K->nb[3],
        V->nb[1], V->nb[2], V->nb[3],
        mask ? mask->ne[1] : 0, mask ? mask->ne[2] : 0, mask ? mask->ne[3] : 0,
        mask ? mask->nb[1] : 0, mask ? mask->nb[2] : 0, mask ? mask->nb[3] : 0
    );

    if (parallel_blocks > 1) {
        const dim3 block_dim_combine(D, 1, 1);
        const dim3 blocks_num_combine(Q->ne[1], Q->ne[2], Q->ne[3]);
        const size_t nbytes_shared_combine = parallel_blocks * sizeof(float2);

        const ggml_cuda_kernel_launch_params combine_params = ggml_cuda_kernel_launch_params(
            blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream);

        ggml_cuda_kernel_launch(flash_attn_combine_results<D>, combine_params,
            dst_tmp.ptr, dst_tmp_meta.ptr, (float *) KQV->data, parallel_blocks);
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool ggml_cuda_fattn_gqa_vec_eligible(const int cc, const ggml_tensor * dst) {
    if (!GGML_CUDA_CC_IS_GCN(cc)) {
        return false;
    }

    static const bool opt_fa_vec_force = []() {
        const char * v = getenv("GGML_MI50_OPT_FA_VEC_FORCE");
        return v == nullptr || atoi(v) != 0;
    }();
    static const bool opt_gqa_vec = []() {
        const char * v = getenv("GGML_MI50_OPT_FA_GQA_VEC");
        return v == nullptr || atoi(v) != 0;
    }();
    static const bool opt_gqa_vec_n1 = []() {
        const char * v = getenv("GGML_MI50_OPT_FA_GQA_VEC_N1");
        return v != nullptr && atoi(v) != 0;
    }();
    if (!opt_fa_vec_force || !opt_gqa_vec) {
        return false;
    }

    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    if (Q->ne[0] != 256 || K->type != GGML_TYPE_Q4_0 || V->type != GGML_TYPE_Q4_0) {
        return false;
    }
    if (sinks != nullptr || kv_rows != nullptr) {
        return false;
    }
    if (mask && mask->ne[2] != 1) {
        return false;
    }
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    if (max_bias != 0.0f) {
        return false;
    }
    if (K->ne[1] % FATTN_KQ_STRIDE != 0 || K->nb[1] % 4 != 0 || V->nb[1] % 4 != 0) {
        return false;
    }

    const int N         = Q->ne[1];
    const int gqa_ratio = Q->ne[2] / K->ne[2];
    const int min_N     = opt_gqa_vec_n1 ? 1 : 2;
    if (N < min_N || N > 9) {
        return false;
    }

    if (gqa_ratio % 8 == 0) {
        return true; // N=1..4 -> G_sub=8, N=5..9 -> G_sub=4
    }
    if (gqa_ratio % 6 == 0 && N <= 6) {
        return true; // G_sub=6
    }
    if (gqa_ratio % 4 == 0 && N <= 9) {
        return true; // G_sub=4
    }
    return false;
}

template <int N, int G_sub>
static void dispatch_gqa_vec_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool use_softcap) {
    if (use_softcap) {
        launch_fattn_gqa_vec_impl<256, N, G_sub, true>(ctx, dst);
    } else {
        launch_fattn_gqa_vec_impl<256, N, G_sub, false>(ctx, dst);
    }
}

bool ggml_cuda_flash_attn_ext_gqa_vec_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!ggml_cuda_fattn_gqa_vec_eligible(cc, dst)) {
        return false;
    }

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if (((uintptr_t) K->data % 4 != 0) || ((uintptr_t) V->data % 4 != 0)) {
        return false;
    }

    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    const bool use_softcap = (logit_softcap != 0.0f);

    const int N         = Q->ne[1];
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    if (gqa_ratio % 8 == 0 && N <= 4) {
        switch (N) {
            case 1: dispatch_gqa_vec_softcap<1, 8>(ctx, dst, use_softcap); return true;
            case 2: dispatch_gqa_vec_softcap<2, 8>(ctx, dst, use_softcap); return true;
            case 3: dispatch_gqa_vec_softcap<3, 8>(ctx, dst, use_softcap); return true;
            case 4: dispatch_gqa_vec_softcap<4, 8>(ctx, dst, use_softcap); return true;
        }
    }
    if (gqa_ratio % 6 == 0 && N <= 6) {
        switch (N) {
            case 1: dispatch_gqa_vec_softcap<1, 6>(ctx, dst, use_softcap); return true;
            case 2: dispatch_gqa_vec_softcap<2, 6>(ctx, dst, use_softcap); return true;
            case 3: dispatch_gqa_vec_softcap<3, 6>(ctx, dst, use_softcap); return true;
            case 4: dispatch_gqa_vec_softcap<4, 6>(ctx, dst, use_softcap); return true;
            case 5: dispatch_gqa_vec_softcap<5, 6>(ctx, dst, use_softcap); return true;
            case 6: dispatch_gqa_vec_softcap<6, 6>(ctx, dst, use_softcap); return true;
        }
    }
    if (gqa_ratio % 4 == 0 && N <= 9) {
        switch (N) {
            case 1: dispatch_gqa_vec_softcap<1, 4>(ctx, dst, use_softcap); return true;
            case 2: dispatch_gqa_vec_softcap<2, 4>(ctx, dst, use_softcap); return true;
            case 3: dispatch_gqa_vec_softcap<3, 4>(ctx, dst, use_softcap); return true;
            case 4: dispatch_gqa_vec_softcap<4, 4>(ctx, dst, use_softcap); return true;
            case 5: dispatch_gqa_vec_softcap<5, 4>(ctx, dst, use_softcap); return true;
            case 6: dispatch_gqa_vec_softcap<6, 4>(ctx, dst, use_softcap); return true;
            case 7: dispatch_gqa_vec_softcap<7, 4>(ctx, dst, use_softcap); return true;
            case 8: dispatch_gqa_vec_softcap<8, 4>(ctx, dst, use_softcap); return true;
            case 9: dispatch_gqa_vec_softcap<9, 4>(ctx, dst, use_softcap); return true;
        }
    }

    return false;
}


// =============================================================================
// [PATCH MI50 gfx906 - C2+C3] Direct Top-K Compact + GQA-4 Sparse Q8_0 FlashAttention
// Motivazione architetturale:
// 1. Elimina il roundtrip da 28.7 MB/step di maschera densa F16 (FILL keep=0 + TOP_K_MASK +
//    compact_phase1/2 + 983k letture F16 in fattn-vec) compattando direttamente top_k[<=512],
//    score, pool_idxs[4, n_pool] e tail_idxs[<=8] in un singolo kernel LDS (0.29 ms / 10 layer).
// 2. Fonde 4 teste Q per blocco (GQA-4 su Qwen4 GQA=8) leggendo ogni riga K/V Q8_0 una sola
//    volta per 4 teste con sdot4 + exp2f hardware (v_exp_f32), riducendo di 4x la banda HBM2
//    e portando i 10 layer QSA da ~2.9 ms a ~1.2 ms totali senza perdita di accuratezza.
// =============================================================================

static __global__ void k_direct_compact_512blocks_mi50(
        const int32_t * __restrict__ top_k,
        const float   * __restrict__ score,
        const int32_t * __restrict__ blocks,
        const int32_t * __restrict__ extra,
        int32_t       * __restrict__ indices_out,
        int32_t       * __restrict__ counts_out,
        const int32_t n_kv,
        const int32_t n_top,
        const int32_t n_pick,
        const int32_t n_extra,
        const int32_t n_kv_max,
        const int64_t stk1,
        const int64_t ssc1,
        const int64_t sblk1,
        const int64_t sext1) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x; // 0..255 (4 wave64)
    const int warp = tid >> 6;
    const int lane = tid & 63;

    const int32_t * tk_row = top_k + (int64_t) row * stk1;
    const float   * sc_row = score ? (score + (int64_t) row * ssc1) : nullptr;
    const int32_t * ex_row = extra ? (extra + (int64_t) row * sext1) : nullptr;
    int32_t       * dst    = indices_out + (int64_t) row * n_kv_max;

    __shared__ int32_t s_p[512];
    __shared__ int32_t s_key[512];
    __shared__ int32_t s_cells[2048];
    __shared__ int32_t s_wsum[32];
    __shared__ int32_t s_out[2056];
    __shared__ int32_t s_extra[8];
    __shared__ int32_t s_ex_unique[8];
    __shared__ int32_t s_ex_rank[8];
    __shared__ int32_t s_total_cells;
    __shared__ int32_t s_ne_uniq;

    // 1. Carica fino a 512 blocchi selezionati usando la cella valida minima come chiave di ordinamento
    //    (evita di scartare un blocco parziale se il primo elemento fosse sentinella fuori range).
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int i = tid + t * 256;
        int32_t p_val = -1;
        int32_t key   = INT_MAX;
        if (i < n_top) {
            const int32_t p = tk_row[i];
            if (p >= 0 && p < n_pick && (!sc_row || (sc_row[p] > -INFINITY))) {
                const int32_t * bp = blocks + (int64_t) p * sblk1;
                int32_t mn = INT_MAX;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int32_t c = bp[k];
                    if (c >= 0 && c < n_kv && c < mn) {
                        mn = c;
                    }
                }
                if (mn != INT_MAX) {
                    p_val = p;
                    key   = mn;
                }
            }
        }
        s_p[i]   = p_val;
        s_key[i] = key;
    }

    if (tid < 8) {
        int32_t ev = INT_MAX;
        if (ex_row && tid < n_extra) {
            const int32_t v = ex_row[tid];
            if (v >= 0 && v < n_kv) {
                ev = v;
            }
        }
        s_extra[tid] = ev;
    }
    __syncthreads();

    // 2. Bitonic sort parallelo in LDS su 512 blocchi (256 thread = 1 coppia/thread).
    //    Per j <= 32 tutte le coppie (pos, pos|j) appartengono alla stessa wave64 contigua (128 elementi/wave),
    //    quindi basta la coerenza implicita in lockstep della wave64 su gfx906 (da 45 a 15 __syncthreads()!).
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int pos = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            const int ixj = pos | j;
            const int32_t a = s_key[pos];
            const int32_t b = s_key[ixj];
            const bool asc = ((pos & k) == 0);
            if ((a > b) == asc) {
                s_key[pos] = b;
                s_key[ixj] = a;
                const int32_t pa = s_p[pos];
                s_p[pos] = s_p[ixj];
                s_p[ixj] = pa;
            }
            if (j >= 64) {
                __syncthreads();
            } else {
                __builtin_amdgcn_wave_barrier();
            }
        }
        if (k >= 128) {
            __syncthreads();
        }
    }

    // 3. Espande i 512 blocchi ordinati in 2048 celle (4 celle per blocco, ordinate localmente se necessario)
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int i = tid + t * 256;
        const int32_t p = s_p[i];
        int32_t c0 = INT_MAX, c1 = INT_MAX, c2 = INT_MAX, c3 = INT_MAX;
        if (p >= 0) {
            const int32_t * bp = blocks + (int64_t) p * sblk1;
            const int32_t v0 = bp[0], v1 = bp[1], v2 = bp[2], v3 = bp[3];
            if (v0 >= 0 && v0 < n_kv) c0 = v0;
            if (v1 >= 0 && v1 < n_kv) c1 = v1;
            if (v2 >= 0 && v2 < n_kv) c2 = v2;
            if (v3 >= 0 && v3 < n_kv) c3 = v3;
            // Piccolo sorting network a 4 elementi in registri per gestire blocchi con celle fuori ordine
            if (c0 > c1) { int32_t tmp = c0; c0 = c1; c1 = tmp; }
            if (c2 > c3) { int32_t tmp = c2; c2 = c3; c3 = tmp; }
            if (c0 > c2) { int32_t tmp = c0; c0 = c2; c2 = tmp; }
            if (c1 > c3) { int32_t tmp = c1; c1 = c3; c3 = tmp; }
            if (c1 > c2) { int32_t tmp = c1; c1 = c2; c2 = tmp; }
        }
        s_cells[4 * i + 0] = c0;
        s_cells[4 * i + 1] = c1;
        s_cells[4 * i + 2] = c2;
        s_cells[4 * i + 3] = c3;
    }
    __syncthreads();

    // 4. Compattazione parallela wave64-ballot + deduplicazione adiacente sulle 2048 celle
    uint64_t bmask[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int i = c * 256 + tid;
        const int32_t v = s_cells[i];
        const bool keep = (v != INT_MAX) && (i == 0 || v != s_cells[i - 1]);
        bmask[c] = __ballot(keep);
        if (lane == 0) {
            s_wsum[c * 4 + warp] = __popcll(bmask[c]);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < 32; ++i) {
            const int t = s_wsum[i];
            s_wsum[i] = acc;
            acc += t;
        }
        s_total_cells = acc;
    }
    __syncthreads();

    const uint64_t lo_mask = (1ULL << lane) - 1ULL;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int i = c * 256 + tid;
        const uint64_t m = bmask[c];
        if ((m >> lane) & 1ULL) {
            s_out[s_wsum[c * 4 + warp] + __popcll(m & lo_mask)] = s_cells[i];
        }
    }
    __syncthreads();

    // 5. Merge e dedup dei <= 8 tail_idxs tramite ricerca binaria (O(8 * log2(2048)) in LDS)
    const int n_cells = s_total_cells;
    if (tid == 0) {
        int ne = 0;
        int32_t ex[8];
        for (int i = 0; i < n_extra && i < 8; ++i) {
            if (s_extra[i] != INT_MAX) {
                ex[ne++] = s_extra[i];
            }
        }
        for (int i = 1; i < ne; ++i) {
            const int32_t key = ex[i];
            int j = i - 1;
            while (j >= 0 && ex[j] > key) {
                ex[j + 1] = ex[j];
                --j;
            }
            ex[j + 1] = key;
        }
        int nu = 0;
        for (int e = 0; e < ne; ++e) {
            if (e > 0 && ex[e] == ex[e - 1]) {
                continue;
            }
            const int32_t ev = ex[e];
            int lo = 0, hi = n_cells;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (s_out[mid] < ev) lo = mid + 1; else hi = mid;
            }
            if (lo < n_cells && s_out[lo] == ev) {
                continue;
            }
            s_ex_unique[nu] = ev;
            s_ex_rank[nu]   = lo;
            nu++;
        }
        s_ne_uniq = nu;
        int tot = n_cells + nu;
        if (tot > n_kv_max) {
            tot = n_kv_max;
        }
        counts_out[row] = tot;
    }
    __syncthreads();

    // 6. Scrittura finale parallela in dst[0..n_kv_max-1] con padding -1
    const int nu  = s_ne_uniq;
    const int tot = (n_cells + nu < n_kv_max) ? (n_cells + nu) : n_kv_max;
    for (int i = tid; i < n_cells; i += 256) {
        int shift = 0;
        for (int e = 0; e < nu; ++e) {
            shift += (s_ex_rank[e] <= i);
        }
        const int out_pos = i + shift;
        if (out_pos < n_kv_max) {
            dst[out_pos] = s_out[i];
        }
    }
    if (tid < nu) {
        const int out_pos = s_ex_rank[tid] + tid;
        if (out_pos < n_kv_max) {
            dst[out_pos] = s_ex_unique[tid];
        }
    }
    for (int i = tot + tid; i < n_kv_max; i += 256) {
        dst[i] = -1;
    }
}

template <int G_SUB, int SPLIT_K>
__launch_bounds__(256, 2)
static __global__ void k_fattn_gqa_sparse_q8_0_mi50(
        const char    * __restrict__ Q_ptr,
        const char    * __restrict__ K_ptr,
        const char    * __restrict__ V_ptr,
        const int32_t * __restrict__ KV_max_ptr,
        float         * __restrict__ dst_tmp,
        float2        * __restrict__ dst_meta,
        const float   scale,
        const int32_t n_queries,
        const int32_t n_head,
        const int32_t n_kv_heads,
        const int32_t n_kv_max,
        const int64_t nb01, const int64_t nb02,
        const int64_t nb11, const int64_t nb12,
        const int64_t nb21, const int64_t nb22) {
    const int q_idx         = blockIdx.x;
    const int sp            = blockIdx.y;
    const int gqa_ratio     = n_head / n_kv_heads;
    const int groups_per_kv = gqa_ratio / G_SUB;
    const int kv_head       = blockIdx.z / groups_per_kv;
    const int sub_g         = blockIdx.z % groups_per_kv;
    const int head0         = kv_head * gqa_ratio + sub_g * G_SUB;

    const int tid  = threadIdx.x; // 0..255 (4 wave64)
    const int warp = tid >> 6;    // 0..3
    const int lane = tid & 63;    // 0..63 -> copre tutti i D=256 (4 elementi per lane)
    const int ib   = lane >> 3;   // 0..7 (indice blocco Q8_0 in D=256)
    const int iqs  = lane & 7;    // 0..7 (indice int32 dentro qs[32])

    const int k_count    = KV_max_ptr[(int64_t) n_queries * n_kv_max + q_idx];
    const int32_t * rows = KV_max_ptr + (int64_t) q_idx * n_kv_max;

    // Quantizza Q a Q8_1 usando `scale` (identico a fattn-vec) e assorbe LOG2E solo nella scala float `q_d[g]`
    // cosi' nel loop caldo usiamo exp2f (singola istruzione v_exp_f32 su gfx906) senza perturbare l'arrotondamento int8 di Q.
    constexpr float LOG2E = 1.44269504088896340736f;

    int32_t q_i32[G_SUB];
    float   q_d[G_SUB];
    #pragma unroll
    for (int g = 0; g < G_SUB; ++g) {
        const float * q_row = (const float *) (Q_ptr + (int64_t) (head0 + g) * nb02 + (int64_t) q_idx * nb01);
        const float x0 = q_row[lane * 4 + 0] * scale;
        const float x1 = q_row[lane * 4 + 1] * scale;
        const float x2 = q_row[lane * 4 + 2] * scale;
        const float x3 = q_row[lane * 4 + 3] * scale;

        float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 64));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 64));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 64));

        q_d[g] = (amax / 127.0f) * LOG2E;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const uint32_t b0 = (uint8_t) (int8_t) lrintf(x0 * id);
        const uint32_t b1 = (uint8_t) (int8_t) lrintf(x1 * id);
        const uint32_t b2 = (uint8_t) (int8_t) lrintf(x2 * id);
        const uint32_t b3 = (uint8_t) (int8_t) lrintf(x3 * id);
        q_i32[g] = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }

    const char * K_base = K_ptr + (int64_t) kv_head * nb12;
    const char * V_base = V_ptr + (int64_t) kv_head * nb22;

    float m[G_SUB], l[G_SUB];
    float acc0[G_SUB], acc1[G_SUB], acc2[G_SUB], acc3[G_SUB];
    #pragma unroll
    for (int g = 0; g < G_SUB; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
        acc0[g] = 0.0f; acc1[g] = 0.0f; acc2[g] = 0.0f; acc3[g] = 0.0f;
    }

    // Partizione contigua per blocco -> migliore localita' L2 sulle righe KV sparse
    const int chunk = (k_count + SPLIT_K - 1) / SPLIT_K;
    const int i_beg = sp * chunk;
    const int i_end = min(i_beg + chunk, k_count);
    for (int i = i_beg + warp; i < i_end; i += 4) {
        const int row_idx = rows[i];
        if (row_idx < 0) {
            continue;
        }

        const block_q8_0 * kb = (const block_q8_0 *) (K_base + (int64_t) row_idx * nb11) + ib;
        const block_q8_0 * vb = (const block_q8_0 *) (V_base + (int64_t) row_idx * nb21) + ib;

        const float   kd  = __half2float(kb->d);
        int32_t k_q;
        memcpy(&k_q, kb->qs + iqs * 4, sizeof(int32_t));

        const float   vd  = __half2float(vb->d);
        int32_t v_q;
        memcpy(&v_q, vb->qs + iqs * 4, sizeof(int32_t));
        const float   v0  = (float) (int8_t) (v_q & 0xFF) * vd;
        const float   v1  = (float) (int8_t) ((v_q >> 8) & 0xFF) * vd;
        const float   v2  = (float) (int8_t) ((v_q >> 16) & 0xFF) * vd;
        const float   v3  = (float) (int8_t) ((v_q >> 24) & 0xFF) * vd;

        #pragma unroll
        for (int g = 0; g < G_SUB; ++g) {
            int32_t s_i = __builtin_amdgcn_sdot4(k_q, q_i32[g], 0, false);
            s_i += __shfl_xor(s_i, 1, 64);
            s_i += __shfl_xor(s_i, 2, 64);
            s_i += __shfl_xor(s_i, 4, 64);
            float score = (float) s_i * kd * q_d[g];
            score += __shfl_xor(score, 8,  64);
            score += __shfl_xor(score, 16, 64);
            score += __shfl_xor(score, 32, 64);

            const float m_old = m[g];
            const float m_new = fmaxf(m_old, score);
            const float alpha = (m_old > -INFINITY) ? exp2f(m_old - m_new) : 0.0f;
            const float p     = exp2f(score - m_new);
            l[g]    = l[g] * alpha + p;
            m[g]    = m_new;
            acc0[g] = acc0[g] * alpha + p * v0;
            acc1[g] = acc1[g] * alpha + p * v1;
            acc2[g] = acc2[g] * alpha + p * v2;
            acc3[g] = acc3[g] * alpha + p * v3;
        }
    }

    // Riduzione parallela tra le 4 wave64 del blocco (16 KB LDS per G_SUB=4 -> 2 blocchi/CU)
    __shared__ float  s_m[4][G_SUB];
    __shared__ float  s_l[4][G_SUB];
    __shared__ float4 s_acc[4][G_SUB][64];

    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < G_SUB; ++g) {
            s_m[warp][g] = m[g];
            s_l[warp][g] = l[g];
        }
    }
    #pragma unroll
    for (int g = 0; g < G_SUB; ++g) {
        s_acc[warp][g][lane] = make_float4(acc0[g], acc1[g], acc2[g], acc3[g]);
    }
    __syncthreads();

    for (int g = warp; g < G_SUB; g += 4) {
        const float m0 = s_m[0][g], m1 = s_m[1][g], m2 = s_m[2][g], m3 = s_m[3][g];
        const float mmax = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        const float w0 = (m0 > -INFINITY) ? exp2f(m0 - mmax) : 0.0f;
        const float w1 = (m1 > -INFINITY) ? exp2f(m1 - mmax) : 0.0f;
        const float w2 = (m2 > -INFINITY) ? exp2f(m2 - mmax) : 0.0f;
        const float w3 = (m3 > -INFINITY) ? exp2f(m3 - mmax) : 0.0f;
        const float ltot = s_l[0][g] * w0 + s_l[1][g] * w1 + s_l[2][g] * w2 + s_l[3][g] * w3;
        const float4 a0 = s_acc[0][g][lane], a1 = s_acc[1][g][lane], a2 = s_acc[2][g][lane], a3 = s_acc[3][g][lane];
        float4 out;
        out.x = a0.x * w0 + a1.x * w1 + a2.x * w2 + a3.x * w3;
        out.y = a0.y * w0 + a1.y * w1 + a2.y * w2 + a3.y * w3;
        out.z = a0.z * w0 + a1.z * w1 + a2.z * w2 + a3.z * w3;
        out.w = a0.w * w0 + a1.w * w1 + a2.w * w2 + a3.w * w3;

        const int row_out  = q_idx * n_head + (head0 + g);
        const int idx_meta = sp * (n_queries * n_head) + row_out;
        *reinterpret_cast<float4 *>(dst_tmp + (int64_t) idx_meta * 256 + lane * 4) = out;
        if (lane == 0) {
            dst_meta[idx_meta] = make_float2(mmax, ltot);
        }
    }
}

template <int SPLIT_K>
static __global__ void k_fattn_gqa_sparse_combine_mi50(
        const float  * __restrict__ dst_tmp,
        const float2 * __restrict__ dst_meta,
        float        * __restrict__ dst,
        const int32_t total_rows) {
    const int row  = blockIdx.x;
    const int lane = threadIdx.x; // 0..63
    float mmax = -INFINITY;
    float2 meta[SPLIT_K];
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        meta[s] = dst_meta[s * total_rows + row];
        mmax = fmaxf(mmax, meta[s].x);
    }
    float ltot = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        const float w = (meta[s].x > -INFINITY) ? exp2f(meta[s].x - mmax) : 0.0f;
        ltot += meta[s].y * w;
        const float4 a = *reinterpret_cast<const float4 *>(dst_tmp + ((int64_t) s * total_rows + row) * 256 + lane * 4);
        acc.x += a.x * w;
        acc.y += a.y * w;
        acc.z += a.z * w;
        acc.w += a.w * w;
    }
    const float inv_l = (ltot > 0.0f) ? (1.0f / ltot) : 0.0f;
    acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
    *reinterpret_cast<float4 *>(dst + (int64_t) row * 256 + lane * 4) = acc;
}

bool ggml_cuda_flash_attn_can_direct_compact_gqa_q8(int device, const ggml_tensor * dst) {
    static const bool opt_enabled = []() {
        const char * v = getenv("GGML_MI50_OPT_GQA4_SPARSE_Q8");
        return v == nullptr || atoi(v) != 0;
    }();
    if (!opt_enabled || !dst || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_GCN(cc)) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!Q || !K || !V || !mask || dst->src[4] || dst->src[5]) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(dst) || Q->ne[0] != 256 || V->ne[0] != 256 || K->ne[0] != 256) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || K->nb[0] != sizeof(block_q8_0) || V->nb[0] != sizeof(block_q8_0)) {
        return false;
    }
    if (Q->ne[1] < 1 || Q->ne[1] > 4 || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    if (K->ne[2] <= 0 || Q->ne[2] % (K->ne[2] * 4) != 0) {
        return false;
    }

    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f || ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return false;
    }
    if (!ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, 256, 256)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    if (n_kv_max <= 0 || n_kv_max > 2056) {
        return false;
    }
    const ggml_tensor * mask_raw = ggml_cuda_unwrap_top_k_mask(mask);
    if (!mask_raw || mask->type != GGML_TYPE_F16 || mask_raw->type != GGML_TYPE_F16 ||
            mask->ne[0] != K->ne[1] || mask->ne[1] < Q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            mask_raw->ne[0] != K->ne[1] || mask_raw->ne[1] < Q->ne[1] || mask_raw->ne[2] != 1 || mask_raw->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * keep   = mask_raw->src[0];
    const ggml_tensor * top_k  = mask_raw->src[1];
    const ggml_tensor * score  = mask_raw->src[2];
    const ggml_tensor * blocks = mask_raw->src[3];
    const ggml_tensor * extra  = mask_raw->src[4];
    if (!keep || keep->op != GGML_OP_FILL || keep->type != GGML_TYPE_F16 ||
            keep->ne[1] != 1 || keep->ne[2] != 1 || keep->ne[3] != 1) {
        return false;
    }
    float fill_val = 1.0f;
    memcpy(&fill_val, keep->op_params, sizeof(float));
    if (fill_val != 0.0f) {
        return false;
    }
    if (!top_k || top_k->type != GGML_TYPE_I32 || top_k->nb[0] != sizeof(int32_t) ||
            top_k->ne[0] <= 0 || top_k->ne[0] > 512 || top_k->ne[1] < Q->ne[1] ||
            top_k->ne[2] != 1 || top_k->ne[3] != 1) {
        return false;
    }
    if (score && (score->type != GGML_TYPE_F32 || score->nb[0] != sizeof(float) ||
            score->ne[1] < Q->ne[1] || score->ne[2] != 1 || score->ne[3] != 1)) {
        return false;
    }
    if (!blocks || blocks->type != GGML_TYPE_I32 || blocks->nb[0] != sizeof(int32_t) ||
            blocks->ne[0] != 4 || blocks->ne[2] != 1 || blocks->ne[3] != 1) {
        return false;
    }
    if (extra && (extra->type != GGML_TYPE_I32 || extra->nb[0] != sizeof(int32_t) ||
            extra->ne[0] > 8 || extra->ne[1] < Q->ne[1] || extra->ne[2] != 1 || extra->ne[3] != 1)) {
        return false;
    }
    return true;
}

bool ggml_cuda_flash_attn_ext_gqa_sparse_q8_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_cuda_flash_attn_can_direct_compact_gqa_q8(ctx.device, dst)) {
        return false;
    }

    const ggml_tensor * Q      = dst->src[0];
    const ggml_tensor * K      = dst->src[1];
    const ggml_tensor * V      = dst->src[2];
    const ggml_tensor * mask_raw = ggml_cuda_unwrap_top_k_mask(dst->src[3]);
    const ggml_tensor * top_k    = mask_raw->src[1];
    const ggml_tensor * score    = mask_raw->src[2];
    const ggml_tensor * blocks   = mask_raw->src[3];
    const ggml_tensor * extra    = mask_raw->src[4];

    const int32_t n_queries  = (int32_t) Q->ne[1];
    const int32_t n_head     = (int32_t) Q->ne[2];
    const int32_t n_kv_heads = (int32_t) K->ne[2];
    const int32_t n_kv       = (int32_t) K->ne[1];
    const int32_t n_kv_max   = (int32_t) std::min<int64_t>(n_kv, ggml_get_op_params_i32(dst, 4));

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    ggml_cuda_pool_alloc<int32_t> kv_max_buf(pool, (size_t) n_kv_max * n_queries + n_queries);
    const int32_t n_top   = (int32_t) top_k->ne[0];
    const int32_t n_pick  = (int32_t) blocks->ne[1];
    const int32_t n_extra = extra ? (int32_t) extra->ne[0] : 0;

    k_direct_compact_512blocks_mi50<<<n_queries, 256, 0, stream>>>(
        (const int32_t *) top_k->data,
        score ? (const float *) score->data : nullptr,
        (const int32_t *) blocks->data,
        extra ? (const int32_t *) extra->data : nullptr,
        kv_max_buf.ptr,
        kv_max_buf.ptr + (size_t) n_kv_max * n_queries,
        n_kv, n_top, n_pick, n_extra, n_kv_max,
        top_k->nb[1] / sizeof(int32_t),
        score ? (score->nb[1] / sizeof(float)) : 0,
        blocks->nb[1] / sizeof(int32_t),
        extra ? (extra->nb[1] / sizeof(int32_t)) : 0);

    // SPLIT_K=15 genera 60/120/180/240 blocchi per n_queries=1..4 -> multiplo esatto delle 60 CU della MI50!
    constexpr int G_SUB   = 4;
    constexpr int SPLIT_K = 15;
    const int total_rows = n_queries * n_head;
    const int gz         = n_kv_heads * ((n_head / n_kv_heads) / G_SUB);

    ggml_cuda_pool_alloc<float>  dst_tmp(pool, (size_t) SPLIT_K * total_rows * 256);
    ggml_cuda_pool_alloc<float2> dst_meta(pool, (size_t) SPLIT_K * total_rows);

    k_fattn_gqa_sparse_q8_0_mi50<G_SUB, SPLIT_K><<<dim3(n_queries, SPLIT_K, gz), 256, 0, stream>>>(
        (const char *) Q->data,
        (const char *) K->data,
        (const char *) V->data,
        kv_max_buf.ptr,
        dst_tmp.ptr,
        dst_meta.ptr,
        scale,
        n_queries, n_head, n_kv_heads, n_kv_max,
        Q->nb[1], Q->nb[2],
        K->nb[1], K->nb[2],
        V->nb[1], V->nb[2]);

    k_fattn_gqa_sparse_combine_mi50<SPLIT_K><<<total_rows, 64, 0, stream>>>(
        dst_tmp.ptr, dst_meta.ptr, (float *) dst->data, total_rows);

    CUDA_CHECK(cudaGetLastError());
    return true;
}

#ifdef __clang__
#pragma clang diagnostic pop
#endif

#endif // GGML_USE_HIP
