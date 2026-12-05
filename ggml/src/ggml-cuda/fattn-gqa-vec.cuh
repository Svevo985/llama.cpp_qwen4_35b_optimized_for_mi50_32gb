#pragma once

#include "common.cuh"
#include "fattn-common.cuh"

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

#ifdef __clang__
#pragma clang diagnostic pop
#endif

#endif // GGML_USE_HIP
