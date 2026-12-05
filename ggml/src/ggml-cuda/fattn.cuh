#pragma once
#include "common.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);

#if defined(GGML_USE_HIP)
// Predicato buffer-independent condiviso tra fusion.cu (alloc deps), ggml-cuda.cu (skip FILL/TOP_K_MASK)
// e fattn-gqa-vec.cuh (dispatch GQA-4 sparse Q8_0 su MI50 gfx906).
// Svolge eventuali wrapper RESHAPE/VIEW a offset 0 (es. ggml_reshape_4d in qwen4exp::build_attn_qsa)
// per risalire al nodo GGML_OP_TOP_K_MASK reale.
static inline const ggml_tensor * ggml_cuda_unwrap_top_k_mask(const ggml_tensor * t) {
    while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->view_src && t->view_offs == 0) {
        t = t->view_src;
    }
    return (t && t->op == GGML_OP_TOP_K_MASK) ? t : nullptr;
}
bool ggml_cuda_flash_attn_can_direct_compact_gqa_q8(int device, const ggml_tensor * dst);
#endif
