#include "common.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_lightning_indexer_q8_indirect(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * get_rows,
    const ggml_tensor * fill_weights,
    ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);
