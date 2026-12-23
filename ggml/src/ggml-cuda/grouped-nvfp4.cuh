#pragma once

#include "common.cuh"
#include "mm.cuh"

// NVFP4 expert matmuls (MUL_MAT_ID) as one CUTLASS grouped GEMM per call (SM120/SM121 block-scaled FP4 tensor cores).
// Opt-in: GGML_CUDA_NVFP4_GROUPED=1 (build with -DGGML_CUDA_NVFP4_GROUPED=ON and -DGGML_CUDA_CUTLASS_DIR=<cutlass root>),
// used for at least GGML_CUDA_NVFP4_GROUPED_MIN_ROWS (default 2048) token/expert rows.
// GGML_CUDA_MXFP8_GROUPED=1: the unfused expert matmuls of the other weight types run the same way as MXFP8 x MXFP8 GEMMs
// (E4M3 values, one power-of-two scale per 32 values along K); the weights are converted once and kept.
bool ggml_cuda_nvfp4_grouped_usable(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion);

// the MoE weighted reduction of the MUL_MAT_ID result: dst[t] = sum over the slots s of experts[s, t] * expert_scale[s, t] * weights[s, t]
struct ggml_cuda_grouped_reduce {
    const ggml_tensor * expert_scale = nullptr; // F32 [1, n_used, n_tokens] or nullptr
    const ggml_tensor * weights      = nullptr; // F32 [1, n_used, n_tokens]
    ggml_tensor *       dst          = nullptr; // F32 or BF16 [N, n_tokens]
};

// reduce: write the weighted reduction instead of dst, which is then not written (N % 8 == 0 required)
void ggml_cuda_nvfp4_grouped_mul_mat_id(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion, const ggml_cuda_grouped_reduce * reduce = nullptr);
