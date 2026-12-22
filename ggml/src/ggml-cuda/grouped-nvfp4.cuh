#pragma once

#include "common.cuh"
#include "mm.cuh"

// NVFP4 expert matmuls (MUL_MAT_ID) as one CUTLASS grouped GEMM per call (SM120/SM121 block-scaled FP4 tensor cores).
// Opt-in: GGML_CUDA_NVFP4_GROUPED=1 (build with -DGGML_CUDA_NVFP4_GROUPED=ON and -DGGML_CUDA_CUTLASS_DIR=<cutlass root>),
// used for at least GGML_CUDA_NVFP4_GROUPED_MIN_ROWS (default 2048) token/expert rows.
bool ggml_cuda_nvfp4_grouped_usable(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion);

void ggml_cuda_nvfp4_grouped_mul_mat_id(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);
