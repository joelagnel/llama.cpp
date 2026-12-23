#pragma once

#include "common-context.cuh"

// GGML_CUDA_DENSE_MXFP8=1: dense matmuls of weight tensors with many src1 columns run as MXFP8 x MXFP8 cuBLASLt GEMMs
// (E4M3 values, one power-of-two scale per 32 values along K). The weights are converted once and kept.
// Returns false, without doing anything, if the matmul does not qualify.
bool ggml_cuda_mul_mat_mxfp8(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
