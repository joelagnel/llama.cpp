#pragma once

#include "common-context.cuh"
#include "common-float.cuh"

// GGML_CUDA_DENSE_MXFP8=1: dense matmuls of weight tensors with many src1 columns run as MXFP8 x MXFP8 cuBLASLt GEMMs
// (E4M3 values, one power-of-two scale per 32 values along K). The weights are converted once and kept.
// Returns false, without doing anything, if the matmul does not qualify.
bool ggml_cuda_mul_mat_mxfp8(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// loads 8 consecutive values as float
static __device__ __forceinline__ void mxfp8_load8(const nv_bfloat16 * x, float * v) {
    const int4 raw = *(const int4 *) x;
    const nv_bfloat162 * h = (const nv_bfloat162 *) &raw;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(h[j]);
        v[2*j + 0] = f.x;
        v[2*j + 1] = f.y;
    }
}

static __device__ __forceinline__ void mxfp8_load8(const float * x, float * v) {
    const float4 a = ((const float4 *) x)[0];
    const float4 b = ((const float4 *) x)[1];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// one MXFP8 block of 32 values held by 4 consecutive lanes (all lanes of the warp must call it): writes the lane's 8 E4M3
// values and returns the UE8M0 code of the block, the smallest power of two that keeps the block within the E4M3 range
static __device__ __forceinline__ uint8_t mxfp8_quantize8(const float * v, uint8_t * out) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        amax = fmaxf(amax, fabsf(v[j]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2, 4));

    int e = -127;
    if (amax > 0.0f && isfinite(amax)) {
        e = (int) ceilf(log2f(amax / 448.0f));
        while (e < 127 && ldexpf(amax, -e) > 448.0f) {
            ++e;
        }
        while (e > -127 && ldexpf(amax, -(e - 1)) <= 448.0f) {
            --e;
        }
        e = max(-127, min(127, e));
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[j] = ggml_cuda_fp32_to_f8_e4m3(ldexpf(v[j], -e));
    }
    return (uint8_t) (e + 127);
}
