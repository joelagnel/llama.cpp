#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-float.cuh"
#include "convert.cuh"
#include "mxfp8.cuh"

#include <map>
#include <mutex>
#include <tuple>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080

static constexpr int MXFP8_BLOCK = 32;     // values per scale
static constexpr int MXFP8_TILE_ROWS = 128; // the cuBLASLt scale layout groups 128 rows x 4 scales into 512 bytes
static constexpr int MXFP8_TILE_COLS = 4;

static bool ggml_cuda_mxfp8_enabled() {
    static const bool v = [] {
        const char * s = getenv("GGML_CUDA_DENSE_MXFP8");
        return s != nullptr && atoi(s) != 0;
    }();
    return v;
}

static int64_t mxfp8_scale_bytes(int64_t rows, int64_t k) {
    const int64_t n_tile_k = (k/MXFP8_BLOCK + MXFP8_TILE_COLS - 1) / MXFP8_TILE_COLS;
    return (rows + MXFP8_TILE_ROWS - 1) / MXFP8_TILE_ROWS * n_tile_k * MXFP8_TILE_ROWS*MXFP8_TILE_COLS;
}

// offset of the scale of row r and K block c in the cuBLASLt VEC32_UE8M0 layout
static __device__ __forceinline__ int64_t mxfp8_scale_offset(const int64_t r, const int c, const int n_tile_k) {
    return ((r / MXFP8_TILE_ROWS)*n_tile_k + c / MXFP8_TILE_COLS)*(MXFP8_TILE_ROWS*MXFP8_TILE_COLS) +
        (r % 32)*16 + ((r % MXFP8_TILE_ROWS) / 32)*4 + c % MXFP8_TILE_COLS;
}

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

// rows of k values (row stride s_row) to E4M3 rows of k bytes and one UE8M0 scale per 32 values,
// the scale being the smallest power of two that keeps the block within the E4M3 range; 4 threads per block of 32
template <typename src_t>
static __global__ void quantize_mxfp8(const src_t * __restrict__ x, uint8_t * __restrict__ q, uint8_t * __restrict__ sf,
        const int64_t rows, const int k, const int64_t s_row, const int n_tile_k) {
    const int64_t g  = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int     nb = k / MXFP8_BLOCK;
    const int64_t b  = g / 4;
    const int     p  = g % 4;
    // lanes past the end stay for the shuffles
    const bool    valid = b < rows*nb;
    const int64_t r = valid ? b / nb : 0;
    const int     c = valid ? b % nb : 0;

    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (valid) {
        mxfp8_load8(x + r*s_row + c*MXFP8_BLOCK + p*8, v);
    }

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

    if (!valid) {
        return;
    }
    uint8_t out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[j] = ggml_cuda_fp32_to_f8_e4m3(ldexpf(v[j], -e));
    }
    *(uint2 *) (q + r*k + c*MXFP8_BLOCK + p*8) = *(const uint2 *) out;
    if (p == 0) {
        sf[mxfp8_scale_offset(r, c, n_tile_k)] = (uint8_t) (e + 127);
    }
}

template <typename src_t>
static void quantize_mxfp8_cuda(const src_t * x, uint8_t * q, uint8_t * sf, int64_t rows, int k, int64_t s_row, cudaStream_t stream) {
    const int     n_tile_k = (k/MXFP8_BLOCK + MXFP8_TILE_COLS - 1) / MXFP8_TILE_COLS;
    const int64_t nthreads = rows*(k/MXFP8_BLOCK)*4;
    quantize_mxfp8<<<(nthreads + 255) / 256, 256, 0, stream>>>(x, q, sf, rows, k, s_row, n_tile_k);
}

struct mxfp8_weight {
    uint8_t * q  = nullptr;
    uint8_t * sf = nullptr;
};

// the MXFP8 copy of a weight, made on first use; nullptr q if it cannot be made now
static mxfp8_weight mxfp8_weight_get(ggml_backend_cuda_context & ctx, const ggml_tensor * w, cudaStream_t stream) {
    static std::mutex mutex;
    static std::map<std::tuple<int, const void *, ggml_type, int64_t, int64_t>, mxfp8_weight> cache;

    const std::tuple<int, const void *, ggml_type, int64_t, int64_t> key{ggml_cuda_get_device(), w->data, w->type, w->ne[0], w->ne[1]};
    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }
    // the allocation is not possible while a CUDA graph is captured
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    if (status != cudaStreamCaptureStatusNone) {
        return {};
    }

    const int64_t n = w->ne[1];
    const int64_t k = w->ne[0];
    mxfp8_weight mw;
    if (cudaMalloc(&mw.q, n*k) != cudaSuccess || cudaMalloc(&mw.sf, mxfp8_scale_bytes(n, k)) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(mw.q);
        return {};
    }
    CUDA_CHECK(cudaMemsetAsync(mw.sf, 0, mxfp8_scale_bytes(n, k), stream));
    if (w->type == GGML_TYPE_F32) {
        quantize_mxfp8_cuda((const float *) w->data, mw.q, mw.sf, n, k, k, stream);
    } else if (w->type == GGML_TYPE_BF16) {
        quantize_mxfp8_cuda((const nv_bfloat16 *) w->data, mw.q, mw.sf, n, k, k, stream);
    } else {
        ggml_cuda_pool_alloc<nv_bfloat16> tmp(ctx.pool(), n*k);
        ggml_get_to_bf16_cuda(w->type)(w->data, tmp.get(), n*k, stream);
        quantize_mxfp8_cuda(tmp.get(), mw.q, mw.sf, n, k, k, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    cache.emplace(key, mw);
    return mw;
}

// The MXFP8 copy of the last src1 quantized on a stream, so that the next matmuls reading the same tensor in the same
// graph_compute call (q/k/v, gate/up) reuse it. The buffer address must stay valid for captured CUDA graphs, so a buffer
// that is outgrown is kept, not freed.
struct mxfp8_src1_cache {
    const ggml_backend_cuda_context * ctx = nullptr;
    uint64_t      graph_compute = 0;
    const void  * data  = nullptr;
    ggml_type     type  = GGML_TYPE_COUNT;
    int64_t       ne0   = 0;
    int64_t       ne1   = 0;
    size_t        nb1   = 0;
    uint8_t     * buf   = nullptr;
    size_t        size  = 0;
    std::vector<uint8_t *> retired;
};

// quantizes src1 into the stream's buffer unless it already holds it; returns the values, or nullptr if no buffer can be had
static const uint8_t * mxfp8_src1_get(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int64_t t, int64_t k,
        int64_t sf_offset, cudaStream_t stream) {
    static std::mutex mutex;
    static std::map<std::pair<int, cudaStream_t>, mxfp8_src1_cache> caches;

    std::lock_guard<std::mutex> lock(mutex);
    mxfp8_src1_cache & c = caches[{ggml_cuda_get_device(), stream}];
    if (c.buf != nullptr && c.ctx == &ctx && c.graph_compute == ctx.graph_compute_count && c.data == src1->data &&
            c.type == src1->type && c.ne0 == src1->ne[0] && c.ne1 == src1->ne[1] && c.nb1 == src1->nb[1]) {
        return c.buf;
    }
    const size_t size = sf_offset + mxfp8_scale_bytes(t, k);
    if (size > c.size) {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        if (status != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        uint8_t * buf = nullptr;
        if (cudaMalloc(&buf, size) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        if (c.buf != nullptr) {
            c.retired.push_back(c.buf);
        }
        c.buf  = buf;
        c.size = size;
    }

    const int64_t s11 = src1->nb[1] / ggml_type_size(src1->type);
    if (src1->type == GGML_TYPE_BF16) {
        quantize_mxfp8_cuda((const nv_bfloat16 *) src1->data, c.buf, c.buf + sf_offset, t, (int) k, s11, stream);
    } else {
        quantize_mxfp8_cuda((const float *) src1->data, c.buf, c.buf + sf_offset, t, (int) k, s11, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    c.ctx           = &ctx;
    c.graph_compute = ctx.graph_compute_count;
    c.data          = src1->data;
    c.type          = src1->type;
    c.ne0           = src1->ne[0];
    c.ne1           = src1->ne[1];
    c.nb1           = src1->nb[1];
    return c.buf;
}

bool ggml_cuda_mul_mat_mxfp8(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // below this many src1 columns the other kernels are fast enough and the activation quantization is not amortized
    constexpr int64_t min_cols = 512;

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_mxfp8_enabled() || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_BLACKWELL || cc >= GGML_CUDA_CC_RUBIN ||
            src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            !ggml_is_contiguous(src0) || src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->ne[1] < min_cols || src0->ne[0] % (MXFP8_BLOCK*MXFP8_TILE_COLS) != 0 || src0->ne[1] % 16 != 0 ||
            (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_BF16 && ggml_get_to_bf16_cuda(src0->type) == nullptr) ||
            (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || src1->nb[0] != ggml_type_size(src1->type) ||
            src1->nb[1] % 16 != 0 || !ggml_cuda_is_aligned(src1, 16) ||
            (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16) || dst->nb[0] != ggml_type_size(dst->type) ||
            dst->nb[1] % 16 != 0 || !ggml_cuda_is_aligned(dst, 16) || ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const mxfp8_weight w = mxfp8_weight_get(ctx, src0, stream);
    if (w.q == nullptr) {
        return false;
    }

    const int64_t n = src0->ne[1];
    const int64_t k = src0->ne[0];
    const int64_t t = src1->ne[1];

    const int64_t sf_offset = GGML_PAD(t*k, 256);
    const uint8_t * x = mxfp8_src1_get(ctx, src1, t, k, sf_offset, stream);
    if (x == nullptr) {
        return false;
    }
    const uint8_t * x_q  = x;
    const uint8_t * x_sf = x + sf_offset;

    cublasLtMatmulDesc_t op_desc;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t trans_a = CUBLAS_OP_T;
    const cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    const void * a_scale = w.sf;
    const void * b_scale = x_sf;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale, sizeof(a_scale)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale, sizeof(b_scale)));

    cublasLtMatrixLayout_t a_desc;
    cublasLtMatrixLayout_t b_desc;
    cublasLtMatrixLayout_t d_desc;
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, k, n, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, k, t, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&d_desc, dst->type == GGML_TYPE_BF16 ? CUDA_R_16BF : CUDA_R_32F, n, t,
        dst->nb[1] / ggml_type_size(dst->type)));

    constexpr size_t workspace_size = 32u << 20;
    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &workspace_size, sizeof(workspace_size)));
    cublasLtMatmulHeuristicResult_t heuristic;
    int returned = 0;
    const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(
        ctx.cublaslt_handle(), op_desc, a_desc, b_desc, d_desc, d_desc, preference, 1, &heuristic, &returned);
    CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(preference));

    const bool ok = status == CUBLAS_STATUS_SUCCESS && returned > 0;
    if (ok) {
        ggml_cuda_pool_alloc<char> workspace(ctx.pool(), std::max<size_t>(heuristic.workspaceSize, 1));
        const float alpha = 1.0f;
        const float beta  = 0.0f;
        CUBLAS_CHECK(cublasLtMatmul(ctx.cublaslt_handle(), op_desc, &alpha, w.q, a_desc, x_q, b_desc,
            &beta, dst->data, d_desc, dst->data, d_desc, &heuristic.algo, workspace.get(), heuristic.workspaceSize, stream));
    }

    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(d_desc));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(b_desc));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(a_desc));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(op_desc));
    return ok;
}

#else

bool ggml_cuda_mul_mat_mxfp8(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
}

#endif
