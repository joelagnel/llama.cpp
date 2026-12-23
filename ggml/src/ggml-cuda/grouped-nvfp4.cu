#include "grouped-nvfp4.cuh"
#include "common-arch.cuh"

#ifndef GGML_CUDA_NVFP4_GROUPED

bool ggml_cuda_nvfp4_grouped_usable(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        const ggml_cuda_mm_fusion_args_host *) {
    return false;
}

void ggml_cuda_nvfp4_grouped_mul_mat_id(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
        const ggml_cuda_mm_fusion_args_host *, const ggml_cuda_grouped_reduce *) {
    GGML_ABORT("built without GGML_CUDA_NVFP4_GROUPED");
}

#else // GGML_CUDA_NVFP4_GROUPED

#include "convert.cuh"
#include "mxfp8.cuh"
#include "quantize.cuh"
#include "unary.cuh"

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include <cuda_bf16.h>
#include "cute/tensor.hpp"
#include "cutlass/tensor_ref.h"
#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>
#include <type_traits>

namespace {

using ProblemShape = cutlass::gemm::GroupProblemShape<cute::Shape<int, int, int>>; // <M,N,K> per group: M = tokens of the expert, N = expert rows
using UnderlyingProblem = typename ProblemShape::UnderlyingProblemShape;

// the CUTLASS grouped block-scaled GEMM of one value format: ElementInput values, one scale per SfVec values along K
template <typename ElementInput, typename ElementAB, int AlignmentAB, int SfVec_, int ValueBits>
struct grouped_cfg {
    using ElementA     = ElementAB;
    using LayoutATag   = cutlass::layout::RowMajor;
    static constexpr int AlignmentA = AlignmentAB;
    using ElementB     = ElementAB;
    using LayoutBTag   = cutlass::layout::ColumnMajor;
    static constexpr int AlignmentB = AlignmentAB;
    using ElementC     = cutlass::bfloat16_t; // the intermediate is bf16 (fp32 accumulate): half the traffic of the fp32 round trip
    using ElementD     = cutlass::bfloat16_t;
    using LayoutCTag   = cutlass::layout::RowMajor;
    static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
    static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
    using ElementAccumulator = float;
    using ArchTag       = cutlass::arch::Sm120;
    using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
    using ThreadBlockShape = cute::Shape<cute::_128, cute::_128, cute::_128>;
    using ClusterShape     = cute::Shape<cute::_1, cute::_1, cute::_1>;

    using FusionOperation = cutlass::epilogue::fusion::LinearCombination<ElementD, ElementAccumulator, ElementC, ElementAccumulator>;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        ArchTag, OperatorClass, ThreadBlockShape, ClusterShape, cutlass::epilogue::collective::EpilogueTileAuto,
        ElementAccumulator, ElementAccumulator,
        ElementC, LayoutCTag *, AlignmentC,
        ElementD, LayoutCTag *, AlignmentD,
        cutlass::epilogue::collective::EpilogueScheduleAuto, FusionOperation>::CollectiveOp;

    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        ArchTag, OperatorClass,
        ElementA, LayoutATag *, AlignmentA,
        ElementB, LayoutBTag *, AlignmentB,
        ElementAccumulator, ThreadBlockShape, ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
        cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

    using GemmKernel = cutlass::gemm::kernel::GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue>;
    using Gemm       = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    using StrideA   = typename Gemm::GemmKernel::InternalStrideA;
    using StrideB   = typename Gemm::GemmKernel::InternalStrideB;
    using StrideC   = typename Gemm::GemmKernel::InternalStrideC;
    using StrideD   = typename Gemm::GemmKernel::InternalStrideD;
    using LayoutSFA = typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFA;
    using LayoutSFB = typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFB;
    using Sm1xxBlkScaledConfig = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

    static constexpr int SfVec = SfVec_;
    // bytes of a row of K values
    static constexpr __host__ __device__ int64_t row_bytes(const int64_t K) { return K*ValueBits/8; }
};

// NVFP4 (E2M1 values, UE4M3 scale per 16) for the NVFP4 experts, MXFP8 (E4M3 values, UE8M0 scale per 32) for the others
using cfg_nvfp4 = grouped_cfg<cutlass::float_e2m1_t, cutlass::nv_float4_t<cutlass::float_e2m1_t>, 32, 16, 4>;
using cfg_mxfp8 = grouped_cfg<cutlass::float_e4m3_t, cutlass::mx_float8_t<cutlass::float_e4m3_t>, 16, 32, 8>;

constexpr int NG_THREADS = 256;

// ---- routing: sort the (token, slot) pairs by expert ----

static __global__ void k_hist(const int32_t * __restrict__ ids, const int64_t si1, const int n_used, const int64_t n_pairs, int * __restrict__ counts) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) {
        return;
    }
    const int64_t token = i / n_used;
    const int     slot  = i % n_used;
    const int     e     = ids[token*si1 + slot];
    if (e >= 0) { // negative ids are skipped slots
        atomicAdd(&counts[e], 1);
    }
}

// SFA is laid out per expert (rows padded to 128 and K/SfVec to 4 by the CUTLASS scale-factor atom), so the offsets come from the layout size
template <typename Cfg>
static __global__ void k_scan(const int * __restrict__ counts, const int E, const int N, const int K,
        int * __restrict__ row_off, int * __restrict__ sf_off, int * __restrict__ cursor, int * __restrict__ n_valid) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    int r = 0;
    int s = 0;
    for (int e = 0; e < E; ++e) {
        row_off[e] = r;
        sf_off[e]  = s;
        cursor[e]  = 0;
        const int M = counts[e];
        r += M;
        const auto lay = Cfg::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(cute::make_shape(M, N, K, 1));
        s += (int) cute::size(cute::filter_zeros(lay));
    }
    *n_valid = r;
}

static __global__ void k_assign(const int32_t * __restrict__ ids, const int64_t si1, const int n_used, const int64_t n_pairs,
        const int * __restrict__ row_off, int * __restrict__ cursor, int * __restrict__ pair_of_row, int * __restrict__ expert_of_row,
        int * __restrict__ row_of_pair) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) {
        return;
    }
    const int64_t token = i / n_used;
    const int     slot  = i % n_used;
    const int     e     = ids[token*si1 + slot];
    if (e < 0) {
        return;
    }
    const int     p     = row_off[e] + atomicAdd(&cursor[e], 1);
    pair_of_row[p]   = (int) i;
    expert_of_row[p] = e;
    if (row_of_pair) {
        row_of_pair[i] = p;
    }
}

// activation scale factors: linear [row][K/SfVec] codes -> the CUTLASS swizzled SFA layout of the row's expert
template <typename Cfg>
static __global__ void k_swizzle_sfa(const int * __restrict__ n_valid, const uint8_t * __restrict__ codes, const int * __restrict__ expert_of_row,
        const int * __restrict__ row_off, const int * __restrict__ counts, const int * __restrict__ sf_off,
        const int N, const int K, uint8_t * __restrict__ sfa) {
    const int p = blockIdx.x;
    if (p >= *n_valid) {
        return;
    }
    const int e = expert_of_row[p];
    const int M = counts[e];
    const int m = p - row_off[e];
    const auto lay = Cfg::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(cute::make_shape(M, N, K, 1));
    const int nsub = K / Cfg::SfVec;
    for (int isb = threadIdx.x; isb < nsub; isb += blockDim.x) {
        sfa[sf_off[e] + lay(cute::make_coord(m, isb*Cfg::SfVec, 0))] = codes[(int64_t) p*nsub + isb];
    }
}

// one thread per group (set*E + expert)
template <typename Cfg>
static __global__ void k_build_groups(const int * __restrict__ counts, const int * __restrict__ row_off, const int * __restrict__ sf_off,
        const int E, const int n_sets, const int N, const int K,
        uint8_t * __restrict__ a_q, uint8_t * __restrict__ sfa,
        const uint8_t * __restrict__ b0, const uint8_t * __restrict__ sfb0, const uint8_t * __restrict__ b1, const uint8_t * __restrict__ sfb1,
        const int64_t sfb_bytes, __nv_bfloat16 * __restrict__ d, const int64_t d_set_stride,
        void ** ptr_a, void ** ptr_b, void ** ptr_sfa, void ** ptr_sfb, void ** ptr_c, void ** ptr_d,
        typename Cfg::StrideA * stride_a, typename Cfg::StrideB * stride_b, typename Cfg::StrideC * stride_c, typename Cfg::StrideD * stride_d,
        typename Cfg::LayoutSFA * layout_sfa, typename Cfg::LayoutSFB * layout_sfb, UnderlyingProblem * problems) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_sets * E) {
        return;
    }
    const int set = g / E;
    const int e   = g % E;
    const int M   = counts[e];

    problems[g] = cute::make_shape(M, N, K);
    ptr_a[g]    = a_q + (int64_t) row_off[e] * Cfg::row_bytes(K);
    ptr_sfa[g]  = sfa + sf_off[e];
    ptr_b[g]    = (void *) ((set == 0 ? b0 : b1) + (int64_t) e * N * Cfg::row_bytes(K));
    ptr_sfb[g]  = (void *) ((set == 0 ? sfb0 : sfb1) + (int64_t) e * sfb_bytes);
    ptr_c[g]    = d + set * d_set_stride + (int64_t) row_off[e] * N;
    ptr_d[g]    = ptr_c[g];

    stride_a[g] = cutlass::make_cute_packed_stride(typename Cfg::StrideA{}, cute::make_shape(M, K, 1));
    stride_b[g] = cutlass::make_cute_packed_stride(typename Cfg::StrideB{}, cute::make_shape(N, K, 1));
    stride_c[g] = cutlass::make_cute_packed_stride(typename Cfg::StrideC{}, cute::make_shape(M, N, 1));
    stride_d[g] = cutlass::make_cute_packed_stride(typename Cfg::StrideD{}, cute::make_shape(M, N, 1));
    layout_sfa[g] = Cfg::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(cute::make_shape(M, N, K, 1));
    layout_sfb[g] = Cfg::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(cute::make_shape(M, N, K, 1));
}

// broadcast activations (gate/up: one src1 row per token): quantize each token once, then gather into the expert-sorted rows
static __global__ void k_iota(int * __restrict__ pair_of_tok, int * __restrict__ n_tok, const int64_t n_tokens, const int n_used) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n_tokens) {
        pair_of_tok[t] = (int) (t * n_used);
    }
    if (t == 0) {
        *n_tok = (int) n_tokens;
    }
}

static __global__ void k_gather_rows(const int * __restrict__ n_valid, const int * __restrict__ pair_of_row, const int n_used,
        const uint8_t * __restrict__ q_tok, const uint8_t * __restrict__ codes_tok, const float * __restrict__ rscale_tok,
        uint8_t * __restrict__ a_q, float * __restrict__ rscale, const int * __restrict__ expert_of_row,
        const int * __restrict__ row_off, const int * __restrict__ counts, const int * __restrict__ sf_off,
        const int N, const int K, uint8_t * __restrict__ sfa) {
    const int p = blockIdx.x;
    if (p >= *n_valid) {
        return;
    }
    const int token = pair_of_row[p] / n_used;
    const int e = expert_of_row[p];
    const int M = counts[e];
    const int m = p - row_off[e];
    const uint4 * src = (const uint4 *) (q_tok + (int64_t) token * (K/2));
    uint4 * dst4 = (uint4 *) (a_q + (int64_t) p * (K/2));
    for (int i = threadIdx.x; i < K/32; i += blockDim.x) {
        dst4[i] = src[i];
    }
    const auto lay = cfg_nvfp4::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(cute::make_shape(M, N, K, 1));
    const int nsub = K / 16;
    for (int isb = threadIdx.x; isb < nsub; isb += blockDim.x) {
        sfa[sf_off[e] + lay(cute::make_coord(m, isb*16, 0))] = codes_tok[(int64_t) token*nsub + isb];
    }
    if (threadIdx.x == 0) {
        rscale[p] = rscale_tok[token];
    }
}

// ---- weights: GGUF block_nvfp4 rows -> separate data [E][N][K/2] and swizzled SFB [E][sfb_bytes] ----

static __global__ void k_repack_w(const char * __restrict__ src0, const int64_t nb01, const int64_t nb02,
        const int E, const int N, const int K, uint8_t * __restrict__ bdata, uint8_t * __restrict__ sfb, const int64_t sfb_bytes) {
    const int64_t nblk  = K / 64;
    const int64_t total = (int64_t) E * N * nblk;
    const auto lay = cfg_nvfp4::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(cute::make_shape(128, N, K, 1));
    for (int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; t < total; t += (int64_t) gridDim.x * blockDim.x) {
        const int64_t b = t % nblk;
        const int64_t n = (t / nblk) % N;
        const int64_t e = t / (nblk * N);
        const block_nvfp4 * blk = (const block_nvfp4 *) (src0 + e*nb02 + n*nb01) + b;
        const uint32_t * s32 = (const uint32_t *) blk->qs;
        uint32_t * d32 = (uint32_t *) (bdata + (e*N + n) * (K/2) + b*32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            d32[i] = s32[i];
        }
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            sfb[e*sfb_bytes + lay(cute::make_coord((int) n, (int) (b*64 + sb*16), 0))] = blk->d[sb];
        }
    }
}

// ---- MXFP8 weights: BF16 rows of n_e experts from e0 -> data [E][N][K] and swizzled SFB [E][sfb_bytes]; 4 threads per 32 values ----

static __global__ void k_repack_w_mxfp8(const __nv_bfloat16 * __restrict__ w, const int e0, const int n_e, const int N, const int K,
        uint8_t * __restrict__ bdata, uint8_t * __restrict__ sfb, const int64_t sfb_bytes) {
    const int64_t nblk  = K / 32;
    const int64_t g     = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t b     = g / 4;
    const int     part  = g % 4;
    const bool    valid = b < (int64_t) n_e * N * nblk; // lanes past the end stay for the shuffles
    const int64_t bb    = valid ? b : 0;
    const int64_t kb    = bb % nblk;
    const int64_t n     = (bb / nblk) % N;
    const int64_t e     = bb / (nblk * N);
    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (valid) {
        mxfp8_load8(w + (e*N + n)*K + kb*32 + part*8, v);
    }
    uint8_t out[8];
    const uint8_t code = mxfp8_quantize8(v, out);
    if (!valid) {
        return;
    }
    *(uint2 *) (bdata + ((e0 + e)*N + n)*K + kb*32 + part*8) = *(const uint2 *) out;
    if (part == 0) {
        const auto lay = cfg_mxfp8::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(cute::make_shape(128, N, K, 1));
        sfb[(e0 + e)*sfb_bytes + lay(cute::make_coord((int) n, (int) (kb*32), 0))] = code;
    }
}

// ---- MXFP8 activations: the src1 row of each expert-sorted row -> linear E4M3 rows and [row][K/32] UE8M0 codes ----

template <typename src_t>
static __global__ void k_quantize_rows_mxfp8(const src_t * __restrict__ x, const int * __restrict__ pair_of_row, const int * __restrict__ n_valid,
        const int n_used, const int64_t s11, const int64_t s12, const int K, uint8_t * __restrict__ a_q, uint8_t * __restrict__ codes) {
    const int p = blockIdx.x;
    if (p >= *n_valid) {
        return;
    }
    const int     pair  = pair_of_row[p];
    const int64_t token = pair / n_used;
    const int     slot  = pair % n_used;
    const src_t * x_row = x + token*s12 + slot*s11;
    // one warp, K % 256 == 0: every lane takes part in every block
    for (int i0 = threadIdx.x*8; i0 < K; i0 += WARP_SIZE*8) {
        float v[8];
        mxfp8_load8(x_row + i0, v);
        uint8_t out[8];
        const uint8_t code = mxfp8_quantize8(v, out);
        *(uint2 *) (a_q + (int64_t) p*K + i0) = *(const uint2 *) out;
        if (threadIdx.x % 4 == 0) {
            codes[(int64_t) p*(K/32) + i0/32] = code;
        }
    }
}

// ---- output: acc * row scale * expert weight scale (+ GLU), scattered to dst ----

template <ggml_type type_dst, bool fused>
static __global__ void k_epilogue(const int * __restrict__ n_valid, const __nv_bfloat16 * __restrict__ d_up, const __nv_bfloat16 * __restrict__ d_gate, const float * __restrict__ rscale,
        const int * __restrict__ pair_of_row, const int * __restrict__ expert_of_row,
        const float * __restrict__ xs, const float * __restrict__ gs, const int N, const int n_used,
        char * __restrict__ dst, const size_t nb0, const size_t nb1, const size_t nb2, const ggml_glu_op op, const float limit) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    const int p     = blockIdx.x;
    if (p >= *n_valid) {
        return;
    }
    const int pair  = pair_of_row[p];
    const int e     = expert_of_row[p];
    const int token = pair / n_used;
    const int slot  = pair % n_used;
    const float rs  = rscale ? rscale[p] : 1.0f;
    const float sx  = xs ? xs[e] : 1.0f;
    const float sg  = gs ? gs[e] : 1.0f;
    char * out = dst + slot*nb1 + (int64_t) token*nb2;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        const float up = __bfloat162float(d_up[(int64_t) p*N + j]) * rs * sx;
        float v = up;
        if constexpr (fused) {
            const float gate = __bfloat162float(d_gate[(int64_t) p*N + j]) * rs * sg;
            v = ggml_cuda_op_glu_single(op, gate, up, limit);
        }
        *(dst_t *) (out + j*nb0) = ggml_cuda_cast<dst_t>(v);
    }
}

// the MoE weighted reduction straight from the GEMM rows: dst[token] = sum over the slots of row * row scale * expert scale * weight,
// 8 columns per thread; the skipped slots (no row) add nothing, as their zero dst rows in the MMQ path
template <typename dst_t>
static __global__ void k_reduce(const __nv_bfloat16 * __restrict__ d, const float * __restrict__ rscale, const int * __restrict__ row_of_pair,
        const float * __restrict__ es, const float * __restrict__ w, const int N, const int n_used, dst_t * __restrict__ dst) {
    const int64_t token = blockIdx.x;
    const int     j     = 8*(blockIdx.y*blockDim.x + threadIdx.x);
    if (j >= N) {
        return;
    }
    float sum[8] = {0.0f};
    for (int s = 0; s < n_used; ++s) {
        const int64_t pair = token*n_used + s;
        const int     row  = row_of_pair[pair];
        if (row < 0) {
            continue;
        }
        const float f = (rscale ? rscale[row] : 1.0f) * (es ? es[pair] : 1.0f) * w[pair];
        float v[8];
        mxfp8_load8(d + (int64_t) row*N + j, v);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            sum[k] += v[k]*f;
        }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        dst[token*N + j + k] = ggml_cuda_cast<dst_t>(sum[k]);
    }
}

// the dst rows of the skipped slots (negative expert id) are zero, as in the MMQ path
template <ggml_type type_dst>
static __global__ void k_zero_skipped(const int32_t * __restrict__ ids, const int64_t si1, const int n_used, const int64_t n_pairs, const int N,
        char * __restrict__ dst, const size_t nb0, const size_t nb1, const size_t nb2) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) {
        return;
    }
    const int64_t token = i / n_used;
    const int     slot  = i % n_used;
    if (ids[token*si1 + slot] >= 0) {
        return;
    }
    char * out = dst + slot*nb1 + token*nb2;
    for (int j = 0; j < N; ++j) {
        *(dst_t *) (out + j*nb0) = ggml_cuda_cast<dst_t>(0.0f);
    }
}

struct weights_t {
    uint8_t * b = nullptr;
    uint8_t * sfb = nullptr;
    int64_t sfb_bytes = 0;
};

static std::mutex g_mutex;
static std::map<std::tuple<const void *, int, int, int>, weights_t> g_weights;

template <typename Cfg>
static int64_t sfb_bytes_for(const int N, const int K) {
    const auto lay = Cfg::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(cute::make_shape(128, N, K, 1));
    return (int64_t) cute::size(cute::filter_zeros(lay));
}

static bool weights_ready(const ggml_tensor * w) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_weights.count({w->data, (int) w->ne[0], (int) w->ne[1], (int) w->ne[2]}) > 0;
}

static void repack_weights(ggml_cuda_pool & pool, const ggml_tensor * w, const weights_t & wt, cudaStream_t stream) {
    const int K = w->ne[0];
    const int N = w->ne[1];
    const int E = w->ne[2];
    CUDA_CHECK(cudaMemsetAsync(wt.sfb, 0, (size_t) E * wt.sfb_bytes, stream));
    if (w->type == GGML_TYPE_NVFP4) {
        const int64_t total = (int64_t) E * N * (K/64);
        const int blocks = (int) std::min<int64_t>((total + NG_THREADS - 1) / NG_THREADS, 65535);
        k_repack_w<<<blocks, NG_THREADS, 0, stream>>>((const char *) w->data, w->nb[1], w->nb[2], E, N, K, wt.b, wt.sfb, wt.sfb_bytes);
    } else {
        // MXFP8 through BF16, a few experts at a time
        constexpr int chunk = 16;
        ggml_cuda_pool_alloc<__nv_bfloat16> tmp(pool, (size_t) std::min(chunk, E) * N * K);
        for (int e0 = 0; e0 < E; e0 += chunk) {
            const int n_e = std::min(chunk, E - e0);
            for (int e = 0; e < n_e; ++e) {
                ggml_get_to_bf16_cuda(w->type)((const char *) w->data + (e0 + e)*w->nb[2], tmp.get() + (int64_t) e*N*K, (int64_t) N*K, stream);
            }
            const int64_t nthreads = (int64_t) n_e * N * (K/32) * 4;
            k_repack_w_mxfp8<<<(int) ((nthreads + NG_THREADS - 1) / NG_THREADS), NG_THREADS, 0, stream>>>(
                tmp.get(), e0, n_e, N, K, wt.b, wt.sfb, wt.sfb_bytes);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

static int64_t weight_bytes(const ggml_tensor * w) {
    const int64_t nk = w->ne[0] * w->ne[1] * w->ne[2];
    return w->type == GGML_TYPE_NVFP4 ? cfg_nvfp4::row_bytes(nk) : cfg_mxfp8::row_bytes(nk);
}

static int64_t weight_sfb_bytes(const ggml_tensor * w) {
    return w->type == GGML_TYPE_NVFP4 ? sfb_bytes_for<cfg_nvfp4>(w->ne[1], w->ne[0]) : sfb_bytes_for<cfg_mxfp8>(w->ne[1], w->ne[0]);
}

static const weights_t & get_weights(ggml_cuda_pool & pool, const ggml_tensor * w, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(g_mutex);
    const std::tuple<const void *, int, int, int> key{w->data, (int) w->ne[0], (int) w->ne[1], (int) w->ne[2]};
    auto it = g_weights.find(key);
    if (it != g_weights.end()) {
        return it->second;
    }
    weights_t wt;
    wt.sfb_bytes = weight_sfb_bytes(w);
    CUDA_CHECK(cudaMalloc((void **) &wt.b,   (size_t) weight_bytes(w)));
    CUDA_CHECK(cudaMalloc((void **) &wt.sfb, (size_t) w->ne[2] * wt.sfb_bytes));
    repack_weights(pool, w, wt, stream);
    return g_weights.emplace(key, wt).first->second;
}

static bool env_enabled() {
    static const bool v = [] {
        const char * s = getenv("GGML_CUDA_NVFP4_GROUPED");
        return s && atoi(s) != 0;
    }();
    return v;
}

// MXFP8 grouped GEMM for the expert matmuls of other weight types (the down projection of the NVFP4-HQ checkpoints, Q8_0 and Q6_K)
static bool env_mxfp8_enabled() {
    static const bool v = [] {
        const char * s = getenv("GGML_CUDA_MXFP8_GROUPED");
        return s && atoi(s) != 0;
    }();
    return v;
}

static bool env_nocache() {
    static const bool v = [] {
        const char * s = getenv("GGML_CUDA_NVFP4_GROUPED_NOCACHE");
        return s && atoi(s) != 0;
    }();
    return v;
}

// minimum token/expert rows per expert; the 128-row GEMM tiles are mostly padding below that
static int64_t env_min_rows_per_expert() {
    static const int64_t v = [] {
        const char * s = getenv("GGML_CUDA_NVFP4_GROUPED_MIN_ROWS_PER_EXPERT");
        return s ? (int64_t) atoll(s) : (int64_t) 32;
    }();
    return v;
}

// the fp32 accumulator round trip costs more than the faster GEMM saves for a short K (the down projection)
static int64_t env_min_k() {
    static const int64_t v = [] {
        const char * s = getenv("GGML_CUDA_NVFP4_GROUPED_MIN_K");
        return s ? (int64_t) atoll(s) : (int64_t) 1024;
    }();
    return v;
}

} // namespace

bool ggml_cuda_nvfp4_grouped_usable(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    if (!ids) {
        return false;
    }
    // the repacked weights are kept by address: a copy of host weights in a compute buffer (the scheduler copies them to the
    // GPU for a large batch) holds other weights at the same address in a later graph
    const auto in_weights = [](const ggml_tensor * t) {
        return t->buffer != nullptr && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    };
    if (!env_nocache() && (!in_weights(src0) || (fusion && fusion->gate && !in_weights(fusion->gate)))) {
        return false;
    }
    // MXFP8: other weight types, one src1 row per expert slot, no fusion
    const bool mxfp8 = src0->type != GGML_TYPE_NVFP4;
    if (mxfp8 ? (!env_mxfp8_enabled() || ggml_get_to_bf16_cuda(src0->type) == nullptr || fusion || src1->ne[1] == 1 ||
                 src0->ne[0] % 256 != 0 || ggml_get_src_scale(dst, 0) != nullptr)
              : !env_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!blackwell_mma_available(cc)) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return false;
    }
    if (ids->type != GGML_TYPE_I32 || src1->ne[3] != 1 || src0->ne[3] != 1 || src0->ne[2] > 1024) {
        return false;
    }
    if (src0->ne[0] % 64 != 0 || src0->ne[1] % 4 != 0) {
        return false;
    }
    if (ids->ne[0] * ids->ne[1] < env_min_rows_per_expert() * src0->ne[2] || (!mxfp8 && src0->ne[0] < env_min_k())) {
        return false;
    }
    if (fusion) {
        if (fusion->x_bias || fusion->gate_bias || fusion->shared_dst || fusion->shared_up || fusion->shared_gate) {
            return false;
        }
        if (fusion->gate && (fusion->gate->type != GGML_TYPE_NVFP4 || !ggml_are_same_shape(fusion->gate, src0) || !fusion->x_scale)) {
            return false;
        }
    }
    // the first use repacks the weights (allocations), which is not possible while a CUDA graph is captured
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(ctx.stream(), &st);
    if (st != cudaStreamCaptureStatusNone && !weights_ready(src0)) {
        return false;
    }
    return true;
}

template <typename Cfg>
static void grouped_mul_mat_id(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion, const ggml_cuda_grouped_reduce * reduce) {
    cudaStream_t stream = ctx.stream();

    const int E      = src0->ne[2];
    const int N      = src0->ne[1];
    const int K      = src0->ne[0];
    const int n_used = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    const int64_t R  = n_tokens * n_used;
    const bool fused = fusion && fusion->gate;
    const int n_sets = fused ? 2 : 1;
    const int G      = n_sets * E;
    constexpr bool nvfp4 = std::is_same_v<Cfg, cfg_nvfp4>;
    const int64_t row_bytes = Cfg::row_bytes(K);
    const int     nsub      = K / Cfg::SfVec;

    ggml_cuda_pool & pool = ctx.pool();

    ggml_cuda_pool_alloc<uint8_t> tmp_b0(pool), tmp_sfb0(pool), tmp_b1(pool), tmp_sfb1(pool);
    weights_t tmp_w0, tmp_w1;
    if (env_nocache()) {
        tmp_w0.sfb_bytes = tmp_w1.sfb_bytes = weight_sfb_bytes(src0);
        tmp_b0.alloc((size_t) weight_bytes(src0));
        tmp_sfb0.alloc((size_t) E * tmp_w0.sfb_bytes);
        tmp_w0.b = tmp_b0.get();
        tmp_w0.sfb = tmp_sfb0.get();
        repack_weights(pool, src0, tmp_w0, stream);
        if (fused) {
            tmp_b1.alloc((size_t) weight_bytes(fusion->gate));
            tmp_sfb1.alloc((size_t) E * tmp_w1.sfb_bytes);
            tmp_w1.b = tmp_b1.get();
            tmp_w1.sfb = tmp_sfb1.get();
            repack_weights(pool, fusion->gate, tmp_w1, stream);
        }
    }
    const weights_t & w0 = env_nocache() ? tmp_w0 : get_weights(pool, src0, stream);
    const weights_t & w1 = fused ? (env_nocache() ? tmp_w1 : get_weights(pool, fusion->gate, stream)) : w0;

    ggml_cuda_pool_alloc<int> counts(pool, E), row_off(pool, E), sf_off(pool, E), cursor(pool, E), n_valid(pool, 1);
    ggml_cuda_pool_alloc<int> pair_of_row(pool, R), expert_of_row(pool, R), row_of_pair(pool, reduce ? R : 1);
    const bool bcast = nvfp4 && src1->ne[1] == 1; // one activation row per token: quantize it once and gather
    const int64_t n_q = bcast ? n_tokens : R;
    ggml_cuda_pool_alloc<uint8_t> a_q(pool, (size_t) R * row_bytes), q_tmp(pool, std::max<size_t>(1, (size_t) (bcast ? n_tokens : 0) * row_bytes)), codes(pool, (size_t) n_q * nsub);
    ggml_cuda_pool_alloc<float> rscale(pool, nvfp4 ? R : 1), rscale_tok(pool, std::max<int64_t>(1, bcast ? n_tokens : 0));
    ggml_cuda_pool_alloc<int> tok_pair(pool, std::max<int64_t>(1, bcast ? n_tokens : 0)), n_tok(pool, 1);
    const size_t sfa_cap = ((size_t) R + 128 * (size_t) E) * nsub + 1024;
    ggml_cuda_pool_alloc<uint8_t> sfa(pool, sfa_cap);
    const int64_t d_set_stride = R * N;
    ggml_cuda_pool_alloc<__nv_bfloat16> d(pool, (size_t) n_sets * d_set_stride);

    ggml_cuda_pool_alloc<UnderlyingProblem> problems(pool, G);
    ggml_cuda_pool_alloc<void *> ptr_a(pool, G), ptr_b(pool, G), ptr_sfa(pool, G), ptr_sfb(pool, G), ptr_c(pool, G), ptr_d(pool, G);
    ggml_cuda_pool_alloc<typename Cfg::StrideA> stride_a(pool, G);
    ggml_cuda_pool_alloc<typename Cfg::StrideB> stride_b(pool, G);
    ggml_cuda_pool_alloc<typename Cfg::StrideC> stride_c(pool, G);
    ggml_cuda_pool_alloc<typename Cfg::StrideD> stride_d(pool, G);
    ggml_cuda_pool_alloc<typename Cfg::LayoutSFA> layout_sfa(pool, G);
    ggml_cuda_pool_alloc<typename Cfg::LayoutSFB> layout_sfb(pool, G);

    const int64_t si1 = ids->nb[1] / sizeof(int32_t);
    GGML_ASSERT(ids->nb[0] == sizeof(int32_t));
    const int pair_blocks = (int) ((R + NG_THREADS - 1) / NG_THREADS);

    CUDA_CHECK(cudaMemsetAsync(counts.get(), 0, E * sizeof(int), stream));
    if (reduce) {
        CUDA_CHECK(cudaMemsetAsync(row_of_pair.get(), 0xff, R * sizeof(int), stream));
    }
    k_hist<<<pair_blocks, NG_THREADS, 0, stream>>>((const int32_t *) ids->data, si1, n_used, R, counts.get());
    k_scan<Cfg><<<1, 1, 0, stream>>>(counts.get(), E, N, K, row_off.get(), sf_off.get(), cursor.get(), n_valid.get());
    k_assign<<<pair_blocks, NG_THREADS, 0, stream>>>((const int32_t *) ids->data, si1, n_used, R, row_off.get(), cursor.get(),
        pair_of_row.get(), expert_of_row.get(), reduce ? row_of_pair.get() : nullptr);

    const size_t ts1 = ggml_type_size(src1->type);
    CUDA_CHECK(cudaMemsetAsync(sfa.get(), 0, sfa_cap, stream));
    if (bcast) {
        k_iota<<<(int) ((n_tokens + NG_THREADS - 1) / NG_THREADS), NG_THREADS, 0, stream>>>(tok_pair.get(), n_tok.get(), n_tokens, n_used);
        ggml_cuda_quantize_nvfp4_rows(src1->data, src1->type, tok_pair.get(), n_tok.get(), q_tmp.get(), codes.get(), rscale_tok.get(), K,
            src1->nb[1] / ts1, src1->nb[2] / ts1, src1->ne[1], n_used, n_tokens, stream);
        k_gather_rows<<<(int) R, 128, 0, stream>>>(n_valid.get(), pair_of_row.get(), n_used, q_tmp.get(), codes.get(), rscale_tok.get(),
            a_q.get(), rscale.get(), expert_of_row.get(), row_off.get(), counts.get(), sf_off.get(), N, K, sfa.get());
    } else {
        if constexpr (nvfp4) {
            ggml_cuda_quantize_nvfp4_rows(src1->data, src1->type, pair_of_row.get(), n_valid.get(), a_q.get(), codes.get(), rscale.get(), K,
                src1->nb[1] / ts1, src1->nb[2] / ts1, src1->ne[1], n_used, R, stream);
        } else if (src1->type == GGML_TYPE_BF16) {
            k_quantize_rows_mxfp8<<<(int) R, WARP_SIZE, 0, stream>>>((const nv_bfloat16 *) src1->data, pair_of_row.get(), n_valid.get(), n_used,
                src1->nb[1] / ts1, src1->nb[2] / ts1, K, a_q.get(), codes.get());
        } else {
            k_quantize_rows_mxfp8<<<(int) R, WARP_SIZE, 0, stream>>>((const float *) src1->data, pair_of_row.get(), n_valid.get(), n_used,
                src1->nb[1] / ts1, src1->nb[2] / ts1, K, a_q.get(), codes.get());
        }
        k_swizzle_sfa<Cfg><<<(int) R, 128, 0, stream>>>(n_valid.get(), codes.get(), expert_of_row.get(), row_off.get(), counts.get(), sf_off.get(), N, K, sfa.get());
    }

    k_build_groups<Cfg><<<(G + 63) / 64, 64, 0, stream>>>(counts.get(), row_off.get(), sf_off.get(), E, n_sets, N, K, a_q.get(), sfa.get(),
        w0.b, w0.sfb, w1.b, w1.sfb, w0.sfb_bytes, d.get(), d_set_stride,
        ptr_a.get(), ptr_b.get(), ptr_sfa.get(), ptr_sfb.get(), ptr_c.get(), ptr_d.get(),
        stride_a.get(), stride_b.get(), stride_c.get(), stride_d.get(), layout_sfa.get(), layout_sfb.get(), problems.get());
    CUDA_CHECK(cudaGetLastError());

    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = ggml_cuda_get_device();
    hw_info.sm_count  = ggml_cuda_info().devices[hw_info.device_id].nsm;

    using Gemm = typename Cfg::Gemm;
    typename Gemm::Arguments arguments;
    decltype(arguments.epilogue.thread) fusion_args;
    fusion_args.alpha_ptr = nullptr;
    fusion_args.beta_ptr  = nullptr;
    fusion_args.alpha = 1.0f;
    fusion_args.alpha_ptr_array = nullptr;
    fusion_args.dAlpha = {cute::_0{}, cute::_0{}, 0};
    fusion_args.beta = 0.0f;
    fusion_args.beta_ptr_array = nullptr;
    fusion_args.dBeta = {cute::_0{}, cute::_0{}, 0};

    typename Gemm::GemmKernel::TileSchedulerArguments scheduler;

    arguments = typename Gemm::Arguments {
        cutlass::gemm::GemmUniversalMode::kGrouped,
        {G, problems.get(), nullptr},
        {(const typename Gemm::ElementA **) ptr_a.get(), stride_a.get(), (const typename Gemm::ElementB **) ptr_b.get(), stride_b.get(),
         (const typename Gemm::GemmKernel::CollectiveMainloop::ElementSF **) ptr_sfa.get(), layout_sfa.get(),
         (const typename Gemm::GemmKernel::CollectiveMainloop::ElementSF **) ptr_sfb.get(), layout_sfb.get()},
        {fusion_args, (const typename Gemm::ElementC **) ptr_c.get(), stride_c.get(),
         (typename Gemm::EpilogueOutputOp::ElementOutput **) ptr_d.get(), stride_d.get()},
        hw_info, scheduler
    };

    Gemm gemm;
    const size_t workspace_size = Gemm::get_workspace_size(arguments);
    ggml_cuda_pool_alloc<uint8_t> workspace(pool, workspace_size);
    GGML_ASSERT(gemm.can_implement(arguments) == cutlass::Status::kSuccess);
    GGML_ASSERT(gemm.initialize(arguments, workspace.get(), stream) == cutlass::Status::kSuccess);
    GGML_ASSERT(gemm.run(stream) == cutlass::Status::kSuccess);

    if (reduce) {
        GGML_ASSERT(!fused && N % 8 == 0);
        const float * es = reduce->expert_scale ? (const float *) reduce->expert_scale->data : nullptr;
        const float * w  = (const float *) reduce->weights->data;
        const dim3 grid((unsigned) n_tokens, (N/8 + 127) / 128);
        if (reduce->dst->type == GGML_TYPE_F32) {
            k_reduce<<<grid, 128, 0, stream>>>(d.get(), nvfp4 ? rscale.get() : nullptr, row_of_pair.get(), es, w, N, n_used, (float *) reduce->dst->data);
        } else {
            k_reduce<<<grid, 128, 0, stream>>>(d.get(), nvfp4 ? rscale.get() : nullptr, row_of_pair.get(), es, w, N, n_used,
                (nv_bfloat16 *) reduce->dst->data);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const float * xs = fusion && fusion->x_scale    ? (const float *) fusion->x_scale->data    : nullptr;
    const float * gs = fusion && fusion->gate_scale ? (const float *) fusion->gate_scale->data : nullptr;
    const __nv_bfloat16 * d_gate = fused ? d.get() + d_set_stride : nullptr;
    const ggml_glu_op op = fusion ? fusion->glu_op : GGML_GLU_OP_SWIGLU;
    const float limit    = fusion ? fusion->glu_limit : 0.0f;

#define NVFP4_GROUPED_EPILOGUE(TYPE_DST, FUSED) \
    k_epilogue<TYPE_DST, FUSED><<<(int) R, NG_THREADS, 0, stream>>>(n_valid.get(), d.get(), d_gate, nvfp4 ? rscale.get() : nullptr, pair_of_row.get(), expert_of_row.get(), \
        xs, gs, N, n_used, (char *) dst->data, dst->nb[0], dst->nb[1], dst->nb[2], op, limit)
    if (dst->type == GGML_TYPE_F32) {
        if (fused) { NVFP4_GROUPED_EPILOGUE(GGML_TYPE_F32, true); } else { NVFP4_GROUPED_EPILOGUE(GGML_TYPE_F32, false); }
    } else {
        if (fused) { NVFP4_GROUPED_EPILOGUE(GGML_TYPE_BF16, true); } else { NVFP4_GROUPED_EPILOGUE(GGML_TYPE_BF16, false); }
    }
#undef NVFP4_GROUPED_EPILOGUE
    if (dst->type == GGML_TYPE_F32) {
        k_zero_skipped<GGML_TYPE_F32><<<pair_blocks, NG_THREADS, 0, stream>>>((const int32_t *) ids->data, si1, n_used, R, N, (char *) dst->data, dst->nb[0], dst->nb[1], dst->nb[2]);
    } else {
        k_zero_skipped<GGML_TYPE_BF16><<<pair_blocks, NG_THREADS, 0, stream>>>((const int32_t *) ids->data, si1, n_used, R, N, (char *) dst->data, dst->nb[0], dst->nb[1], dst->nb[2]);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_nvfp4_grouped_mul_mat_id(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion, const ggml_cuda_grouped_reduce * reduce) {
    if (src0->type == GGML_TYPE_NVFP4) {
        grouped_mul_mat_id<cfg_nvfp4>(ctx, src0, src1, ids, dst, fusion, reduce);
    } else {
        grouped_mul_mat_id<cfg_mxfp8>(ctx, src0, src1, ids, dst, fusion, reduce);
    }
}

#endif // GGML_CUDA_NVFP4_GROUPED
