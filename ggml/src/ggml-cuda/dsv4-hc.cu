#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "cp-async.cuh"
#include "dsv4-hc.cuh"
#include "mm.cuh"
#include "mma.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// affine: weights = w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out, the fused MUL -> ADD -> SIGMOID -> SCALE chain
template <bool gated, bool affine, typename T>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else if constexpr (affine) {
            const float v = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
            wv = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    GGML_ASSERT(!(gated && affine));

    auto kernel = gated ? dsv4_hc_pre<true, false, T> : (affine ? dsv4_hc_pre<false, true, T> : dsv4_hc_pre<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, weights_scale);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

// qwen4exp hc_mix after the norm, with the gate never written: gate = W_up @ lo (W_up Q8_0, rows stream-major),
// mixed = scale * sum_s xn[:, s] * sigmoid(gate[:, s]); lo, xn and mixed are BF16, the gate is rounded to BF16 as the matmul writes it.
// A block takes HC_UP_E embedding columns of all streams (DSV4_HC*HC_UP_E rows of W_up) for HC_UP_TOK tokens. Each warp holds
// all streams of 16 columns for a quarter of the tokens, so the stream sum stays in registers.
static constexpr int HC_UP_E       = 32;
static constexpr int HC_UP_TOK     = 64;
static constexpr int HC_UP_PAD     = 4; // nv_bfloat162 of padding per shared row, against bank conflicts
static constexpr int HC_UP_ROWS    = DSV4_HC*HC_UP_E;
static constexpr int HC_UP_WARPS   = 8;
static constexpr int HC_UP_THREADS = HC_UP_WARPS*WARP_SIZE;

// from_res: xn holds the residual instead, normalized here with the per-stream rstd [n_tokens, DSV4_HC] and the F32 gamma
// [DSV4_HC, n_embd], rounded as the fused hc_post + RMS_NORM -> MUL rounds it
template <bool from_res>
static __global__ void __launch_bounds__(HC_UP_THREADS, 2) dsv4_hc_up_pre_q8_0_bf16(
        const block_q8_0 * __restrict__ w,  const nv_bfloat16 * __restrict__ lo, const nv_bfloat16 * __restrict__ xn,
        nv_bfloat16 * __restrict__ dst, const int n_embd, const int n_k, const int n_tokens,
        const int64_t sw1, const int64_t slo1, const int64_t sxn1, const int64_t sxn2, const int64_t sd1, const float scale,
        const float * __restrict__ rstd, const float * __restrict__ gamma) {
#ifdef AMPERE_MMA_AVAILABLE
    using namespace ggml_cuda_mma;
    typedef tile<16, 8, nv_bfloat162> tile_A;
    typedef tile< 8, 8, nv_bfloat162> tile_B;
    typedef tile<16, 8, float>        tile_C;
    constexpr int warp_tok = HC_UP_TOK/(HC_UP_WARPS/2);
    constexpr int ntiles   = warp_tok/tile_B::I;
    constexpr int stride   = QK8_0/2 + HC_UP_PAD;
    constexpr int x_stride = HC_UP_E + 8; // bf16 per stream row of x_s

    __shared__ __align__(16) nv_bfloat162 a_s[HC_UP_ROWS][stride];
    __shared__ __align__(16) nv_bfloat162 b_s[HC_UP_TOK][stride];
    __shared__ __align__(16) nv_bfloat16  x_s[HC_UP_TOK][DSV4_HC][x_stride];
    __shared__ __align__(16) nv_bfloat16  y_s[HC_UP_TOK][x_stride];
    [[maybe_unused]] __shared__ float rstd_s[HC_UP_TOK][DSV4_HC];
    [[maybe_unused]] __shared__ float gamma_s[DSV4_HC][HC_UP_E];

    ggml_cuda_pdl_lc();
    // the mma tiles take threadIdx.x as the lane
    const int warp = threadIdx.y;
    const int tid  = warp*WARP_SIZE + threadIdx.x;
    const int e0   = blockIdx.x*HC_UP_E;
    const int t0   = blockIdx.y*HC_UP_TOK;

    // warp w: embedding columns (w%2)*16 ... +15 of the block, tokens (w/2)*warp_tok ... of the block, all streams
    const int e_w = (warp % 2)*16;
    const int t_w = (warp / 2)*warp_tok;

    tile_C c[DSV4_HC][ntiles];

    ggml_cuda_pdl_sync();

    if constexpr (from_res) {
        for (int i = tid; i < HC_UP_TOK*DSV4_HC; i += HC_UP_THREADS) {
            rstd_s[i / DSV4_HC][i % DSV4_HC] = t0 + i / DSV4_HC < n_tokens ? rstd[(int64_t) t0*DSV4_HC + i] : 0.0f;
        }
        for (int i = tid; i < DSV4_HC*HC_UP_E; i += HC_UP_THREADS) {
            gamma_s[i / HC_UP_E][i % HC_UP_E] = gamma[(i / HC_UP_E)*n_embd + e0 + i % HC_UP_E];
        }
    }

    // x_s: the streams of the block, one 64-byte row per token and stream, copied asynchronously:
    // only the epilogue reads them, so the copy overlaps the matmul
    for (int i = tid; i < HC_UP_TOK*DSV4_HC; i += HC_UP_THREADS) {
        const int t = i / DSV4_HC;
        const int s = i % DSV4_HC;
        if (t0 + t < n_tokens) {
            const int4 * src = (const int4 *) (xn + e0 + s*sxn1 + (int64_t) (t0 + t)*sxn2);
#pragma unroll
            for (int j = 0; j < HC_UP_E*2/16; ++j) {
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(&x_s[t][s][j*8]), src + j);
            }
        }
    }

    // A: each thread dequantizes half a q8_0 block of one row; B: each thread copies 8 values of lo for one token.
    // The loads of the next K block are issued before the mma of the current one.
    const int r_a = tid / 2;
    const int h_a = tid % 2;
    const int t_b = tid / 4;
    const int p_b = tid % 4;
    const block_q8_0 * w_a = w + ((int64_t) (r_a / HC_UP_E)*n_embd + e0 + r_a % HC_UP_E)*sw1;
    const nv_bfloat16 * lo_b = lo + (int64_t) (t0 + t_b)*slo1 + p_b*8;
    const bool b_valid = t0 + t_b < n_tokens;

    half  d_n;
    char2 q_n[QK8_0/4];
    int4  v_n = make_int4(0, 0, 0, 0);
    auto load_next = [&](const int kb) {
        d_n = w_a[kb].d;
#pragma unroll
        for (int j = 0; j < QK8_0/4; ++j) {
            q_n[j] = ((const char2 *) w_a[kb].qs)[h_a*(QK8_0/4) + j];
        }
        if (b_valid) {
            v_n = *(const int4 *) (lo_b + kb*QK8_0);
        }
    };
    load_next(0);

    for (int kb = 0; kb < n_k/QK8_0; ++kb) {
        {
            // two 16-byte stores per thread instead of eight 4-byte ones
            const float d = __half2float(d_n);
            nv_bfloat162 a_n[QK8_0/4];
#pragma unroll
            for (int j = 0; j < QK8_0/4; ++j) {
                a_n[j] = __floats2bfloat162_rn(d*q_n[j].x, d*q_n[j].y);
            }
#pragma unroll
            for (int j = 0; j < QK8_0/16; ++j) {
                ((int4 *) &a_s[r_a][h_a*(QK8_0/4)])[j] = ((const int4 *) a_n)[j];
            }
            *(int4 *) &b_s[t_b][p_b*4] = v_n;
        }
        __syncthreads();
        if (kb + 1 < n_k/QK8_0) {
            load_next(kb + 1);
        }

#pragma unroll
        for (int kk = 0; kk < QK8_0/16; ++kk) {
            tile_B b[ntiles];
#pragma unroll
            for (int n = 0; n < ntiles; ++n) {
                load_ldmatrix(b[n], &b_s[t_w + n*tile_B::I][kk*tile_B::J], stride);
            }
#pragma unroll
            for (int s = 0; s < DSV4_HC; ++s) {
                tile_A a;
                load_ldmatrix(a, &a_s[s*HC_UP_E + e_w][kk*tile_A::J], stride);
#pragma unroll
                for (int n = 0; n < ntiles; ++n) {
                    mma(c[s][n], a, b[n]);
                }
            }
        }
        __syncthreads();
    }

    cp_async_wait_all();
    __syncthreads();

    // gated streams in the order of dsv4_hc_pre, which reads the BF16 gate of the matmul
#pragma unroll
    for (int n = 0; n < ntiles; ++n) {
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            const int e = e_w + tile_C::get_i(l);
            const int t = t_w + n*tile_B::I + tile_C::get_j(l);
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < DSV4_HC; ++s) {
                const float g = ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(c[s][n].x[l]));
                float x = ggml_cuda_cast<float>(x_s[t][s][e]);
                if constexpr (from_res) {
                    x = ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>((rstd_s[t][s]*x)*gamma_s[s][e]));
                }
                sum += x * (1.0f / (1.0f + expf(-g)));
            }
            y_s[t][e] = ggml_cuda_cast<nv_bfloat16>(scale*sum);
        }
    }
    __syncthreads();

    // one 64-byte row per token
    for (int i = tid; i < HC_UP_TOK*(HC_UP_E*2/16); i += HC_UP_THREADS) {
        const int t = i / (HC_UP_E*2/16);
        const int j = i % (HC_UP_E*2/16);
        if (t0 + t < n_tokens) {
            ((int4 *) (dst + e0 + (int64_t) (t0 + t)*sd1))[j] = ((const int4 *) y_s[t])[j];
        }
    }
#else
    GGML_UNUSED_VARS(w, lo, xn, dst, n_embd, n_k, n_tokens, sw1, slo1, sxn1, sxn2, sd1, scale, rstd, gamma);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE
}

bool ggml_cuda_dsv4_hc_up_pre_supported(const ggml_tensor * mm, const ggml_tensor * pre) {
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * lo = mm->src[1];
    const ggml_tensor * xn = pre->src[0];
    // decode batches keep the matrix-vector kernels, which beat a 64-token tile there
    return xn->ne[2] >= HC_UP_TOK && ggml_get_op_params_i32(pre, 1) != 0 && w->type == GGML_TYPE_Q8_0 && lo->type == GGML_TYPE_BF16 &&
        mm->type == GGML_TYPE_BF16 && xn->type == GGML_TYPE_BF16 && pre->type == GGML_TYPE_BF16 &&
        xn->ne[1] == DSV4_HC && xn->ne[0] % HC_UP_E == 0 && w->ne[1] == DSV4_HC*xn->ne[0] && lo->ne[0] == w->ne[0] &&
        lo->ne[1] == xn->ne[2] && lo->ne[2] == 1 && lo->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
        ggml_is_contiguous_rows(w) && lo->nb[0] == sizeof(nv_bfloat16) && xn->nb[0] == sizeof(nv_bfloat16) && pre->nb[0] == sizeof(nv_bfloat16) &&
        // 16-byte loads and stores of lo, xn and the output rows
        lo->nb[1] % 16 == 0 && (uintptr_t) lo->data % 16 == 0 && xn->nb[1] % 16 == 0 && xn->nb[2] % 16 == 0 && (uintptr_t) xn->data % 16 == 0 &&
        pre->nb[1] % 16 == 0 && (uintptr_t) pre->data % 16 == 0 &&
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc >= GGML_CUDA_CC_AMPERE &&
        GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
}

// xn: the normed streams, or the residual when rstd and gamma are given
static void dsv4_hc_up_pre_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre, const ggml_tensor * xn,
        const float * rstd, const float * gamma) {
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * lo = mm->src[1];

    const int n_embd   = xn->ne[0];
    const int n_tokens = xn->ne[2];

    const dim3 block_dims(WARP_SIZE, HC_UP_THREADS/WARP_SIZE, 1);
    const dim3 grid_dims(n_embd / HC_UP_E, (n_tokens + HC_UP_TOK - 1) / HC_UP_TOK, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(rstd != nullptr ? dsv4_hc_up_pre_q8_0_bf16<true> : dsv4_hc_up_pre_q8_0_bf16<false>, launch_params,
            (const block_q8_0 *) w->data, (const nv_bfloat16 *) lo->data, (const nv_bfloat16 *) xn->data, (nv_bfloat16 *) pre->data,
            n_embd, (int) w->ne[0], n_tokens,
            (int64_t) (w->nb[1] / sizeof(block_q8_0)), (int64_t) (lo->nb[1] / sizeof(nv_bfloat16)),
            (int64_t) (xn->nb[1] / sizeof(nv_bfloat16)), (int64_t) (xn->nb[2] / sizeof(nv_bfloat16)),
            (int64_t) (pre->nb[1] / sizeof(nv_bfloat16)), ggml_get_op_params_f32(pre, 0), rstd, gamma);
}

void ggml_cuda_op_dsv4_hc_up_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre) {
    dsv4_hc_up_pre_cuda(ctx, mm, pre, pre->src[0], nullptr, nullptr);
}

// qwen4exp hyper-connection step in one pass over the residual, BF16 streams: the identity hc_post with scale_out*sigmoid(post),
// the per-stream RMS statistics and the down/inject matmul of the normed streams. The normed streams are never written: the
// matmul multiplies gamma*residual, and each stream's partial product is scaled by its rstd. The hc_up + gated HC_PRE kernel
// normalizes the residual again.
// A block takes HC_MIX_TOK tokens of one stream and writes that stream's F32 partial product; dsv4_hc_mix_reduce sums the
// streams. The blocks of a token tile are adjacent in the grid, so the block output they all read mostly comes from L2.
// Each step stages HC_MIX_KC values of every token. Warp (wm, wn) holds HC_MIX_MT row tiles from row wm*HC_MIX_MT*16 and
// ntiles token tiles from token wn*ntiles*8.
static constexpr int HC_MIX_TOK     = 128;
static constexpr int HC_MIX_KC      = 32;
static constexpr int HC_MIX_WARPS_M = 2;
static constexpr int HC_MIX_WARPS_N = 8;
static constexpr int HC_MIX_WARPS   = HC_MIX_WARPS_M*HC_MIX_WARPS_N;
static constexpr int HC_MIX_THREADS = HC_MIX_WARPS*WARP_SIZE;
static constexpr int HC_MIX_MT      = 9;
static constexpr int HC_MIX_ROWS    = HC_MIX_WARPS_M*HC_MIX_MT*16; // matmul rows, padded with zero weights
static constexpr int HC_MIX_STRIDE  = HC_MIX_KC/2 + HC_UP_PAD;     // nv_bfloat162 per shared row
static constexpr size_t HC_MIX_SMEM = 2*(HC_MIX_ROWS + HC_MIX_TOK)*HC_MIX_STRIDE*sizeof(nv_bfloat162) + HC_MIX_TOK*sizeof(float);

static __global__ void __launch_bounds__(HC_MIX_THREADS, 1) dsv4_hc_mix_down_bf16(
        const nv_bfloat16 * __restrict__ blk, const nv_bfloat16 * __restrict__ res, const nv_bfloat16 * __restrict__ post,
        const float * __restrict__ gamma, const nv_bfloat16 * __restrict__ w,
        nv_bfloat16 * __restrict__ res_new, float * __restrict__ rstd, float * __restrict__ part,
        const int n_embd, const int n_rows, const int n_tokens,
        const int64_t sb1, const int64_t sr1, const int64_t sr2, const int64_t sp0, const int64_t sp1,
        const int64_t sn1, const int64_t sn2, const float gate_scale_out, const float eps) {
#ifdef AMPERE_MMA_AVAILABLE
    using namespace ggml_cuda_mma;
    typedef tile<16, 8, nv_bfloat162> tile_A;
    typedef tile< 8, 8, nv_bfloat162> tile_B;
    typedef tile<16, 8, float>        tile_C;
    constexpr int ntiles = HC_MIX_TOK/(HC_MIX_WARPS_N*tile_B::I);
    constexpr int stride = HC_MIX_STRIDE;
    constexpr int vpt    = HC_MIX_KC*HC_MIX_TOK/HC_MIX_THREADS; // values per thread and step
    static_assert(vpt == 8, "one 16-byte load per thread and step");

    extern __shared__ __align__(16) char smem_mix[];
    nv_bfloat162 (*a_s)[HC_MIX_ROWS][stride] = (nv_bfloat162 (*)[HC_MIX_ROWS][stride]) smem_mix;
    nv_bfloat162 (*b_s)[HC_MIX_TOK][stride]  = (nv_bfloat162 (*)[HC_MIX_TOK][stride]) (a_s + 2);
    float * rstd_s = (float *) (b_s + 2);

    ggml_cuda_pdl_lc();
    // the mma tiles take threadIdx.x as the lane
    const int warp = threadIdx.y;
    const int tid  = warp*WARP_SIZE + threadIdx.x;
    const int s    = blockIdx.x;
    const int t0   = blockIdx.y*HC_MIX_TOK;
    const int n_k  = DSV4_HC*n_embd;
    const int n_kc = n_embd/HC_MIX_KC;
    const int wm   = warp / HC_MIX_WARPS_N;
    const int wn   = warp % HC_MIX_WARPS_N;

    for (int i = tid; i < 2*(HC_MIX_ROWS - n_rows)*stride; i += HC_MIX_THREADS) {
        const int r = i / stride;
        a_s[r % 2][n_rows + r / 2][i % stride] = __floats2bfloat162_rn(0.0f, 0.0f);
    }

    ggml_cuda_pdl_sync();

    // thread (t_b, q_b) combines vpt values of token t_b per step and stages them as B; A is copied asynchronously.
    // The loads of the next step are issued before the mma of the current one.
    const int  t_b   = tid / (HC_MIX_KC/vpt);
    const int  q_b   = tid % (HC_MIX_KC/vpt);
    const int  tok   = t0 + t_b;
    const bool valid = tok < n_tokens;
    const nv_bfloat16 * blk_t = blk     + (int64_t) tok*sb1 + q_b*vpt;
    const nv_bfloat16 * res_t = res     + (int64_t) tok*sr2 + s*sr1 + q_b*vpt;
    nv_bfloat16 *       new_t = res_new + (int64_t) tok*sn2 + s*sn1 + q_b*vpt;
    const float *       g_t   = gamma   + s*n_embd + q_b*vpt;
    const nv_bfloat16 * w_s   = w       + s*n_embd;

    // the same expression as dsv4_hc_post
    const float p = valid ? gate_scale_out * (1.0f / (1.0f + expf(-ggml_cuda_cast<float>(post[s*sp0 + (int64_t) tok*sp1])))) : 0.0f;

    int4   b_n = make_int4(0, 0, 0, 0);
    int4   x_n = make_int4(0, 0, 0, 0);
    float4 g_n[2];
    auto load_next = [&](const int kc) {
        const int e = kc*HC_MIX_KC;
        g_n[0] = ((const float4 *) (g_t + e))[0];
        g_n[1] = ((const float4 *) (g_t + e))[1];
        if (valid) {
            b_n = *(const int4 *) (blk_t + e);
            x_n = *(const int4 *) (res_t + e);
        }
        for (int i = tid; i < n_rows*(HC_MIX_KC/8); i += HC_MIX_THREADS) {
            const int r = i / (HC_MIX_KC/8);
            const int j = i % (HC_MIX_KC/8);
            cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(&a_s[kc % 2][r][j*4]), w_s + (int64_t) r*n_k + e + j*8);
        }
    };
    load_next(0);

    tile_C c[HC_MIX_MT][ntiles];
    float  sumsq = 0.0f;

    for (int kc = 0; kc < n_kc; ++kc) {
        {
            // write the new residual, then stage gamma*residual as the next op would read the residual, rounded to BF16
            const nv_bfloat162 * b2 = (const nv_bfloat162 *) &b_n;
            const nv_bfloat162 * x2 = (const nv_bfloat162 *) &x_n;
            const float *        g  = (const float *) g_n;
            nv_bfloat162 r2[vpt/2];
            nv_bfloat162 v2[vpt/2];
#pragma unroll
            for (int j = 0; j < vpt/2; ++j) {
                const float2 bf = __bfloat1622float2(b2[j]);
                const float2 xf = __bfloat1622float2(x2[j]);
                r2[j] = __floats2bfloat162_rn(bf.x*p + xf.x, bf.y*p + xf.y);
                const float2 rf = __bfloat1622float2(r2[j]);
                sumsq += rf.x*rf.x + rf.y*rf.y;
                v2[j] = __floats2bfloat162_rn(rf.x*g[2*j], rf.y*g[2*j + 1]);
            }
            if (valid) {
                *(int4 *) (new_t + kc*HC_MIX_KC) = *(const int4 *) r2;
            }
            *(int4 *) &b_s[kc % 2][t_b][q_b*(vpt/2)] = valid ? *(const int4 *) v2 : make_int4(0, 0, 0, 0);
        }
        cp_async_wait_all();
        __syncthreads();
        if (kc + 1 < n_kc) {
            load_next(kc + 1);
        }

#pragma unroll
        for (int kk = 0; kk < HC_MIX_KC/16; ++kk) {
            tile_B b[ntiles];
#pragma unroll
            for (int n = 0; n < ntiles; ++n) {
                load_ldmatrix(b[n], &b_s[kc % 2][(wn*ntiles + n)*tile_B::I][kk*tile_B::J], stride);
            }
#pragma unroll
            for (int mt = 0; mt < HC_MIX_MT; ++mt) {
                tile_A a;
                load_ldmatrix(a, &a_s[kc % 2][(wm*HC_MIX_MT + mt)*tile_A::I][kk*tile_A::J], stride);
#pragma unroll
                for (int n = 0; n < ntiles; ++n) {
                    mma(c[mt][n], a, b[n]);
                }
            }
        }
    }

    // the lanes of a token are consecutive
#pragma unroll
    for (int offset = HC_MIX_KC/vpt/2; offset > 0; offset >>= 1) {
        sumsq += __shfl_xor_sync(0xffffffff, sumsq, offset, WARP_SIZE);
    }
    if (q_b == 0) {
        const float r = rsqrtf(sumsq / n_embd + eps);
        rstd_s[t_b] = r;
        if (valid) {
            rstd[(int64_t) tok*DSV4_HC + s] = r;
        }
    }
    __syncthreads();

#pragma unroll
    for (int mt = 0; mt < HC_MIX_MT; ++mt) {
#pragma unroll
        for (int n = 0; n < ntiles; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int m = (wm*HC_MIX_MT + mt)*tile_A::I + tile_C::get_i(l);
                const int t = (wn*ntiles + n)*tile_B::I + tile_C::get_j(l);
                if (m < n_rows && t0 + t < n_tokens) {
                    part[((int64_t) s*n_tokens + t0 + t)*n_rows + m] = rstd_s[t]*c[mt][n].x[l];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(blk, res, post, gamma, w, res_new, rstd, part, n_embd, n_rows, n_tokens,
        sb1, sr1, sr2, sp0, sp1, sn1, sn2, gate_scale_out, eps);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE
}

// sums the partial products of the streams in a fixed order; the matmul writes BF16, then the scale and SILU of the lo rows,
// each rounded to BF16 as the unfused ops write it
static __global__ void dsv4_hc_mix_reduce(const float * __restrict__ part, nv_bfloat16 * __restrict__ lo_inj, nv_bfloat16 * __restrict__ lo_act,
        const int n_rows, const int n_lo, const int n_tokens, const int64_t sli1, const int64_t sla1, const float scale) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    ggml_cuda_pdl_sync();
    if (i >= (int64_t) n_rows*n_tokens) {
        return;
    }
    const int64_t t = i / n_rows;
    const int     m = i % n_rows;
    const int64_t n = (int64_t) n_rows*n_tokens;

    float v = 0.0f;
#pragma unroll
    for (int s = 0; s < DSV4_HC; ++s) {
        v += part[s*n + i];
    }
    const float y = ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(scale*ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(v))));
    lo_inj[t*sli1 + m] = ggml_cuda_cast<nv_bfloat16>(y);
    if (m < n_lo) {
        lo_act[t*sla1 + m] = ggml_cuda_cast<nv_bfloat16>(y / (1.0f + expf(-y)));
    }
}

bool ggml_cuda_op_dsv4_hc_mix(ggml_backend_cuda_context & ctx, ggml_tensor * hc_post, const ggml_tensor * gate_scale_out,
        const ggml_tensor * rms_norm, const ggml_tensor * mul, const ggml_tensor * mm_down, ggml_tensor * lo_inj, ggml_tensor * lo_act,
        const ggml_tensor * mm_up, ggml_tensor * pre) {
    const ggml_tensor * blk   = hc_post->src[0];
    const ggml_tensor * res   = hc_post->src[1];
    const ggml_tensor * post  = gate_scale_out->src[0]->src[0];
    const ggml_tensor * gamma = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    const ggml_tensor * w     = mm_down->src[0];

    const int64_t n_embd   = res->ne[0];
    const int64_t n_tokens = res->ne[2];
    const int64_t n_rows   = w->ne[1];
    const int64_t ts       = sizeof(nv_bfloat16);

    const auto aligned = [](const ggml_tensor * t, size_t n) {
        return (uintptr_t) t->data % n == 0 && t->nb[1] % n == 0 && t->nb[2] % n == 0;
    };
    // the hc_up + HC_PRE kernel reads the new residual as it reads the normed streams
    if (blk->type != GGML_TYPE_BF16 || res->type != GGML_TYPE_BF16 || hc_post->type != GGML_TYPE_BF16 || post->type != GGML_TYPE_BF16 ||
        mm_down->type != GGML_TYPE_BF16 || lo_inj->type != GGML_TYPE_BF16 || lo_act->type != GGML_TYPE_BF16 ||
        gamma->type != GGML_TYPE_F32 || ggml_get_to_bf16_cuda(w->type) == nullptr ||
        res->ne[1] != DSV4_HC || res->ne[3] != 1 || n_embd % HC_MIX_KC != 0 || n_rows > HC_MIX_ROWS || lo_act->ne[0] > n_rows ||
        !ggml_are_same_shape(res, hc_post) || blk->ne[0] != n_embd || blk->ne[1] != n_tokens || ggml_nrows(blk) != n_tokens ||
        gamma->ne[0] != n_embd || gamma->ne[1] != DSV4_HC || !ggml_is_contiguous(gamma) || (uintptr_t) gamma->data % 16 != 0 ||
        w->ne[0] != DSV4_HC*n_embd || !ggml_is_contiguous(w) ||
        lo_inj->ne[0] != n_rows || lo_inj->ne[1] != n_tokens || lo_act->ne[1] != n_tokens ||
        blk->nb[0] != ts || res->nb[0] != ts || hc_post->nb[0] != ts || lo_inj->nb[0] != ts || lo_act->nb[0] != ts ||
        !aligned(blk, 16) || !aligned(res, 16) || !aligned(hc_post, 16) ||
        !ggml_cuda_dsv4_hc_up_pre_supported(mm_up, pre)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();

    const nv_bfloat16 * w_bf16 = ggml_cuda_dense_weight_cache_bf16(w, stream);
    ggml_cuda_pool_alloc<nv_bfloat16> w_alloc(ctx.pool());
    if (w_bf16 == nullptr) {
        w_alloc.alloc(ggml_nelements(w));
        ggml_get_to_bf16_cuda(w->type)(w->data, w_alloc.get(), ggml_nelements(w), stream);
        w_bf16 = w_alloc.get();
    }
    ggml_cuda_pool_alloc<float> rstd(ctx.pool(), n_tokens*DSV4_HC);

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    ggml_cuda_pool_alloc<float> part(ctx.pool(), DSV4_HC*n_tokens*n_rows);
    {
        const dim3 block_dims(WARP_SIZE, HC_MIX_WARPS, 1);
        const dim3 grid_dims(DSV4_HC, (n_tokens + HC_MIX_TOK - 1) / HC_MIX_TOK, 1);
        CUDA_SET_SHARED_MEMORY_LIMIT(dsv4_hc_mix_down_bf16, HC_MIX_SMEM);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, HC_MIX_SMEM, stream);
        ggml_cuda_kernel_launch(dsv4_hc_mix_down_bf16, launch_params,
                (const nv_bfloat16 *) blk->data, (const nv_bfloat16 *) res->data, (const nv_bfloat16 *) post->data,
                (const float *) gamma->data, w_bf16, (nv_bfloat16 *) hc_post->data, rstd.get(), part.get(),
                (int) n_embd, (int) n_rows, (int) n_tokens,
                (int64_t) (blk->nb[1] / ts), (int64_t) (res->nb[1] / ts), (int64_t) (res->nb[2] / ts),
                (int64_t) (post->nb[0] / ts), (int64_t) (post->nb[1] / ts),
                (int64_t) (hc_post->nb[1] / ts), (int64_t) (hc_post->nb[2] / ts),
                ggml_get_op_params_f32(gate_scale_out, 0), eps);
    }
    {
        const int block_size = 256;
        const dim3 grid_dims((n_rows*n_tokens + block_size - 1) / block_size, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, dim3(block_size, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(dsv4_hc_mix_reduce, launch_params,
                (const float *) part.get(), (nv_bfloat16 *) lo_inj->data, (nv_bfloat16 *) lo_act->data,
                (int) n_rows, (int) lo_act->ne[0], (int) n_tokens,
                (int64_t) (lo_inj->nb[1] / ts), (int64_t) (lo_act->nb[1] / ts), ggml_get_op_params_f32(lo_inj, 0));
    }

    dsv4_hc_up_pre_cuda(ctx, mm_up, pre, hc_post, rstd.get(), (const float *) gamma->data);
    return true;
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}
