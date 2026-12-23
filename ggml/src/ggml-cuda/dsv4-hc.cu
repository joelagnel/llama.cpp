#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "cp-async.cuh"
#include "dsv4-hc.cuh"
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

static __global__ void __launch_bounds__(HC_UP_THREADS, 2) dsv4_hc_up_pre_q8_0_bf16(
        const block_q8_0 * __restrict__ w,  const nv_bfloat16 * __restrict__ lo, const nv_bfloat16 * __restrict__ xn,
        nv_bfloat16 * __restrict__ dst, const int n_embd, const int n_k, const int n_tokens,
        const int64_t sw1, const int64_t slo1, const int64_t sxn1, const int64_t sxn2, const int64_t sd1, const float scale) {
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
                sum += ggml_cuda_cast<float>(x_s[t][s][e]) * (1.0f / (1.0f + expf(-g)));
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
    GGML_UNUSED_VARS(w, lo, xn, dst, n_embd, n_k, n_tokens, sw1, slo1, sxn1, sxn2, sd1, scale);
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

void ggml_cuda_op_dsv4_hc_up_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre) {
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * lo = mm->src[1];
    const ggml_tensor * xn = pre->src[0];

    const int n_embd   = xn->ne[0];
    const int n_tokens = xn->ne[2];

    const dim3 block_dims(WARP_SIZE, HC_UP_THREADS/WARP_SIZE, 1);
    const dim3 grid_dims(n_embd / HC_UP_E, (n_tokens + HC_UP_TOK - 1) / HC_UP_TOK, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_up_pre_q8_0_bf16, launch_params,
            (const block_q8_0 *) w->data, (const nv_bfloat16 *) lo->data, (const nv_bfloat16 *) xn->data, (nv_bfloat16 *) pre->data,
            n_embd, (int) w->ne[0], n_tokens,
            (int64_t) (w->nb[1] / sizeof(block_q8_0)), (int64_t) (lo->nb[1] / sizeof(nv_bfloat16)),
            (int64_t) (xn->nb[1] / sizeof(nv_bfloat16)), (int64_t) (xn->nb[2] / sizeof(nv_bfloat16)),
            (int64_t) (pre->nb[1] / sizeof(nv_bfloat16)), ggml_get_op_params_f32(pre, 0));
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
