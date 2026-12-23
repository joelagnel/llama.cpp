#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "gated-delta-net-mma.cuh"
#include "convert.cuh"
#include "mma.cuh"

#include <climits>
#include <mutex>

namespace ggml_cuda_gated_delta_net_mma {
constexpr int D = 128;
using bf16      = nv_bfloat16;

// LO: false when the values are exact in BF16, the residuals are then zero and not stored
template <int R, int C, bool LO = true> struct alignas(16) matrix {
#ifdef GGML_USE_HIP
    static constexpr int alloc = C + 4;
#else
    static constexpr int alloc = C;
#endif // GGML_USE_HIP
    bf16 hi[R * alloc], lo[LO ? R * alloc : 1];

    static __device__ __forceinline__ int index(int r, int c) {
#ifdef GGML_USE_HIP
        return r * alloc + c;
#else
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
#endif // GGML_USE_HIP
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
#ifdef GGML_USE_MUSA
        store(r, c, x.x);
        store(r, c + 1, x.y);
#else
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        if constexpr (LO) {
            *reinterpret_cast<nv_bfloat162 *>(lo + i) =
                __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
        }
#endif // GGML_USE_MUSA
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        if constexpr (LO) {
            lo[i] = __float2bfloat16(x - __bfloat162float(h));
        }
    }
};

template <int C, int V, bool K_LO> struct alignas(128) shared {
    matrix<C, D>       q;
    matrix<C, D, K_LO> k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

// BF16 keys are exact in BF16, so the zero residuals of k are neither stored nor multiplied.
template <typename T, int C, int V> using shared_t = shared<C, V, !std::is_same_v<T, bf16>>;

#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
using namespace ggml_cuda_mma;
#ifdef GGML_USE_HIP
using acc    = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
using a_tile = tile<16, 8, nv_bfloat162, get_input_data_layout()>;
using b_tile = a_tile;
#else
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;
#endif // GGML_USE_HIP

template <class tile_t, bool TRANS, int R, int C, bool LO>
__device__ __forceinline__ tile_t load(const matrix<R, C, LO> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data = low ? m.lo : m.hi;
#ifdef GGML_USE_HIP
#ifdef AMD_MFMA_AVAILABLE
    if constexpr (!TRANS) {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            t.x[i] = *reinterpret_cast<const nv_bfloat162 *>(data + m.index(r, c));
        }
    } else {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            const bf16 x = data[m.index(c, r)];
            const bf16 y = data[m.index(c + 1, r)];
            t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
        }
    }
#else
#pragma unroll
    for (int i = 0; i < tile_t::ne; ++i) {
        const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
        const bf16 x = data[TRANS ? m.index(c, r) : m.index(r, c)];
        const bf16 y = data[TRANS ? m.index(c + 1, r) : m.index(r, c + 1)];
        t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
    }
#endif // AMD_MFMA_AVAILABLE
#else
    const auto * packed = reinterpret_cast<const nv_bfloat162 *>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
#endif // GGML_USE_HIP
    return t;
}

// B is addressed as B-transpose. Preserve both BF16 first-order residual terms, skip the zero ones.
template <int K, bool TA = false, bool TB = false, int AR, int AC, bool AL, int BR, int BC, bool BL>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC, AL> & a, const matrix<BR, BC, BL> & b, int row,
                                        int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        if constexpr (AL) {
            const auto al = load<a_tile, TA>(a, row, k, true);
            mma(c, al, bh);
        }
        if constexpr (BL) {
            const auto bl = load<b_tile, TB>(b, col, k, true);
            mma(c, ah, bl);
        }
        mma(c, ah, bh);
    }
}

template <int R, int C, bool LO>
__device__ __forceinline__ void store(matrix<R, C, LO> & m, const acc & x, int r, int c) {
#pragma unroll
#ifdef GGML_USE_HIP
    for (int i = 0; i < acc::ne; ++i) {
        m.store(r + acc::get_i(i), c + acc::get_j(i), x.x[i]);
    }
#else
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
#endif // GGML_USE_HIP
}
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)

// Each block owns at most V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual BF16 operands inside the block.
// T: type of q, k and v
// A head splits into slices(V) blocks; when they cannot be equal, the first ones are one N-column tile wider.
template <int V> constexpr int slices() {
    return (D + V - 1) / V;
}

template <typename T, int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args<T> a) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(256 % warp_size == 0, "block must span a whole number of waves");
    constexpr int warps = 256 / warp_size;
    constexpr int input_rows = warp_size / 32;  // input rows a wave stages per step
#ifdef GGML_USE_HIP
    constexpr int N = 16;
#else
    constexpr int N = 8;
#endif // GGML_USE_HIP
    constexpr int tiles = D / N;  // value column tiles of a head
    constexpr int S = slices<V>();
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && V == N * ((tiles + S - 1) / S), "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s    = *reinterpret_cast<shared_t<T, C, V> *>(bytes);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * warp_size + lane;
    const int sub = warp_size > 32 ? lane / 32 : 0;
    const int slane = warp_size > 32 ? lane % 32 : lane;
    const int slice = blockIdx.x % S;
    const int h = (blockIdx.x / S) % a.H;
    const int seq = blockIdx.x / (S * a.H);
    // column tiles of this slice and its first column, constants when the slices are equal
    constexpr bool equal = tiles % S == 0;
    const int cols = equal ? V / N : tiles / S + (slice < tiles % S);
    const int width = cols * N;
    const int v0 = equal ? slice * V : (slice * (tiles / S) + min(slice, tiles % S)) * N;
    // ragged: the tokens of this seq are [tok0, tok0 + n_tokens) of dim 2, the seq strides are 0
    const bool ragged = a.seq_info != nullptr;
    const int64_t tok0 = ragged ? a.seq_info[4 * seq + 1] : 0;
    const int64_t n_tokens = ragged ? a.seq_info[4 * seq + 2] : a.n_tokens;
    const bool keep = ragged && a.seq_info[4 * seq + 3] != 0;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1 + tok0 * a.sq2;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0 + tok0 * a.sv2;
    const int64_t goff = seq * a.sb3 + h * a.sb1 + tok0 * a.sb2;
    float * out = a.dst + ((ragged ? tok0 : (int64_t) seq * a.n_tokens) * a.H + h) * D + v0;
    constexpr int state_tiles = (D / 16) * (V / N);
    constexpr int PER_WARP = state_tiles / warps;
    static_assert(state_tiles % warps == 0, "state must divide across warps");
    // state tile j of this warp, false past the columns of a narrower slice
    auto state_tile = [&](int j, int & r, int & c) {
        const int ti = warp + j * warps;
        r = (ti / cols) * 16;
        c = (ti % cols) * N;
        return equal || ti < (D / 16) * cols;
    };
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        int r, c;
        if (!state_tile(j, r, c)) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    // q and k of an input row of this thread, zero past the tokens
    auto read_qk = [&](int64_t t, T (&q)[4], T (&k)[4]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = k[i] = ggml_cuda_cast<T>(0.f);
        }
        if (t < n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * slane;
            if constexpr (std::is_same_v<T, float>) {
                if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                    const float4 q4 = *reinterpret_cast<const float4 *>(a.q + off);
                    const float4 k4 = *reinterpret_cast<const float4 *>(a.k + off);
                    q[0] = q4.x, q[1] = q4.y, q[2] = q4.z, q[3] = q4.w;
                    k[0] = k4.x, k[1] = k4.y, k[2] = k4.z, k[3] = k4.w;
                    return;
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                q[i] = a.q[off + i];
                k[i] = a.k[off + i];
            }
        }
    };
    // Carry inputs of the next chunk in registers to hide global-load latency, unconverted so that the loads do not
    // stall: the first eight q/k rows with V32; all of them, the gates and v with V48.
    constexpr int  QK_ROWS      = warps * input_rows;
    constexpr bool PREFETCH     = C == 16 && (V == 32 || V == 48);
    constexpr bool PREFETCH_ALL = C == 16 && V == 48 && C <= warp_size;
    constexpr int  QK_STEPS     = PREFETCH_ALL ? C / QK_ROWS : 1;
    constexpr int  V_TILES      = ((C / 16) * (V / N) + warps - 1) / warps;
    T              next_q[QK_STEPS][4];
    T              next_k[QK_STEPS][4];
    T              next_v[V_TILES][acc::ne];
    float          next_g    = 0.f;
    float          next_beta = 0.f;
    auto           prefetch_qk = [&](int64_t t1) {
#pragma unroll
        for (int j = 0; j < QK_STEPS; ++j) {
            read_qk(t1 + warp * input_rows + sub + QK_ROWS * j, next_q[j], next_k[j]);
        }
        if (PREFETCH_ALL && warp == 0) {
            const bool in = lane < C && t1 + lane < n_tokens;
            next_g        = in ? a.g[goff + (t1 + lane) * a.sb2] : 0.f;
            next_beta     = in ? a.beta[goff + (t1 + lane) * a.sb2] : 0.f;
        }
    };
    // v of the projection tiles of this warp
    auto prefetch_v = [&](int64_t t1) {
#pragma unroll
        for (int p = 0; p < V_TILES; ++p) {
            const int ti = warp + p * warps;
            if (ti < (C / 16) * cols) {
                const int r = (ti / cols) * 16;
                const int c = (ti % cols) * N;
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int64_t t = t1 + r + acc::get_i(i);
                    next_v[p][i] = t < n_tokens ? a.v[voff + t * a.sv2 + c + acc::get_j(i)] : ggml_cuda_cast<T>(0.f);
                }
            }
        }
    };
    if constexpr (PREFETCH) {
        prefetch_qk(0);
    }
    if constexpr (PREFETCH_ALL) {
        prefetch_v(0);
    }
    for (int64_t t0 = 0; t0 < n_tokens; t0 += C) {
        const int valid = min((int64_t) C, n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / QK_ROWS; ++j) {
            const int t = warp * input_rows + sub + QK_ROWS * j;
            const int d = 4 * slane;
            T q[4];
            T k[4];
            if (PREFETCH && j < QK_STEPS) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    q[i] = next_q[j][i];
                    k[i] = next_k[j][i];
                }
            } else {
                read_qk(t0 + t, q, k);
            }
            float qf[4];
            float kf[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qf[i] = ggml_cuda_cast<float>(q[i]);
                kf[i] = ggml_cuda_cast<float>(k[i]);
            }
            s.q.store2(t, d, make_float2(qf[0] * a.scale, qf[1] * a.scale));
            s.q.store2(t, d + 2, make_float2(qf[2] * a.scale, qf[3] * a.scale));
            s.k.store2(t, d, make_float2(kf[0], kf[1]));
            s.k.store2(t, d + 2, make_float2(kf[2], kf[3]));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += warp_size) {
                const int   t    = base + lane;
                float       g    = PREFETCH_ALL ? next_g : (t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f);
                const float beta = PREFETCH_ALL ? next_beta : (t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f);
#pragma unroll
                for (int offset = 1; offset < warp_size; offset *= 2) {
                    const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = ggml_cuda_shfl(g, warp_size - 1, warp_size);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            int r, c;
            if (state_tile(j, r, c)) {
                store(s.scratch.state, state[j], r, c);
            }
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < n_tokens) {
                prefetch_qk(t0 + C);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp.
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32;
        acc            base_output[((C / 16) * (V / N) + warps - 1) / warps];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (V == 32) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = (V == 32 ? warp - 4 : warp); ti < (C / 16) * cols; ti += (V == 32 ? 4 : warps)) {
                const int r = (ti / cols) * 16;
                const int c = (ti % cols) * N;
                acc qs;
                acc ks;
                product<D, false, true>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = r + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = PREFETCH_ALL ? ggml_cuda_cast<float>(next_v[ti / warps][i]) :
                                        t < valid ? ggml_cuda_cast<float>(a.v[voff + (t0 + t) * a.sv2 + v]) : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
                    base_output[ti / warps].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (V != 32 || warp < 4); ti += (V == 32 ? 4 : warps)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (V == 32) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        if constexpr (C == 16 && warps == 8 && V < D) {
            // A half warp per row, rows warp and warp + 8 at once: the same operations in shorter dependency chains.
            // Not for whole heads, which are short of registers.
            const int row = warp + 8 * (lane / 16);
            const int col = lane % 16;
            float     x   = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            for (int pivot = warp + 7; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(x, (lane & 16) | pivot, 32);
                if (pivot < row && col < pivot) {
                    x -= xp * s.lower[s.lower_index(pivot, col)];
                }
            }
            s.inverse.store(row, col, x);
        } else {
            for (int row = warp; row < C; row += warps) {
                float x[(C + warp_size - 1) / warp_size];
#pragma unroll
                for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                    const int col = lane + warp_size * j;
                    x[j] = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
                }
                for (int pivot = row - 1; pivot > 0; --pivot) {
                    const float xp = ggml_cuda_shfl(x[pivot / warp_size], pivot % warp_size, warp_size);
#pragma unroll
                    for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                        const int col = lane + warp_size * j;
                        if (col < pivot) {
                            x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                    if (lane + warp_size * j < C) {
                        s.inverse.store(row, lane + warp_size * j, x[j]);
                    }
                }
            }
        }
        if constexpr (V != 32) {
            project();
        }
        __syncthreads();
        if constexpr (PREFETCH_ALL) {
            if (t0 + C < n_tokens) {
                prefetch_v(t0 + C);
            }
        }
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * cols; ti += warps) {
            const int r = (ti / cols) * 16;
            const int c = (ti % cols) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * cols && (!SPLIT_PROJECTION || warp >= 4);
             ti += warps) {
            const int r = (ti / cols) * 16;
            const int c = (ti % cols) * N;
            acc       x;
            product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i);
                const int v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output[ti / warps].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * width; i += warps * warp_size) {
            const int t = i / width;
            const int v = i % width;
            const int j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            int r, c;
            if (!state_tile(j, r, c)) {
                continue;
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }
    // a ragged seq that keeps its tokens pending already has its state in place
    if (keep) {
        return;
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        int r, c;
        if (!state_tile(j, r, c)) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
}

template <typename T, int C, int V, int BLOCKS = 1>
static bool init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared_t<T, C, V>) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single<T, C, V, BLOCKS>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 sizeof(shared_t<T, C, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

enum class gdn_path {
    ar,
    slice32_one_block,
    slice32_two_blocks,
    slice48_two_blocks,
    slice64,
    whole_head
};

// SMs available to the grid. GGML_CUDA_GDN_SM_COUNT overrides the count of the device, for example
// GGML_CUDA_GDN_SM_COUNT=48 runs the DGX Spark (GB10) schedule on a larger GPU to test it.
static int gdn_sm_count(int device) {
    static const int sm_count = [] {
        const char * env = getenv("GGML_CUDA_GDN_SM_COUNT");
        return env ? atoi(env) : 0;
    }();
    return sm_count > 0 ? sm_count : ggml_cuda_info().devices[device].nsm;
}

template <typename T>
static gdn_path select_gdn_mma_path(int device, const ggml_cuda_gdn_mma_args<T> & a) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    // ragged: the longest seq selects the path, the shorter ones run the same kernel
    const int64_t n_tokens = a.seq_info != nullptr ? a.n_seq_tokens_max : a.n_tokens;
    if (!a.eligible || a.H_k != 16 || (a.H != 16 && a.H != 32 && a.H != 48 && a.H != 64) || n_tokens < 64 ||
        a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / (a.H * 4)) {
        return gdn_path::ar;
    }
    const auto &  info  = ggml_cuda_info().devices[device];
    const int64_t nsm   = gdn_sm_count(device);
    const int64_t heads = a.H * a.n_seqs;
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_RDNA3_5(info.cc)) {
        if (n_tokens < 2048) {
            return gdn_path::ar;
        }
        return init<T, 16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    if (GGML_CUDA_CC_IS_CDNA(info.cc)) {
        if (!amd_mfma_available(info.cc)) {
            return gdn_path::ar;
        }
        const int64_t blocks            = heads * 2;
        const int64_t blocks_nwaves     = (blocks + nsm - 1) / nsm;
        const int64_t blocks_efficiency = 100 * blocks / (nsm * blocks_nwaves);
        if (blocks_nwaves > 1 && blocks_efficiency < 60) {
            return gdn_path::ar;
        }
        return init<T, 16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    return gdn_path::ar;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(info, nsm, heads);
    return gdn_path::ar;
#else
    // Enable only architectures benchmarked for this schedule. MMA support alone does not imply a speedup.
    if (!ampere_mma_available(info.cc) ||
        (info.cc != GGML_CUDA_CC_AMPERE_GA10X && info.cc != GGML_CUDA_CC_ADA_LOVELACE &&
         info.cc != GGML_CUDA_CC_BLACKWELL && info.cc != GGML_CUDA_CC_GB10)) {
        return gdn_path::ar;
    }
    // Value splitting pays off when whole heads leave at least half the SMs idle.
    if (heads * 2 <= nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (heads * 4 <= nsm) {
            return init<T, 16, 32, 1>(device) ? gdn_path::slice32_one_block : gdn_path::ar;
        }
        return init<T, 16, 32, 2>(device) ? gdn_path::slice32_two_blocks : gdn_path::ar;
    }
    // Whole heads still leave SMs idle in their last wave. Three slices of 48/40/40 columns run two blocks per SM, a
    // pair of them takes about SLICE48_PAIR_TIME / 16 of the time of a whole head alone. Split when the waves of
    // slices are faster, e.g. 32 heads on 48 SMs: one wave of 96 slices instead of one of 32 heads.
    constexpr int64_t SLICE48_PAIR_TIME = 12;
    const int64_t     head_waves        = (heads + nsm - 1) / nsm;
    const int64_t     slice48_waves     = (heads * slices<48>() + 2 * nsm - 1) / (2 * nsm);
    if (slice48_waves * SLICE48_PAIR_TIME < head_waves * 16 && init<T, 16, 48, 2>(device)) {
        return gdn_path::slice48_two_blocks;
    }
    return init<T, 16, 128>(device) ? gdn_path::whole_head : gdn_path::ar;
#endif // GGML_USE_HIP
}
}  // namespace
using namespace ggml_cuda_gated_delta_net_mma;

template <typename T>
bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args<T> & a) {
    return a.state_out && select_gdn_mma_path(device, a) != gdn_path::ar;
}

template <typename T>
bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args<T> & a, cudaStream_t stream) {
    if (!a.state_out) {
        return false;
    }
    const auto path = select_gdn_mma_path(device, a);
    if (path == gdn_path::ar) {
        return false;
    }
#ifdef GGML_USE_HIP
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    gdn_single<T, 16, 64>
        <<<a.H * a.n_seqs * 2, dim3(warp_size, 256 / warp_size), sizeof(shared_t<T, 16, 64>), stream>>>(a);
#else
    if (path == gdn_path::slice32_two_blocks) {
        gdn_single<T, 16, 32, 2><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared_t<T, 16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_one_block) {
        gdn_single<T, 16, 32, 1><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared_t<T, 16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice48_two_blocks) {
        gdn_single<T, 16, 48, 2>
            <<<a.H * a.n_seqs * slices<48>(), dim3(32, 8), sizeof(shared_t<T, 16, 48>), stream>>>(a);
    } else {
        gdn_single<T, 16, 128><<<a.H * a.n_seqs, dim3(32, 8), sizeof(shared_t<T, 16, 128>), stream>>>(a);
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template bool ggml_cuda_gdn_mma_supported<float>(int, const ggml_cuda_gdn_mma_args<float> &);
template bool ggml_cuda_gdn_mma_supported<nv_bfloat16>(int, const ggml_cuda_gdn_mma_args<nv_bfloat16> &);
template bool ggml_cuda_gdn_mma_launch<float>(int, const ggml_cuda_gdn_mma_args<float> &, cudaStream_t);
template bool ggml_cuda_gdn_mma_launch<nv_bfloat16>(int, const ggml_cuda_gdn_mma_args<nv_bfloat16> &, cudaStream_t);
