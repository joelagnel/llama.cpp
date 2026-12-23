#include "common-context.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// weights_scale: the SCALE node of a fused MUL -> ADD -> SIGMOID -> SCALE chain feeding src[1]
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale = nullptr);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);
// fused MUL_MAT(W_up, lo) -> RESHAPE -> gated DSV4_HC_PRE, the gate is never written
bool ggml_cuda_dsv4_hc_up_pre_supported(const ggml_tensor * mm, const ggml_tensor * pre);
void ggml_cuda_op_dsv4_hc_up_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre);
// a whole qwen4exp hyper-connection step: SIGMOID -> SCALE -> identity DSV4_HC_POST -> RMS_NORM -> MUL -> MUL_MAT(W_down, xn) -> SCALE,
// SILU of its lo rows, then the fused hc_up + gated HC_PRE; returns false (and launches nothing) if the tensors do not fit
bool ggml_cuda_op_dsv4_hc_mix(ggml_backend_cuda_context & ctx, ggml_tensor * hc_post, const ggml_tensor * gate_scale_out,
        const ggml_tensor * rms_norm, const ggml_tensor * mul, const ggml_tensor * mm_down, ggml_tensor * lo_inj, ggml_tensor * lo_act,
        const ggml_tensor * mm_up, ggml_tensor * pre);
