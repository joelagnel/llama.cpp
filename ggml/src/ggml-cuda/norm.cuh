#include "common-context.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

// the identity DSV4_HC_POST with the weights gate_scale_out*sigmoid(post), then RMS_NORM -> MUL of its output
// returns false, launching nothing, when the rows cannot take the fused path
bool ggml_cuda_op_dsv4_hc_post_rms_norm_fused(ggml_backend_cuda_context & ctx,
                                              ggml_tensor *               hc_post,
                                              const ggml_tensor *         gate_scale_out,
                                              ggml_tensor *               rms_norm,
                                              ggml_tensor *               mul_tensor);

// F32 RMS_NORM -> MUL by an F32 weight, then MUL by sigmoid(z) with the type of z (qwen4exp GDN output norm)
// returns false, launching nothing, when the rows cannot take the fused path
bool ggml_cuda_op_rms_norm_gate_fused(ggml_backend_cuda_context & ctx,
                                      const ggml_tensor *         rms_norm,
                                      const ggml_tensor *         mul_tensor,
                                      const ggml_tensor *         sigmoid,
                                      ggml_tensor *               gated);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);
