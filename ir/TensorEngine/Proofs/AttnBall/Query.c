// Lean compiler output
// Module: TensorEngine.Proofs.AttnBall.Query
// Imports: public import Init public meta import Init public import Mathlib.Probability.Distributions.Gaussian.Real public import TensorEngine.OpsReal.Norm public import TensorEngine.Proofs.AttnBall.SmallBall public import TensorEngine.Proofs.Composition.Lemmas public import TensorEngine.Proofs.Positivity.Attention public import TensorEngine.Proofs.SoftmaxMeasurable
#include <lean/lean.h>
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunused-label"
#elif defined(__GNUC__) && !defined(__CLANG__)
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-label"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
#ifdef __cplusplus
extern "C" {
#endif
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_OpsReal_Norm(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttnBall_SmallBall(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Composition_Lemmas(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Positivity_Attention(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_SoftmaxMeasurable(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttnBall_Query(uint8_t builtin) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
lean_initialize();
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_OpsReal_Norm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttnBall_SmallBall(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Composition_Lemmas(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Positivity_Attention(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_SoftmaxMeasurable(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
