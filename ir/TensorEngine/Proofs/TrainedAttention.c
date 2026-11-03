// Lean compiler output
// Module: TensorEngine.Proofs.TrainedAttention
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Generated.TrainedAttention public import TensorEngine.Proofs.TrainedAttention.GaussFinal public import TensorEngine.Proofs.TrainedAttention.GaussHalf public import TensorEngine.Proofs.TrainedAttention.WitnessModelClaims public import TensorEngine.Proofs.TrainedAttention.Concentration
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
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Generated_TrainedAttention(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_GaussFinal(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_GaussHalf(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_WitnessModelClaims(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_Concentration(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Generated_TrainedAttention(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_GaussFinal(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_GaussHalf(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_WitnessModelClaims(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_Concentration(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
