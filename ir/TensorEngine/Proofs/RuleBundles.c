// Lean compiler output
// Module: TensorEngine.Proofs.RuleBundles
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Generated.RuleBundles public import TensorEngine.Proofs.RuleBundles.Attained public import TensorEngine.Proofs.RuleBundles.WitAttendSpread public import TensorEngine.Proofs.RuleBundles.WitAttnNet public import TensorEngine.Proofs.RuleBundles.WitDeepNet public import TensorEngine.Proofs.RuleBundles.WitLastMatrix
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
lean_object* initialize_TensorEngine_TensorEngine_Generated_RuleBundles(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_Attained(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitAttendSpread(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitAttnNet(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitDeepNet(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitLastMatrix(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Generated_RuleBundles(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_Attained(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitAttendSpread(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitAttnNet(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitDeepNet(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitLastMatrix(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
