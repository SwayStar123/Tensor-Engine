// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.LinkBundles
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Independence.Basic public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Positivity public import TensorEngine.Proofs.RuleCheck.ConcreteAttnBasic public import TensorEngine.Proofs.RuleCheck.Link5Claims public import TensorEngine.Proofs.RuleCheck.Link6 public import TensorEngine.Proofs.RuleCheck.Link7Claims public import TensorEngine.Proofs.RuleCheck.LinkBundlesBasic public import TensorEngine.Proofs.RuleCheck.LinkNodeBasic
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
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Positivity(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteAttnBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link5Claims(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link6(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link7Claims(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkBundlesBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkNodeBasic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkBundles(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Independence_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Positivity(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteAttnBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link5Claims(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link6(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link7Claims(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkBundlesBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkNodeBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
