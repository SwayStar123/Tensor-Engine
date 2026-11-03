// Lean compiler output
// Module: TensorEngine.Generated.ActLower
// Imports: public import Init public meta import Init public import Mathlib.Probability.CDF public import Mathlib.Probability.Distributions.Gaussian.Real public import TensorEngine.Ops.Elementwise public import TensorEngine.OpsReal.Gelu public import TensorEngine.Proofs.ActLower.CdfCheck public import TensorEngine.Proofs.ActLower.Check public import TensorEngine.Proofs.Limits.Defs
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
lean_object* initialize_mathlib_Mathlib_Probability_CDF(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Elementwise(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_OpsReal_Gelu(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ActLower_CdfCheck(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ActLower_Check(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Limits_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Generated_ActLower(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_CDF(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops_Elementwise(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_OpsReal_Gelu(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ActLower_CdfCheck(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ActLower_Check(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Limits_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
