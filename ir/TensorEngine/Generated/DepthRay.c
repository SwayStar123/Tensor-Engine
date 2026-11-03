// Lean compiler output
// Module: TensorEngine.Generated.DepthRay
// Imports: public import Init public meta import Init public import Mathlib.Analysis.SpecialFunctions.Pow.Real public import TensorEngine.Proofs.DepthRay.AdamMlp public import TensorEngine.Proofs.DepthRay.DriftHalfBridge public import TensorEngine.Proofs.DepthRay.InitLimit public import TensorEngine.Proofs.DepthRay.Lower public import TensorEngine.Proofs.DepthRay.OneStepJoint public import TensorEngine.Proofs.DepthRay.Prefix public import TensorEngine.Proofs.DepthRay.SphereInit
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
lean_object* initialize_mathlib_Mathlib_Analysis_SpecialFunctions_Pow_Real(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_AdamMlp(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_DriftHalfBridge(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_InitLimit(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Lower(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_OneStepJoint(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Prefix(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_SphereInit(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Generated_DepthRay(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_SpecialFunctions_Pow_Real(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_AdamMlp(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_DriftHalfBridge(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_InitLimit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Lower(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_OneStepJoint(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Prefix(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_SphereInit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
