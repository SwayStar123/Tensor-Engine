// Lean compiler output
// Module: TensorEngine.Proofs.AdamSdeLimit.TwoPoint
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamSde.Moments public import TensorEngine.Proofs.AdamSde.ResponseUniform public import TensorEngine.Proofs.AdamSdeLimit.Lipschitz public import TensorEngine.Proofs.AdamSdeLimit.Slope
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
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Moments(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSde_ResponseUniform(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSdeLimit_Lipschitz(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSdeLimit_Slope(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSdeLimit_TwoPoint(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Moments(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamSde_ResponseUniform(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamSdeLimit_Lipschitz(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamSdeLimit_Slope(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
