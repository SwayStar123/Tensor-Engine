// Lean compiler output
// Module: TensorEngine.Proofs.AdamSde
// Imports: public import Init public meta import Init public import TensorEngine.Generated.AdamSde public import TensorEngine.Proofs.AdamSde.Early public import TensorEngine.Proofs.AdamSde.Efree public import TensorEngine.Proofs.AdamSde.Fourth public import TensorEngine.Proofs.AdamSde.Lambda public import TensorEngine.Proofs.AdamSde.NegMoment public import TensorEngine.Proofs.AdamSde.Shift public import TensorEngine.Proofs.AdamSdeLimit.Columns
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
lean_object* initialize_TensorEngine_TensorEngine_Generated_AdamSde(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Early(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Efree(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Fourth(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Lambda(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSde_NegMoment(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Shift(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSdeLimit_Columns(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSde(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Generated_AdamSde(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Early(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Efree(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Fourth(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Lambda(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamSde_NegMoment(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Shift(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamSdeLimit_Columns(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
