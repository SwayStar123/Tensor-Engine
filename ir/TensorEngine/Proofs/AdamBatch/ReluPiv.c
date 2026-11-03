// Lean compiler output
// Module: TensorEngine.Proofs.AdamBatch.ReluPiv
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamBatch.ReluRow public import TensorEngine.Proofs.AdamBatch.Diag public import TensorEngine.Proofs.AdamBatch.RowPW public import TensorEngine.Proofs.Programs.NonSmooth.StagePW public import TensorEngine.Proofs.Programs.NonSmooth.TrainPiv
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
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_ReluRow(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_Diag(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_RowPW(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_StagePW(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_TrainPiv(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_ReluPiv(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_ReluRow(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_Diag(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_RowPW(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_StagePW(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_TrainPiv(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
