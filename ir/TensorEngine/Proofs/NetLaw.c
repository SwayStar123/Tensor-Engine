// Lean compiler output
// Module: TensorEngine.Proofs.NetLaw
// Imports: public import Init public meta import Init public import TensorEngine.Generated.NetLaw public import TensorEngine.Proofs.AdamRelu.Momentum public import TensorEngine.Proofs.NetLaw.AdamBatchRelu public import TensorEngine.Proofs.NetLaw.AdamDegree public import TensorEngine.Proofs.NetLaw.MuonEps0 public import TensorEngine.Proofs.NetLaw.NormAdamRelu public import TensorEngine.Proofs.NetLaw.ReluFresh public import TensorEngine.Proofs.NetLaw.Sgd public import TensorEngine.Proofs.Programs.Degenerate.FrozenMlpLimit public import TensorEngine.Proofs.Programs.NonSmooth.TrainThm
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
lean_object* initialize_TensorEngine_TensorEngine_Generated_NetLaw(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamRelu_Momentum(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_AdamBatchRelu(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_AdamDegree(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_MuonEps0(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_NormAdamRelu(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_ReluFresh(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_Sgd(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenMlpLimit(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_TrainThm(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Generated_NetLaw(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamRelu_Momentum(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NetLaw_AdamBatchRelu(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NetLaw_AdamDegree(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NetLaw_MuonEps0(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NetLaw_NormAdamRelu(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NetLaw_ReluFresh(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NetLaw_Sgd(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenMlpLimit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_TrainThm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
