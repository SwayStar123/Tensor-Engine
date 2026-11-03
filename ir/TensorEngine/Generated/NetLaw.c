// Lean compiler output
// Module: TensorEngine.Generated.NetLaw
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.NetLaw.Adam public import TensorEngine.Proofs.NetLaw.NormNet public import TensorEngine.Proofs.NetLaw.AdamBatch public import TensorEngine.Proofs.AdamBatch.ReluLimit public import TensorEngine.Proofs.NetLaw.Batch public import TensorEngine.Proofs.NetLaw.MuonBatch public import TensorEngine.Proofs.NetLaw.AttentionAdam public import TensorEngine.Proofs.NormAdam.Eps0 public import TensorEngine.Proofs.AdamRelu.Cfg public import TensorEngine.Proofs.BatchLimit.ReluDefs public import TensorEngine.Proofs.BatchLimit.ReluFresh public import TensorEngine.Proofs.BatchLimit.Trained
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
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_Adam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_NormNet(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_AdamBatch(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_ReluLimit(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_Batch(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_MuonBatch(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_AttentionAdam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Eps0(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamRelu_Cfg(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_ReluDefs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_ReluFresh(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_Trained(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Generated_NetLaw(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_NetLaw_Adam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NetLaw_NormNet(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NetLaw_AdamBatch(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_ReluLimit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NetLaw_Batch(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NetLaw_MuonBatch(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NetLaw_AttentionAdam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Eps0(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamRelu_Cfg(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_ReluDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_ReluFresh(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_Trained(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
