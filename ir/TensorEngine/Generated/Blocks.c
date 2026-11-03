// Lean compiler output
// Module: TensorEngine.Generated.Blocks
// Imports: public import Init public meta import Init public import Mathlib.Probability.Distributions.Gaussian.Multivariate public import TensorEngine.Proofs.Blocks.GqaG public import TensorEngine.Proofs.Blocks.MoeShared public import TensorEngine.Proofs.Blocks.MoeTrainGrad public import TensorEngine.Proofs.Blocks.MqaG public import TensorEngine.Proofs.Blocks.RandOut public import TensorEngine.Proofs.Blocks.RectZdot.ClassRay public import TensorEngine.Proofs.Blocks.RectZdot.OppPair public import TensorEngine.Proofs.Blocks.RectZdot.WitnessT public import TensorEngine.Proofs.Blocks.TrainGrad public import TensorEngine.Proofs.Blocks.TrainWit2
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
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Multivariate(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_GqaG(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeShared(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeTrainGrad(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MqaG(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RandOut(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_ClassRay(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_OppPair(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_WitnessT(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainGrad(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainWit2(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Generated_Blocks(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Multivariate(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_GqaG(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeShared(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeTrainGrad(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_MqaG(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_RandOut(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_ClassRay(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_OppPair(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_WitnessT(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainGrad(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainWit2(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
