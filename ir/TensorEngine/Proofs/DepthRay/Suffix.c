// Lean compiler output
// Module: TensorEngine.Proofs.DepthRay.Suffix
// Imports: public import Init public meta import Init public import Mathlib.Probability.Distributions.Gaussian.Real public import Mathlib.Probability.Independence.Integration public import Mathlib.Probability.Independence.InfinitePi public import Mathlib.Analysis.CStarAlgebra.Matrix public import Mathlib.MeasureTheory.Constructions.BorelSpace.ContinuousLinearMap public import TensorEngine.Proofs.DepthRay.OpBounds public import TensorEngine.Proofs.DepthRay.StreamScale public import TensorEngine.Proofs.HDepth.ForcedResponse public import TensorEngine.Proofs.Programs.Stability.Net public import TensorEngine.Proofs.Programs.Stability.Tail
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
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_truncBefore___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_truncBefore___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_truncBefore(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_truncBefore___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_truncBefore___redArg(lean_object* v_k_1_, lean_object* v_Ws_2_, lean_object* v_p_3_){
_start:
{
lean_object* v_fst_4_; uint8_t v___x_5_; 
v_fst_4_ = lean_ctor_get(v_p_3_, 0);
v___x_5_ = lean_nat_dec_lt(v_fst_4_, v_k_1_);
if (v___x_5_ == 0)
{
lean_object* v___x_6_; 
lean_dec_ref(v_p_3_);
lean_dec(v_Ws_2_);
v___x_6_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_6_;
}
else
{
lean_object* v___x_7_; 
v___x_7_ = lean_apply_1(v_Ws_2_, v_p_3_);
return v___x_7_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_truncBefore___redArg___boxed(lean_object* v_k_8_, lean_object* v_Ws_9_, lean_object* v_p_10_){
_start:
{
lean_object* v_res_11_; 
v_res_11_ = lp_TensorEngine_TensorEngine_DepthRay_truncBefore___redArg(v_k_8_, v_Ws_9_, v_p_10_);
lean_dec(v_k_8_);
return v_res_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_truncBefore(lean_object* v_L_12_, lean_object* v_n_13_, lean_object* v_k_14_, lean_object* v_Ws_15_, lean_object* v_p_16_){
_start:
{
lean_object* v___x_17_; 
v___x_17_ = lp_TensorEngine_TensorEngine_DepthRay_truncBefore___redArg(v_k_14_, v_Ws_15_, v_p_16_);
return v___x_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_truncBefore___boxed(lean_object* v_L_18_, lean_object* v_n_19_, lean_object* v_k_20_, lean_object* v_Ws_21_, lean_object* v_p_22_){
_start:
{
lean_object* v_res_23_; 
v_res_23_ = lp_TensorEngine_TensorEngine_DepthRay_truncBefore(v_L_18_, v_n_19_, v_k_20_, v_Ws_21_, v_p_22_);
lean_dec(v_k_20_);
lean_dec(v_n_19_);
lean_dec(v_L_18_);
return v_res_23_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Integration(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_InfinitePi(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_CStarAlgebra_Matrix(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Constructions_BorelSpace_ContinuousLinearMap(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_OpBounds(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_StreamScale(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_HDepth_ForcedResponse(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Net(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Tail(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Suffix(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Independence_Integration(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Independence_InfinitePi(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Analysis_CStarAlgebra_Matrix(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_MeasureTheory_Constructions_BorelSpace_ContinuousLinearMap(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_OpBounds(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_StreamScale(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_HDepth_ForcedResponse(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Net(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Tail(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
