// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Resample
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.OpsReal public import TensorEngine.Proofs.Programs.GS public import TensorEngine.Proofs.Programs.Plumbing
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
lean_object* lp_TensorEngine_TensorEngine_Programs_inp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_xin___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_xin___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_xin(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_xin___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_xin___redArg(lean_object* v_00_u03c3_1_, lean_object* v_00_u03c6_2_, lean_object* v_k_3_, lean_object* v_G_4_, lean_object* v_a_5_, lean_object* v_j_6_){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; 
v___x_7_ = lean_apply_1(v_G_4_, v_j_6_);
v___x_8_ = lp_TensorEngine_TensorEngine_Programs_inp(v_00_u03c3_1_, v_00_u03c6_2_, v_k_3_, v_a_5_, v___x_7_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_xin___redArg___boxed(lean_object* v_00_u03c3_9_, lean_object* v_00_u03c6_10_, lean_object* v_k_11_, lean_object* v_G_12_, lean_object* v_a_13_, lean_object* v_j_14_){
_start:
{
lean_object* v_res_15_; 
v_res_15_ = lp_TensorEngine_TensorEngine_Programs_xin___redArg(v_00_u03c3_9_, v_00_u03c6_10_, v_k_11_, v_G_12_, v_a_13_, v_j_14_);
lean_dec(v_k_11_);
return v_res_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_xin(lean_object* v_00_u03c3_16_, lean_object* v_00_u03c6_17_, lean_object* v_n_18_, lean_object* v_k_19_, lean_object* v_G_20_, lean_object* v_a_21_, lean_object* v_j_22_){
_start:
{
lean_object* v___x_23_; 
v___x_23_ = lp_TensorEngine_TensorEngine_Programs_xin___redArg(v_00_u03c3_16_, v_00_u03c6_17_, v_k_19_, v_G_20_, v_a_21_, v_j_22_);
return v___x_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_xin___boxed(lean_object* v_00_u03c3_24_, lean_object* v_00_u03c6_25_, lean_object* v_n_26_, lean_object* v_k_27_, lean_object* v_G_28_, lean_object* v_a_29_, lean_object* v_j_30_){
_start:
{
lean_object* v_res_31_; 
v_res_31_ = lp_TensorEngine_TensorEngine_Programs_xin(v_00_u03c3_24_, v_00_u03c6_25_, v_n_26_, v_k_27_, v_G_28_, v_a_29_, v_j_30_);
lean_dec(v_k_27_);
lean_dec(v_n_26_);
return v_res_31_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_OpsReal(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_GS(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Plumbing(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Resample(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_OpsReal(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_GS(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Plumbing(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
