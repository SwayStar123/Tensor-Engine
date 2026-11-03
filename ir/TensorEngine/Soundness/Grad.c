// Lean compiler output
// Module: TensorEngine.Soundness.Grad
// Imports: public import Init public meta import Init public import Mathlib.Analysis.SpecialFunctions.Pow.Real public import Mathlib.Basic.Real.Sign public import TensorEngine.Proofs.Programs.Training.Adam public import TensorEngine.Soundness.GradBasic public import TensorEngine.Soundness.Vec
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Grad_0__TensorEngine_Soundness_Setup_probeAt_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Grad_0__TensorEngine_Soundness_Setup_probeAt_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Grad_0__TensorEngine_Soundness_Setup_probeAt_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Grad_0__TensorEngine_Soundness_Setup_probeAt_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_, lean_object* v_h__3_4_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 0:
{
lean_object* v_t_5_; lean_object* v___x_6_; 
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
v_t_5_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_t_5_);
lean_dec_ref_known(v_x_1_, 1);
v___x_6_ = lean_apply_1(v_h__1_2_, v_t_5_);
return v___x_6_;
}
case 1:
{
lean_object* v_t_7_; lean_object* v___x_8_; 
lean_dec(v_h__3_4_);
lean_dec(v_h__1_2_);
v_t_7_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_t_7_);
lean_dec_ref_known(v_x_1_, 1);
v___x_8_ = lean_apply_1(v_h__2_3_, v_t_7_);
return v___x_8_;
}
default: 
{
lean_object* v_l_9_; lean_object* v___x_10_; 
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v_l_9_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_l_9_);
lean_dec_ref_known(v_x_1_, 1);
v___x_10_ = lean_apply_1(v_h__3_4_, v_l_9_);
return v___x_10_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Grad_0__TensorEngine_Soundness_Setup_probeAt_match__1_splitter(lean_object* v_k_11_, lean_object* v_motive_12_, lean_object* v_x_13_, lean_object* v_h__1_14_, lean_object* v_h__2_15_, lean_object* v_h__3_16_){
_start:
{
switch(lean_obj_tag(v_x_13_))
{
case 0:
{
lean_object* v_t_17_; lean_object* v___x_18_; 
lean_dec(v_h__3_16_);
lean_dec(v_h__2_15_);
v_t_17_ = lean_ctor_get(v_x_13_, 0);
lean_inc(v_t_17_);
lean_dec_ref_known(v_x_13_, 1);
v___x_18_ = lean_apply_1(v_h__1_14_, v_t_17_);
return v___x_18_;
}
case 1:
{
lean_object* v_t_19_; lean_object* v___x_20_; 
lean_dec(v_h__3_16_);
lean_dec(v_h__1_14_);
v_t_19_ = lean_ctor_get(v_x_13_, 0);
lean_inc(v_t_19_);
lean_dec_ref_known(v_x_13_, 1);
v___x_20_ = lean_apply_1(v_h__2_15_, v_t_19_);
return v___x_20_;
}
default: 
{
lean_object* v_l_21_; lean_object* v___x_22_; 
lean_dec(v_h__2_15_);
lean_dec(v_h__1_14_);
v_l_21_ = lean_ctor_get(v_x_13_, 0);
lean_inc(v_l_21_);
lean_dec_ref_known(v_x_13_, 1);
v___x_22_ = lean_apply_1(v_h__3_16_, v_l_21_);
return v___x_22_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Grad_0__TensorEngine_Soundness_Setup_probeAt_match__1_splitter___boxed(lean_object* v_k_23_, lean_object* v_motive_24_, lean_object* v_x_25_, lean_object* v_h__1_26_, lean_object* v_h__2_27_, lean_object* v_h__3_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine___private_TensorEngine_Soundness_Grad_0__TensorEngine_Soundness_Setup_probeAt_match__1_splitter(v_k_23_, v_motive_24_, v_x_25_, v_h__1_26_, v_h__2_27_, v_h__3_28_);
lean_dec(v_k_23_);
return v_res_29_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_SpecialFunctions_Pow_Real(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Basic_Real_Sign(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_Adam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_GradBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_Vec(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_Grad(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Basic_Real_Sign(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_Adam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_GradBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_Vec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
