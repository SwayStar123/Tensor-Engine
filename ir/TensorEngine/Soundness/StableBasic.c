// Lean compiler output
// Module: TensorEngine.Soundness.StableBasic
// Imports: public import Init public meta import Init public import Mathlib.Analysis.InnerProductSpace.PiL2 public import TensorEngine.Proofs.Programs.Stability.Basic public import TensorEngine.Soundness.Grad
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_StableBasic_0__TensorEngine_Soundness_layer_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_StableBasic_0__TensorEngine_Soundness_layer_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_StableBasic_0__TensorEngine_Soundness_layer_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_StableBasic_0__TensorEngine_Soundness_layer_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_, lean_object* v_h__3_4_){
_start:
{
if (lean_obj_tag(v_x_1_) == 0)
{
lean_object* v_val_5_; lean_object* v___x_6_; 
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
v_val_5_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_val_5_);
lean_dec_ref_known(v_x_1_, 1);
v___x_6_ = lean_apply_1(v_h__1_2_, v_val_5_);
return v___x_6_;
}
else
{
lean_object* v_val_7_; 
lean_dec(v_h__1_2_);
v_val_7_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_val_7_);
lean_dec_ref_known(v_x_1_, 1);
if (lean_obj_tag(v_val_7_) == 0)
{
lean_object* v_val_8_; lean_object* v_snd_9_; lean_object* v_fst_10_; lean_object* v_fst_11_; lean_object* v_snd_12_; lean_object* v___x_13_; 
lean_dec(v_h__3_4_);
v_val_8_ = lean_ctor_get(v_val_7_, 0);
lean_inc(v_val_8_);
lean_dec_ref_known(v_val_7_, 1);
v_snd_9_ = lean_ctor_get(v_val_8_, 1);
lean_inc(v_snd_9_);
v_fst_10_ = lean_ctor_get(v_val_8_, 0);
lean_inc(v_fst_10_);
lean_dec(v_val_8_);
v_fst_11_ = lean_ctor_get(v_snd_9_, 0);
lean_inc(v_fst_11_);
v_snd_12_ = lean_ctor_get(v_snd_9_, 1);
lean_inc(v_snd_12_);
lean_dec(v_snd_9_);
v___x_13_ = lean_apply_3(v_h__2_3_, v_fst_10_, v_fst_11_, v_snd_12_);
return v___x_13_;
}
else
{
lean_object* v_val_14_; lean_object* v___x_15_; 
lean_dec(v_h__2_3_);
v_val_14_ = lean_ctor_get(v_val_7_, 0);
lean_inc(v_val_14_);
lean_dec_ref_known(v_val_7_, 1);
v___x_15_ = lean_apply_1(v_h__3_4_, v_val_14_);
return v___x_15_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_StableBasic_0__TensorEngine_Soundness_layer_match__1_splitter(lean_object* v_k_16_, lean_object* v_d_17_, lean_object* v_n_18_, lean_object* v_motive_19_, lean_object* v_x_20_, lean_object* v_h__1_21_, lean_object* v_h__2_22_, lean_object* v_h__3_23_){
_start:
{
if (lean_obj_tag(v_x_20_) == 0)
{
lean_object* v_val_24_; lean_object* v___x_25_; 
lean_dec(v_h__3_23_);
lean_dec(v_h__2_22_);
v_val_24_ = lean_ctor_get(v_x_20_, 0);
lean_inc(v_val_24_);
lean_dec_ref_known(v_x_20_, 1);
v___x_25_ = lean_apply_1(v_h__1_21_, v_val_24_);
return v___x_25_;
}
else
{
lean_object* v_val_26_; 
lean_dec(v_h__1_21_);
v_val_26_ = lean_ctor_get(v_x_20_, 0);
lean_inc(v_val_26_);
lean_dec_ref_known(v_x_20_, 1);
if (lean_obj_tag(v_val_26_) == 0)
{
lean_object* v_val_27_; lean_object* v_snd_28_; lean_object* v_fst_29_; lean_object* v_fst_30_; lean_object* v_snd_31_; lean_object* v___x_32_; 
lean_dec(v_h__3_23_);
v_val_27_ = lean_ctor_get(v_val_26_, 0);
lean_inc(v_val_27_);
lean_dec_ref_known(v_val_26_, 1);
v_snd_28_ = lean_ctor_get(v_val_27_, 1);
lean_inc(v_snd_28_);
v_fst_29_ = lean_ctor_get(v_val_27_, 0);
lean_inc(v_fst_29_);
lean_dec(v_val_27_);
v_fst_30_ = lean_ctor_get(v_snd_28_, 0);
lean_inc(v_fst_30_);
v_snd_31_ = lean_ctor_get(v_snd_28_, 1);
lean_inc(v_snd_31_);
lean_dec(v_snd_28_);
v___x_32_ = lean_apply_3(v_h__2_22_, v_fst_29_, v_fst_30_, v_snd_31_);
return v___x_32_;
}
else
{
lean_object* v_val_33_; lean_object* v___x_34_; 
lean_dec(v_h__2_22_);
v_val_33_ = lean_ctor_get(v_val_26_, 0);
lean_inc(v_val_33_);
lean_dec_ref_known(v_val_26_, 1);
v___x_34_ = lean_apply_1(v_h__3_23_, v_val_33_);
return v___x_34_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_StableBasic_0__TensorEngine_Soundness_layer_match__1_splitter___boxed(lean_object* v_k_35_, lean_object* v_d_36_, lean_object* v_n_37_, lean_object* v_motive_38_, lean_object* v_x_39_, lean_object* v_h__1_40_, lean_object* v_h__2_41_, lean_object* v_h__3_42_){
_start:
{
lean_object* v_res_43_; 
v_res_43_ = lp_TensorEngine___private_TensorEngine_Soundness_StableBasic_0__TensorEngine_Soundness_layer_match__1_splitter(v_k_35_, v_d_36_, v_n_37_, v_motive_38_, v_x_39_, v_h__1_40_, v_h__2_41_, v_h__3_42_);
lean_dec(v_n_37_);
lean_dec(v_d_36_);
lean_dec(v_k_35_);
return v_res_43_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_InnerProductSpace_PiL2(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_Grad(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_StableBasic(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_InnerProductSpace_PiL2(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_Grad(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
