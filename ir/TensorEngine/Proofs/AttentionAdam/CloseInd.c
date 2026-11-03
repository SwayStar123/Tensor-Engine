// Lean compiler output
// Module: TensorEngine.Proofs.AttentionAdam.CloseInd
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AttentionAdam.CloseRows public import TensorEngine.Proofs.Programs.Adam.OuterClose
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_CloseInd_0__TensorEngine_Programs_AttentionAdam_Prog_psiSlot_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_CloseInd_0__TensorEngine_Programs_AttentionAdam_Prog_psiSlot_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_CloseInd_0__TensorEngine_Programs_AttentionAdam_Prog_psiSlot_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_CloseInd_0__TensorEngine_Programs_AttentionAdam_Prog_psiSlot_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_x_2_, lean_object* v_x_3_, lean_object* v_h__1_4_, lean_object* v_h__2_5_, lean_object* v_h__3_6_, lean_object* v_h__4_7_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 4:
{
lean_object* v_t_8_; lean_object* v_p_9_; lean_object* v_q_10_; lean_object* v___x_11_; 
lean_dec(v_h__4_7_);
lean_dec(v_h__3_6_);
lean_dec(v_h__2_5_);
v_t_8_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_t_8_);
v_p_9_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_p_9_);
v_q_10_ = lean_ctor_get(v_x_1_, 2);
lean_inc(v_q_10_);
lean_dec_ref_known(v_x_1_, 3);
v___x_11_ = lean_apply_5(v_h__1_4_, v_t_8_, v_p_9_, v_q_10_, v_x_2_, v_x_3_);
return v___x_11_;
}
case 6:
{
lean_object* v_t_12_; lean_object* v_p_13_; lean_object* v___x_14_; 
lean_dec(v_h__4_7_);
lean_dec(v_h__3_6_);
lean_dec(v_h__1_4_);
v_t_12_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_t_12_);
v_p_13_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_p_13_);
lean_dec_ref_known(v_x_1_, 2);
v___x_14_ = lean_apply_4(v_h__2_5_, v_t_12_, v_p_13_, v_x_2_, v_x_3_);
return v___x_14_;
}
case 9:
{
lean_object* v_t_15_; lean_object* v_p_16_; lean_object* v_q_17_; lean_object* v___x_18_; 
lean_dec(v_h__4_7_);
lean_dec(v_h__2_5_);
lean_dec(v_h__1_4_);
v_t_15_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_t_15_);
v_p_16_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_p_16_);
v_q_17_ = lean_ctor_get(v_x_1_, 2);
lean_inc(v_q_17_);
lean_dec_ref_known(v_x_1_, 3);
v___x_18_ = lean_apply_5(v_h__3_6_, v_t_15_, v_p_16_, v_q_17_, v_x_2_, v_x_3_);
return v___x_18_;
}
default: 
{
lean_object* v___x_19_; 
lean_dec(v_h__3_6_);
lean_dec(v_h__2_5_);
lean_dec(v_h__1_4_);
v___x_19_ = lean_apply_6(v_h__4_7_, v_x_1_, v_x_2_, v_x_3_, lean_box(0), lean_box(0), lean_box(0));
return v___x_19_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_CloseInd_0__TensorEngine_Programs_AttentionAdam_Prog_psiSlot_match__1_splitter(lean_object* v_S_20_, lean_object* v_d_21_, lean_object* v_motive_22_, lean_object* v_x_23_, lean_object* v_x_24_, lean_object* v_x_25_, lean_object* v_h__1_26_, lean_object* v_h__2_27_, lean_object* v_h__3_28_, lean_object* v_h__4_29_){
_start:
{
switch(lean_obj_tag(v_x_23_))
{
case 4:
{
lean_object* v_t_30_; lean_object* v_p_31_; lean_object* v_q_32_; lean_object* v___x_33_; 
lean_dec(v_h__4_29_);
lean_dec(v_h__3_28_);
lean_dec(v_h__2_27_);
v_t_30_ = lean_ctor_get(v_x_23_, 0);
lean_inc(v_t_30_);
v_p_31_ = lean_ctor_get(v_x_23_, 1);
lean_inc(v_p_31_);
v_q_32_ = lean_ctor_get(v_x_23_, 2);
lean_inc(v_q_32_);
lean_dec_ref_known(v_x_23_, 3);
v___x_33_ = lean_apply_5(v_h__1_26_, v_t_30_, v_p_31_, v_q_32_, v_x_24_, v_x_25_);
return v___x_33_;
}
case 6:
{
lean_object* v_t_34_; lean_object* v_p_35_; lean_object* v___x_36_; 
lean_dec(v_h__4_29_);
lean_dec(v_h__3_28_);
lean_dec(v_h__1_26_);
v_t_34_ = lean_ctor_get(v_x_23_, 0);
lean_inc(v_t_34_);
v_p_35_ = lean_ctor_get(v_x_23_, 1);
lean_inc(v_p_35_);
lean_dec_ref_known(v_x_23_, 2);
v___x_36_ = lean_apply_4(v_h__2_27_, v_t_34_, v_p_35_, v_x_24_, v_x_25_);
return v___x_36_;
}
case 9:
{
lean_object* v_t_37_; lean_object* v_p_38_; lean_object* v_q_39_; lean_object* v___x_40_; 
lean_dec(v_h__4_29_);
lean_dec(v_h__2_27_);
lean_dec(v_h__1_26_);
v_t_37_ = lean_ctor_get(v_x_23_, 0);
lean_inc(v_t_37_);
v_p_38_ = lean_ctor_get(v_x_23_, 1);
lean_inc(v_p_38_);
v_q_39_ = lean_ctor_get(v_x_23_, 2);
lean_inc(v_q_39_);
lean_dec_ref_known(v_x_23_, 3);
v___x_40_ = lean_apply_5(v_h__3_28_, v_t_37_, v_p_38_, v_q_39_, v_x_24_, v_x_25_);
return v___x_40_;
}
default: 
{
lean_object* v___x_41_; 
lean_dec(v_h__3_28_);
lean_dec(v_h__2_27_);
lean_dec(v_h__1_26_);
v___x_41_ = lean_apply_6(v_h__4_29_, v_x_23_, v_x_24_, v_x_25_, lean_box(0), lean_box(0), lean_box(0));
return v___x_41_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_CloseInd_0__TensorEngine_Programs_AttentionAdam_Prog_psiSlot_match__1_splitter___boxed(lean_object* v_S_42_, lean_object* v_d_43_, lean_object* v_motive_44_, lean_object* v_x_45_, lean_object* v_x_46_, lean_object* v_x_47_, lean_object* v_h__1_48_, lean_object* v_h__2_49_, lean_object* v_h__3_50_, lean_object* v_h__4_51_){
_start:
{
lean_object* v_res_52_; 
v_res_52_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_CloseInd_0__TensorEngine_Programs_AttentionAdam_Prog_psiSlot_match__1_splitter(v_S_42_, v_d_43_, v_motive_44_, v_x_45_, v_x_46_, v_x_47_, v_h__1_48_, v_h__2_49_, v_h__3_50_, v_h__4_51_);
lean_dec(v_d_43_);
lean_dec(v_S_42_);
return v_res_52_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_CloseRows(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_OuterClose(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_CloseInd(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_CloseRows(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_OuterClose(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
