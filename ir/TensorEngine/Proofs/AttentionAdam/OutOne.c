// Lean compiler output
// Module: TensorEngine.Proofs.AttentionAdam.OutOne
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AttentionAdam.MomLim public import TensorEngine.Proofs.AttentionAdam.PivotVanish public import TensorEngine.Proofs.Programs.General.Algebra public import TensorEngine.Proofs.Programs.General.X.YLogistic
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
lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_rdK___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_rdK___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_rdK(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_rdK___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_OutOne_0__TensorEngine_Programs_AttentionAdam_Prog_psiSlot_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_OutOne_0__TensorEngine_Programs_AttentionAdam_Prog_psiSlot_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_OutOne_0__TensorEngine_Programs_AttentionAdam_Prog_psiSlot_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_rdK___redArg(lean_object* v_S_1_, lean_object* v_d_2_){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; 
v___x_3_ = lean_box(1);
v___x_4_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(v_S_1_, v_d_2_, v___x_3_);
return v___x_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_rdK___redArg___boxed(lean_object* v_S_5_, lean_object* v_d_6_){
_start:
{
lean_object* v_res_7_; 
v_res_7_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_rdK___redArg(v_S_5_, v_d_6_);
lean_dec(v_d_6_);
lean_dec(v_S_5_);
return v_res_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_rdK(lean_object* v_S_8_, lean_object* v_d_9_, lean_object* v_T_10_){
_start:
{
lean_object* v___x_11_; lean_object* v___x_12_; 
v___x_11_ = lean_box(1);
v___x_12_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_idx(v_S_8_, v_d_9_, v___x_11_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_rdK___boxed(lean_object* v_S_13_, lean_object* v_d_14_, lean_object* v_T_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_rdK(v_S_13_, v_d_14_, v_T_15_);
lean_dec(v_T_15_);
lean_dec(v_d_14_);
lean_dec(v_S_13_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_OutOne_0__TensorEngine_Programs_AttentionAdam_Prog_psiSlot_match__1_splitter___redArg(lean_object* v_x_17_, lean_object* v_x_18_, lean_object* v_x_19_, lean_object* v_h__1_20_, lean_object* v_h__2_21_, lean_object* v_h__3_22_, lean_object* v_h__4_23_){
_start:
{
switch(lean_obj_tag(v_x_17_))
{
case 4:
{
lean_object* v_t_24_; lean_object* v_p_25_; lean_object* v_q_26_; lean_object* v___x_27_; 
lean_dec(v_h__4_23_);
lean_dec(v_h__3_22_);
lean_dec(v_h__2_21_);
v_t_24_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_t_24_);
v_p_25_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_p_25_);
v_q_26_ = lean_ctor_get(v_x_17_, 2);
lean_inc(v_q_26_);
lean_dec_ref_known(v_x_17_, 3);
v___x_27_ = lean_apply_5(v_h__1_20_, v_t_24_, v_p_25_, v_q_26_, v_x_18_, v_x_19_);
return v___x_27_;
}
case 6:
{
lean_object* v_t_28_; lean_object* v_p_29_; lean_object* v___x_30_; 
lean_dec(v_h__4_23_);
lean_dec(v_h__3_22_);
lean_dec(v_h__1_20_);
v_t_28_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_t_28_);
v_p_29_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_p_29_);
lean_dec_ref_known(v_x_17_, 2);
v___x_30_ = lean_apply_4(v_h__2_21_, v_t_28_, v_p_29_, v_x_18_, v_x_19_);
return v___x_30_;
}
case 9:
{
lean_object* v_t_31_; lean_object* v_p_32_; lean_object* v_q_33_; lean_object* v___x_34_; 
lean_dec(v_h__4_23_);
lean_dec(v_h__2_21_);
lean_dec(v_h__1_20_);
v_t_31_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_t_31_);
v_p_32_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_p_32_);
v_q_33_ = lean_ctor_get(v_x_17_, 2);
lean_inc(v_q_33_);
lean_dec_ref_known(v_x_17_, 3);
v___x_34_ = lean_apply_5(v_h__3_22_, v_t_31_, v_p_32_, v_q_33_, v_x_18_, v_x_19_);
return v___x_34_;
}
default: 
{
lean_object* v___x_35_; 
lean_dec(v_h__3_22_);
lean_dec(v_h__2_21_);
lean_dec(v_h__1_20_);
v___x_35_ = lean_apply_6(v_h__4_23_, v_x_17_, v_x_18_, v_x_19_, lean_box(0), lean_box(0), lean_box(0));
return v___x_35_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_OutOne_0__TensorEngine_Programs_AttentionAdam_Prog_psiSlot_match__1_splitter(lean_object* v_S_36_, lean_object* v_d_37_, lean_object* v_motive_38_, lean_object* v_x_39_, lean_object* v_x_40_, lean_object* v_x_41_, lean_object* v_h__1_42_, lean_object* v_h__2_43_, lean_object* v_h__3_44_, lean_object* v_h__4_45_){
_start:
{
switch(lean_obj_tag(v_x_39_))
{
case 4:
{
lean_object* v_t_46_; lean_object* v_p_47_; lean_object* v_q_48_; lean_object* v___x_49_; 
lean_dec(v_h__4_45_);
lean_dec(v_h__3_44_);
lean_dec(v_h__2_43_);
v_t_46_ = lean_ctor_get(v_x_39_, 0);
lean_inc(v_t_46_);
v_p_47_ = lean_ctor_get(v_x_39_, 1);
lean_inc(v_p_47_);
v_q_48_ = lean_ctor_get(v_x_39_, 2);
lean_inc(v_q_48_);
lean_dec_ref_known(v_x_39_, 3);
v___x_49_ = lean_apply_5(v_h__1_42_, v_t_46_, v_p_47_, v_q_48_, v_x_40_, v_x_41_);
return v___x_49_;
}
case 6:
{
lean_object* v_t_50_; lean_object* v_p_51_; lean_object* v___x_52_; 
lean_dec(v_h__4_45_);
lean_dec(v_h__3_44_);
lean_dec(v_h__1_42_);
v_t_50_ = lean_ctor_get(v_x_39_, 0);
lean_inc(v_t_50_);
v_p_51_ = lean_ctor_get(v_x_39_, 1);
lean_inc(v_p_51_);
lean_dec_ref_known(v_x_39_, 2);
v___x_52_ = lean_apply_4(v_h__2_43_, v_t_50_, v_p_51_, v_x_40_, v_x_41_);
return v___x_52_;
}
case 9:
{
lean_object* v_t_53_; lean_object* v_p_54_; lean_object* v_q_55_; lean_object* v___x_56_; 
lean_dec(v_h__4_45_);
lean_dec(v_h__2_43_);
lean_dec(v_h__1_42_);
v_t_53_ = lean_ctor_get(v_x_39_, 0);
lean_inc(v_t_53_);
v_p_54_ = lean_ctor_get(v_x_39_, 1);
lean_inc(v_p_54_);
v_q_55_ = lean_ctor_get(v_x_39_, 2);
lean_inc(v_q_55_);
lean_dec_ref_known(v_x_39_, 3);
v___x_56_ = lean_apply_5(v_h__3_44_, v_t_53_, v_p_54_, v_q_55_, v_x_40_, v_x_41_);
return v___x_56_;
}
default: 
{
lean_object* v___x_57_; 
lean_dec(v_h__3_44_);
lean_dec(v_h__2_43_);
lean_dec(v_h__1_42_);
v___x_57_ = lean_apply_6(v_h__4_45_, v_x_39_, v_x_40_, v_x_41_, lean_box(0), lean_box(0), lean_box(0));
return v___x_57_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_OutOne_0__TensorEngine_Programs_AttentionAdam_Prog_psiSlot_match__1_splitter___boxed(lean_object* v_S_58_, lean_object* v_d_59_, lean_object* v_motive_60_, lean_object* v_x_61_, lean_object* v_x_62_, lean_object* v_x_63_, lean_object* v_h__1_64_, lean_object* v_h__2_65_, lean_object* v_h__3_66_, lean_object* v_h__4_67_){
_start:
{
lean_object* v_res_68_; 
v_res_68_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_OutOne_0__TensorEngine_Programs_AttentionAdam_Prog_psiSlot_match__1_splitter(v_S_58_, v_d_59_, v_motive_60_, v_x_61_, v_x_62_, v_x_63_, v_h__1_64_, v_h__2_65_, v_h__3_66_, v_h__4_67_);
lean_dec(v_d_59_);
lean_dec(v_S_58_);
return v_res_68_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_MomLim(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_PivotVanish(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Algebra(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_YLogistic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_OutOne(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_MomLim(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_PivotVanish(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Algebra(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_YLogistic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
