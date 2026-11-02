// Lean compiler output
// Module: TensorEngine.Proofs.AttentionHeads.Init
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.AttentionHeads.Exec2 public import TensorEngine.Proofs.AttentionLimit.Init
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
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wi(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_t0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_t0___boxed(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_Heads_wQh___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wQh___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wQh___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wQh(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wQh___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Init_0__TensorEngine_Programs_Heads_attnUse_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Init_0__TensorEngine_Programs_Heads_attnUse_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Init_0__TensorEngine_Programs_Heads_attnUse_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_t0(lean_object* v_T_1_){
_start:
{
lean_object* v___x_2_; 
v___x_2_ = lean_unsigned_to_nat(0u);
return v___x_2_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_t0___boxed(lean_object* v_T_3_){
_start:
{
lean_object* v_res_4_; 
v_res_4_ = lp_TensorEngine_TensorEngine_Programs_Heads_t0(v_T_3_);
lean_dec(v_T_3_);
return v_res_4_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_Heads_wQh___redArg___closed__0(void){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_5_ = lean_unsigned_to_nat(3u);
v___x_6_ = lean_unsigned_to_nat(0u);
v___x_7_ = lean_nat_mod(v___x_6_, v___x_5_);
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wQh___redArg(lean_object* v_H_8_, lean_object* v_hd_9_){
_start:
{
lean_object* v___x_10_; lean_object* v___x_11_; 
v___x_10_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_Heads_wQh___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_Heads_wQh___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_Heads_wQh___redArg___closed__0);
v___x_11_ = lp_TensorEngine_TensorEngine_Programs_Heads_wi(v_H_8_, v___x_10_, v_hd_9_);
return v___x_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wQh(lean_object* v_H_12_, lean_object* v_S_13_, lean_object* v_d_14_, lean_object* v_T_15_, lean_object* v_hd_16_){
_start:
{
lean_object* v___x_17_; 
v___x_17_ = lp_TensorEngine_TensorEngine_Programs_Heads_wQh___redArg(v_H_12_, v_hd_16_);
return v___x_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wQh___boxed(lean_object* v_H_18_, lean_object* v_S_19_, lean_object* v_d_20_, lean_object* v_T_21_, lean_object* v_hd_22_){
_start:
{
lean_object* v_res_23_; 
v_res_23_ = lp_TensorEngine_TensorEngine_Programs_Heads_wQh(v_H_18_, v_S_19_, v_d_20_, v_T_21_, v_hd_22_);
lean_dec(v_T_21_);
lean_dec(v_d_20_);
lean_dec(v_S_19_);
return v_res_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Init_0__TensorEngine_Programs_Heads_attnUse_match__1_splitter___redArg(lean_object* v_x_24_, lean_object* v_h__1_25_, lean_object* v_h__2_26_, lean_object* v_h__3_27_, lean_object* v_h__4_28_, lean_object* v_h__5_29_){
_start:
{
switch(lean_obj_tag(v_x_24_))
{
case 2:
{
lean_object* v_k_30_; lean_object* v_h_31_; lean_object* v_t_32_; lean_object* v_p_33_; lean_object* v___x_34_; 
lean_dec(v_h__5_29_);
lean_dec(v_h__4_28_);
lean_dec(v_h__3_27_);
lean_dec(v_h__2_26_);
v_k_30_ = lean_ctor_get(v_x_24_, 0);
lean_inc(v_k_30_);
v_h_31_ = lean_ctor_get(v_x_24_, 1);
lean_inc(v_h_31_);
v_t_32_ = lean_ctor_get(v_x_24_, 2);
lean_inc(v_t_32_);
v_p_33_ = lean_ctor_get(v_x_24_, 3);
lean_inc(v_p_33_);
lean_dec_ref_known(v_x_24_, 4);
v___x_34_ = lean_apply_4(v_h__1_25_, v_k_30_, v_h_31_, v_t_32_, v_p_33_);
return v___x_34_;
}
case 6:
{
lean_object* v_h_35_; lean_object* v_t_36_; lean_object* v_p_37_; lean_object* v___x_38_; 
lean_dec(v_h__5_29_);
lean_dec(v_h__4_28_);
lean_dec(v_h__3_27_);
lean_dec(v_h__1_25_);
v_h_35_ = lean_ctor_get(v_x_24_, 0);
lean_inc(v_h_35_);
v_t_36_ = lean_ctor_get(v_x_24_, 1);
lean_inc(v_t_36_);
v_p_37_ = lean_ctor_get(v_x_24_, 2);
lean_inc(v_p_37_);
lean_dec_ref_known(v_x_24_, 3);
v___x_38_ = lean_apply_3(v_h__2_26_, v_h_35_, v_t_36_, v_p_37_);
return v___x_38_;
}
case 9:
{
lean_object* v_h_39_; lean_object* v_t_40_; lean_object* v_p_41_; lean_object* v___x_42_; 
lean_dec(v_h__5_29_);
lean_dec(v_h__4_28_);
lean_dec(v_h__2_26_);
lean_dec(v_h__1_25_);
v_h_39_ = lean_ctor_get(v_x_24_, 0);
lean_inc(v_h_39_);
v_t_40_ = lean_ctor_get(v_x_24_, 1);
lean_inc(v_t_40_);
v_p_41_ = lean_ctor_get(v_x_24_, 2);
lean_inc(v_p_41_);
lean_dec_ref_known(v_x_24_, 3);
v___x_42_ = lean_apply_3(v_h__3_27_, v_h_39_, v_t_40_, v_p_41_);
return v___x_42_;
}
case 11:
{
lean_object* v_k_43_; lean_object* v_h_44_; lean_object* v_t_45_; lean_object* v_p_46_; lean_object* v___x_47_; 
lean_dec(v_h__5_29_);
lean_dec(v_h__3_27_);
lean_dec(v_h__2_26_);
lean_dec(v_h__1_25_);
v_k_43_ = lean_ctor_get(v_x_24_, 0);
lean_inc(v_k_43_);
v_h_44_ = lean_ctor_get(v_x_24_, 1);
lean_inc(v_h_44_);
v_t_45_ = lean_ctor_get(v_x_24_, 2);
lean_inc(v_t_45_);
v_p_46_ = lean_ctor_get(v_x_24_, 3);
lean_inc(v_p_46_);
lean_dec_ref_known(v_x_24_, 4);
v___x_47_ = lean_apply_4(v_h__4_28_, v_k_43_, v_h_44_, v_t_45_, v_p_46_);
return v___x_47_;
}
default: 
{
lean_object* v___x_48_; 
lean_dec(v_h__4_28_);
lean_dec(v_h__3_27_);
lean_dec(v_h__2_26_);
lean_dec(v_h__1_25_);
v___x_48_ = lean_apply_5(v_h__5_29_, v_x_24_, lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_48_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Init_0__TensorEngine_Programs_Heads_attnUse_match__1_splitter(lean_object* v_H_49_, lean_object* v_S_50_, lean_object* v_d_51_, lean_object* v_T_52_, lean_object* v_motive_53_, lean_object* v_x_54_, lean_object* v_h__1_55_, lean_object* v_h__2_56_, lean_object* v_h__3_57_, lean_object* v_h__4_58_, lean_object* v_h__5_59_){
_start:
{
switch(lean_obj_tag(v_x_54_))
{
case 2:
{
lean_object* v_k_60_; lean_object* v_h_61_; lean_object* v_t_62_; lean_object* v_p_63_; lean_object* v___x_64_; 
lean_dec(v_h__5_59_);
lean_dec(v_h__4_58_);
lean_dec(v_h__3_57_);
lean_dec(v_h__2_56_);
v_k_60_ = lean_ctor_get(v_x_54_, 0);
lean_inc(v_k_60_);
v_h_61_ = lean_ctor_get(v_x_54_, 1);
lean_inc(v_h_61_);
v_t_62_ = lean_ctor_get(v_x_54_, 2);
lean_inc(v_t_62_);
v_p_63_ = lean_ctor_get(v_x_54_, 3);
lean_inc(v_p_63_);
lean_dec_ref_known(v_x_54_, 4);
v___x_64_ = lean_apply_4(v_h__1_55_, v_k_60_, v_h_61_, v_t_62_, v_p_63_);
return v___x_64_;
}
case 6:
{
lean_object* v_h_65_; lean_object* v_t_66_; lean_object* v_p_67_; lean_object* v___x_68_; 
lean_dec(v_h__5_59_);
lean_dec(v_h__4_58_);
lean_dec(v_h__3_57_);
lean_dec(v_h__1_55_);
v_h_65_ = lean_ctor_get(v_x_54_, 0);
lean_inc(v_h_65_);
v_t_66_ = lean_ctor_get(v_x_54_, 1);
lean_inc(v_t_66_);
v_p_67_ = lean_ctor_get(v_x_54_, 2);
lean_inc(v_p_67_);
lean_dec_ref_known(v_x_54_, 3);
v___x_68_ = lean_apply_3(v_h__2_56_, v_h_65_, v_t_66_, v_p_67_);
return v___x_68_;
}
case 9:
{
lean_object* v_h_69_; lean_object* v_t_70_; lean_object* v_p_71_; lean_object* v___x_72_; 
lean_dec(v_h__5_59_);
lean_dec(v_h__4_58_);
lean_dec(v_h__2_56_);
lean_dec(v_h__1_55_);
v_h_69_ = lean_ctor_get(v_x_54_, 0);
lean_inc(v_h_69_);
v_t_70_ = lean_ctor_get(v_x_54_, 1);
lean_inc(v_t_70_);
v_p_71_ = lean_ctor_get(v_x_54_, 2);
lean_inc(v_p_71_);
lean_dec_ref_known(v_x_54_, 3);
v___x_72_ = lean_apply_3(v_h__3_57_, v_h_69_, v_t_70_, v_p_71_);
return v___x_72_;
}
case 11:
{
lean_object* v_k_73_; lean_object* v_h_74_; lean_object* v_t_75_; lean_object* v_p_76_; lean_object* v___x_77_; 
lean_dec(v_h__5_59_);
lean_dec(v_h__3_57_);
lean_dec(v_h__2_56_);
lean_dec(v_h__1_55_);
v_k_73_ = lean_ctor_get(v_x_54_, 0);
lean_inc(v_k_73_);
v_h_74_ = lean_ctor_get(v_x_54_, 1);
lean_inc(v_h_74_);
v_t_75_ = lean_ctor_get(v_x_54_, 2);
lean_inc(v_t_75_);
v_p_76_ = lean_ctor_get(v_x_54_, 3);
lean_inc(v_p_76_);
lean_dec_ref_known(v_x_54_, 4);
v___x_77_ = lean_apply_4(v_h__4_58_, v_k_73_, v_h_74_, v_t_75_, v_p_76_);
return v___x_77_;
}
default: 
{
lean_object* v___x_78_; 
lean_dec(v_h__4_58_);
lean_dec(v_h__3_57_);
lean_dec(v_h__2_56_);
lean_dec(v_h__1_55_);
v___x_78_ = lean_apply_5(v_h__5_59_, v_x_54_, lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_78_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Init_0__TensorEngine_Programs_Heads_attnUse_match__1_splitter___boxed(lean_object* v_H_79_, lean_object* v_S_80_, lean_object* v_d_81_, lean_object* v_T_82_, lean_object* v_motive_83_, lean_object* v_x_84_, lean_object* v_h__1_85_, lean_object* v_h__2_86_, lean_object* v_h__3_87_, lean_object* v_h__4_88_, lean_object* v_h__5_89_){
_start:
{
lean_object* v_res_90_; 
v_res_90_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Init_0__TensorEngine_Programs_Heads_attnUse_match__1_splitter(v_H_79_, v_S_80_, v_d_81_, v_T_82_, v_motive_83_, v_x_84_, v_h__1_85_, v_h__2_86_, v_h__3_87_, v_h__4_88_, v_h__5_89_);
lean_dec(v_T_82_);
lean_dec(v_d_81_);
lean_dec(v_S_80_);
lean_dec(v_H_79_);
return v_res_90_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Exec2(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Init(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Init(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Exec2(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
