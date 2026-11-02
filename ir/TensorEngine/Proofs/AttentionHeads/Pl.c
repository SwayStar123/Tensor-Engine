// Lean compiler output
// Module: TensorEngine.Proofs.AttentionHeads.Pl
// Imports: public import Init public meta import Init public import Mathlib.Algebra.BigOperators.Ring.Finset public import Mathlib.Tactic.Cases public import TensorEngine.Proofs.AttentionHeads.Forms public import TensorEngine.Proofs.AttentionLimit.Softmax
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Pl_0__TensorEngine_Programs_Heads_attnPa_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Pl_0__TensorEngine_Programs_Heads_attnPa_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Pl_0__TensorEngine_Programs_Heads_attnPa_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Pl_0__TensorEngine_Programs_Heads_attnPa_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_x_2_, lean_object* v_h__1_3_, lean_object* v_h__2_4_, lean_object* v_h__3_5_, lean_object* v_h__4_6_, lean_object* v_h__5_7_, lean_object* v_h__6_8_, lean_object* v_h__7_9_, lean_object* v_h__8_10_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 3:
{
lean_object* v_t_11_; lean_object* v_r_12_; lean_object* v_p_x27_13_; lean_object* v_p_14_; lean_object* v___x_15_; 
lean_dec(v_h__8_10_);
lean_dec(v_h__7_9_);
lean_dec(v_h__6_8_);
lean_dec(v_h__5_7_);
lean_dec(v_h__4_6_);
lean_dec(v_h__3_5_);
lean_dec(v_h__2_4_);
v_t_11_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_t_11_);
v_r_12_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_r_12_);
v_p_x27_13_ = lean_ctor_get(v_x_1_, 2);
lean_inc(v_p_x27_13_);
v_p_14_ = lean_ctor_get(v_x_1_, 3);
lean_inc(v_p_14_);
lean_dec_ref_known(v_x_1_, 4);
v___x_15_ = lean_apply_5(v_h__1_3_, v_t_11_, v_r_12_, v_p_x27_13_, v_p_14_, v_x_2_);
return v___x_15_;
}
case 4:
{
lean_object* v_h_16_; lean_object* v_t_17_; lean_object* v_p_18_; lean_object* v_q_19_; lean_object* v___x_20_; 
lean_dec(v_h__8_10_);
lean_dec(v_h__7_9_);
lean_dec(v_h__6_8_);
lean_dec(v_h__5_7_);
lean_dec(v_h__4_6_);
lean_dec(v_h__3_5_);
lean_dec(v_h__1_3_);
v_h_16_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_h_16_);
v_t_17_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_t_17_);
v_p_18_ = lean_ctor_get(v_x_1_, 2);
lean_inc(v_p_18_);
v_q_19_ = lean_ctor_get(v_x_1_, 3);
lean_inc(v_q_19_);
lean_dec_ref_known(v_x_1_, 4);
v___x_20_ = lean_apply_5(v_h__2_4_, v_h_16_, v_t_17_, v_p_18_, v_q_19_, v_x_2_);
return v___x_20_;
}
case 5:
{
lean_object* v_h_21_; lean_object* v_t_22_; lean_object* v_r_23_; lean_object* v_p_x27_24_; lean_object* v_p_25_; lean_object* v___x_26_; 
lean_dec(v_h__8_10_);
lean_dec(v_h__7_9_);
lean_dec(v_h__6_8_);
lean_dec(v_h__5_7_);
lean_dec(v_h__4_6_);
lean_dec(v_h__2_4_);
lean_dec(v_h__1_3_);
v_h_21_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_h_21_);
v_t_22_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_t_22_);
v_r_23_ = lean_ctor_get(v_x_1_, 2);
lean_inc(v_r_23_);
v_p_x27_24_ = lean_ctor_get(v_x_1_, 3);
lean_inc(v_p_x27_24_);
v_p_25_ = lean_ctor_get(v_x_1_, 4);
lean_inc(v_p_25_);
lean_dec_ref_known(v_x_1_, 5);
v___x_26_ = lean_apply_6(v_h__3_5_, v_h_21_, v_t_22_, v_r_23_, v_p_x27_24_, v_p_25_, v_x_2_);
return v___x_26_;
}
case 7:
{
lean_object* v_t_27_; lean_object* v_p_28_; lean_object* v___x_29_; 
lean_dec(v_h__8_10_);
lean_dec(v_h__7_9_);
lean_dec(v_h__6_8_);
lean_dec(v_h__5_7_);
lean_dec(v_h__3_5_);
lean_dec(v_h__2_4_);
lean_dec(v_h__1_3_);
v_t_27_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_t_27_);
v_p_28_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_p_28_);
lean_dec_ref_known(v_x_1_, 2);
v___x_29_ = lean_apply_3(v_h__4_6_, v_t_27_, v_p_28_, v_x_2_);
return v___x_29_;
}
case 8:
{
lean_object* v_t_30_; lean_object* v_r_31_; lean_object* v_p_x27_32_; lean_object* v_p_33_; lean_object* v___x_34_; 
lean_dec(v_h__8_10_);
lean_dec(v_h__7_9_);
lean_dec(v_h__6_8_);
lean_dec(v_h__4_6_);
lean_dec(v_h__3_5_);
lean_dec(v_h__2_4_);
lean_dec(v_h__1_3_);
v_t_30_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_t_30_);
v_r_31_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_r_31_);
v_p_x27_32_ = lean_ctor_get(v_x_1_, 2);
lean_inc(v_p_x27_32_);
v_p_33_ = lean_ctor_get(v_x_1_, 3);
lean_inc(v_p_33_);
lean_dec_ref_known(v_x_1_, 4);
v___x_34_ = lean_apply_5(v_h__5_7_, v_t_30_, v_r_31_, v_p_x27_32_, v_p_33_, v_x_2_);
return v___x_34_;
}
case 10:
{
lean_object* v_h_35_; lean_object* v_t_36_; lean_object* v_p_37_; lean_object* v_q_38_; lean_object* v___x_39_; 
lean_dec(v_h__8_10_);
lean_dec(v_h__7_9_);
lean_dec(v_h__5_7_);
lean_dec(v_h__4_6_);
lean_dec(v_h__3_5_);
lean_dec(v_h__2_4_);
lean_dec(v_h__1_3_);
v_h_35_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_h_35_);
v_t_36_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_t_36_);
v_p_37_ = lean_ctor_get(v_x_1_, 2);
lean_inc(v_p_37_);
v_q_38_ = lean_ctor_get(v_x_1_, 3);
lean_inc(v_q_38_);
lean_dec_ref_known(v_x_1_, 4);
v___x_39_ = lean_apply_5(v_h__6_8_, v_h_35_, v_t_36_, v_p_37_, v_q_38_, v_x_2_);
return v___x_39_;
}
case 12:
{
lean_object* v_k_40_; lean_object* v_h_41_; lean_object* v_t_42_; lean_object* v_r_43_; lean_object* v_p_x27_44_; lean_object* v_p_45_; lean_object* v___x_46_; 
lean_dec(v_h__8_10_);
lean_dec(v_h__6_8_);
lean_dec(v_h__5_7_);
lean_dec(v_h__4_6_);
lean_dec(v_h__3_5_);
lean_dec(v_h__2_4_);
lean_dec(v_h__1_3_);
v_k_40_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_k_40_);
v_h_41_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_h_41_);
v_t_42_ = lean_ctor_get(v_x_1_, 2);
lean_inc(v_t_42_);
v_r_43_ = lean_ctor_get(v_x_1_, 3);
lean_inc(v_r_43_);
v_p_x27_44_ = lean_ctor_get(v_x_1_, 4);
lean_inc(v_p_x27_44_);
v_p_45_ = lean_ctor_get(v_x_1_, 5);
lean_inc(v_p_45_);
lean_dec_ref_known(v_x_1_, 6);
v___x_46_ = lean_apply_7(v_h__7_9_, v_k_40_, v_h_41_, v_t_42_, v_r_43_, v_p_x27_44_, v_p_45_, v_x_2_);
return v___x_46_;
}
default: 
{
lean_object* v___x_47_; 
lean_dec(v_h__7_9_);
lean_dec(v_h__6_8_);
lean_dec(v_h__5_7_);
lean_dec(v_h__4_6_);
lean_dec(v_h__3_5_);
lean_dec(v_h__2_4_);
lean_dec(v_h__1_3_);
v___x_47_ = lean_apply_9(v_h__8_10_, v_x_1_, v_x_2_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_47_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Pl_0__TensorEngine_Programs_Heads_attnPa_match__1_splitter(lean_object* v_H_48_, lean_object* v_S_49_, lean_object* v_d_50_, lean_object* v_T_51_, lean_object* v_motive_52_, lean_object* v_x_53_, lean_object* v_x_54_, lean_object* v_h__1_55_, lean_object* v_h__2_56_, lean_object* v_h__3_57_, lean_object* v_h__4_58_, lean_object* v_h__5_59_, lean_object* v_h__6_60_, lean_object* v_h__7_61_, lean_object* v_h__8_62_){
_start:
{
switch(lean_obj_tag(v_x_53_))
{
case 3:
{
lean_object* v_t_63_; lean_object* v_r_64_; lean_object* v_p_x27_65_; lean_object* v_p_66_; lean_object* v___x_67_; 
lean_dec(v_h__8_62_);
lean_dec(v_h__7_61_);
lean_dec(v_h__6_60_);
lean_dec(v_h__5_59_);
lean_dec(v_h__4_58_);
lean_dec(v_h__3_57_);
lean_dec(v_h__2_56_);
v_t_63_ = lean_ctor_get(v_x_53_, 0);
lean_inc(v_t_63_);
v_r_64_ = lean_ctor_get(v_x_53_, 1);
lean_inc(v_r_64_);
v_p_x27_65_ = lean_ctor_get(v_x_53_, 2);
lean_inc(v_p_x27_65_);
v_p_66_ = lean_ctor_get(v_x_53_, 3);
lean_inc(v_p_66_);
lean_dec_ref_known(v_x_53_, 4);
v___x_67_ = lean_apply_5(v_h__1_55_, v_t_63_, v_r_64_, v_p_x27_65_, v_p_66_, v_x_54_);
return v___x_67_;
}
case 4:
{
lean_object* v_h_68_; lean_object* v_t_69_; lean_object* v_p_70_; lean_object* v_q_71_; lean_object* v___x_72_; 
lean_dec(v_h__8_62_);
lean_dec(v_h__7_61_);
lean_dec(v_h__6_60_);
lean_dec(v_h__5_59_);
lean_dec(v_h__4_58_);
lean_dec(v_h__3_57_);
lean_dec(v_h__1_55_);
v_h_68_ = lean_ctor_get(v_x_53_, 0);
lean_inc(v_h_68_);
v_t_69_ = lean_ctor_get(v_x_53_, 1);
lean_inc(v_t_69_);
v_p_70_ = lean_ctor_get(v_x_53_, 2);
lean_inc(v_p_70_);
v_q_71_ = lean_ctor_get(v_x_53_, 3);
lean_inc(v_q_71_);
lean_dec_ref_known(v_x_53_, 4);
v___x_72_ = lean_apply_5(v_h__2_56_, v_h_68_, v_t_69_, v_p_70_, v_q_71_, v_x_54_);
return v___x_72_;
}
case 5:
{
lean_object* v_h_73_; lean_object* v_t_74_; lean_object* v_r_75_; lean_object* v_p_x27_76_; lean_object* v_p_77_; lean_object* v___x_78_; 
lean_dec(v_h__8_62_);
lean_dec(v_h__7_61_);
lean_dec(v_h__6_60_);
lean_dec(v_h__5_59_);
lean_dec(v_h__4_58_);
lean_dec(v_h__2_56_);
lean_dec(v_h__1_55_);
v_h_73_ = lean_ctor_get(v_x_53_, 0);
lean_inc(v_h_73_);
v_t_74_ = lean_ctor_get(v_x_53_, 1);
lean_inc(v_t_74_);
v_r_75_ = lean_ctor_get(v_x_53_, 2);
lean_inc(v_r_75_);
v_p_x27_76_ = lean_ctor_get(v_x_53_, 3);
lean_inc(v_p_x27_76_);
v_p_77_ = lean_ctor_get(v_x_53_, 4);
lean_inc(v_p_77_);
lean_dec_ref_known(v_x_53_, 5);
v___x_78_ = lean_apply_6(v_h__3_57_, v_h_73_, v_t_74_, v_r_75_, v_p_x27_76_, v_p_77_, v_x_54_);
return v___x_78_;
}
case 7:
{
lean_object* v_t_79_; lean_object* v_p_80_; lean_object* v___x_81_; 
lean_dec(v_h__8_62_);
lean_dec(v_h__7_61_);
lean_dec(v_h__6_60_);
lean_dec(v_h__5_59_);
lean_dec(v_h__3_57_);
lean_dec(v_h__2_56_);
lean_dec(v_h__1_55_);
v_t_79_ = lean_ctor_get(v_x_53_, 0);
lean_inc(v_t_79_);
v_p_80_ = lean_ctor_get(v_x_53_, 1);
lean_inc(v_p_80_);
lean_dec_ref_known(v_x_53_, 2);
v___x_81_ = lean_apply_3(v_h__4_58_, v_t_79_, v_p_80_, v_x_54_);
return v___x_81_;
}
case 8:
{
lean_object* v_t_82_; lean_object* v_r_83_; lean_object* v_p_x27_84_; lean_object* v_p_85_; lean_object* v___x_86_; 
lean_dec(v_h__8_62_);
lean_dec(v_h__7_61_);
lean_dec(v_h__6_60_);
lean_dec(v_h__4_58_);
lean_dec(v_h__3_57_);
lean_dec(v_h__2_56_);
lean_dec(v_h__1_55_);
v_t_82_ = lean_ctor_get(v_x_53_, 0);
lean_inc(v_t_82_);
v_r_83_ = lean_ctor_get(v_x_53_, 1);
lean_inc(v_r_83_);
v_p_x27_84_ = lean_ctor_get(v_x_53_, 2);
lean_inc(v_p_x27_84_);
v_p_85_ = lean_ctor_get(v_x_53_, 3);
lean_inc(v_p_85_);
lean_dec_ref_known(v_x_53_, 4);
v___x_86_ = lean_apply_5(v_h__5_59_, v_t_82_, v_r_83_, v_p_x27_84_, v_p_85_, v_x_54_);
return v___x_86_;
}
case 10:
{
lean_object* v_h_87_; lean_object* v_t_88_; lean_object* v_p_89_; lean_object* v_q_90_; lean_object* v___x_91_; 
lean_dec(v_h__8_62_);
lean_dec(v_h__7_61_);
lean_dec(v_h__5_59_);
lean_dec(v_h__4_58_);
lean_dec(v_h__3_57_);
lean_dec(v_h__2_56_);
lean_dec(v_h__1_55_);
v_h_87_ = lean_ctor_get(v_x_53_, 0);
lean_inc(v_h_87_);
v_t_88_ = lean_ctor_get(v_x_53_, 1);
lean_inc(v_t_88_);
v_p_89_ = lean_ctor_get(v_x_53_, 2);
lean_inc(v_p_89_);
v_q_90_ = lean_ctor_get(v_x_53_, 3);
lean_inc(v_q_90_);
lean_dec_ref_known(v_x_53_, 4);
v___x_91_ = lean_apply_5(v_h__6_60_, v_h_87_, v_t_88_, v_p_89_, v_q_90_, v_x_54_);
return v___x_91_;
}
case 12:
{
lean_object* v_k_92_; lean_object* v_h_93_; lean_object* v_t_94_; lean_object* v_r_95_; lean_object* v_p_x27_96_; lean_object* v_p_97_; lean_object* v___x_98_; 
lean_dec(v_h__8_62_);
lean_dec(v_h__6_60_);
lean_dec(v_h__5_59_);
lean_dec(v_h__4_58_);
lean_dec(v_h__3_57_);
lean_dec(v_h__2_56_);
lean_dec(v_h__1_55_);
v_k_92_ = lean_ctor_get(v_x_53_, 0);
lean_inc(v_k_92_);
v_h_93_ = lean_ctor_get(v_x_53_, 1);
lean_inc(v_h_93_);
v_t_94_ = lean_ctor_get(v_x_53_, 2);
lean_inc(v_t_94_);
v_r_95_ = lean_ctor_get(v_x_53_, 3);
lean_inc(v_r_95_);
v_p_x27_96_ = lean_ctor_get(v_x_53_, 4);
lean_inc(v_p_x27_96_);
v_p_97_ = lean_ctor_get(v_x_53_, 5);
lean_inc(v_p_97_);
lean_dec_ref_known(v_x_53_, 6);
v___x_98_ = lean_apply_7(v_h__7_61_, v_k_92_, v_h_93_, v_t_94_, v_r_95_, v_p_x27_96_, v_p_97_, v_x_54_);
return v___x_98_;
}
default: 
{
lean_object* v___x_99_; 
lean_dec(v_h__7_61_);
lean_dec(v_h__6_60_);
lean_dec(v_h__5_59_);
lean_dec(v_h__4_58_);
lean_dec(v_h__3_57_);
lean_dec(v_h__2_56_);
lean_dec(v_h__1_55_);
v___x_99_ = lean_apply_9(v_h__8_62_, v_x_53_, v_x_54_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_99_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Pl_0__TensorEngine_Programs_Heads_attnPa_match__1_splitter___boxed(lean_object* v_H_100_, lean_object* v_S_101_, lean_object* v_d_102_, lean_object* v_T_103_, lean_object* v_motive_104_, lean_object* v_x_105_, lean_object* v_x_106_, lean_object* v_h__1_107_, lean_object* v_h__2_108_, lean_object* v_h__3_109_, lean_object* v_h__4_110_, lean_object* v_h__5_111_, lean_object* v_h__6_112_, lean_object* v_h__7_113_, lean_object* v_h__8_114_){
_start:
{
lean_object* v_res_115_; 
v_res_115_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Pl_0__TensorEngine_Programs_Heads_attnPa_match__1_splitter(v_H_100_, v_S_101_, v_d_102_, v_T_103_, v_motive_104_, v_x_105_, v_x_106_, v_h__1_107_, v_h__2_108_, v_h__3_109_, v_h__4_110_, v_h__5_111_, v_h__6_112_, v_h__7_113_, v_h__8_114_);
lean_dec(v_T_103_);
lean_dec(v_d_102_);
lean_dec(v_S_101_);
lean_dec(v_H_100_);
return v_res_115_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_Cases(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Forms(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Softmax(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Pl(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_Cases(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Forms(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Softmax(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
