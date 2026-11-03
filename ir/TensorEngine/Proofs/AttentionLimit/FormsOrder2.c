// Lean compiler output
// Module: TensorEngine.Proofs.AttentionLimit.FormsOrder2
// Imports: public import Init public meta import Init public import Mathlib.Tactic.Cases public import TensorEngine.Proofs.AttentionLimit.ExecGen public import TensorEngine.Proofs.AttentionLimit.FormsOrder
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
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bB___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bB___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bB(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bB___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_FormsOrder2_0__TensorEngine_Programs_AttnNet_instFintypeTag_match__5_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_FormsOrder2_0__TensorEngine_Programs_AttnNet_instFintypeTag_match__5_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_FormsOrder2_0__TensorEngine_Programs_AttnNet_instFintypeTag_match__5_splitter___boxed(lean_object**);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_FormsOrder2_0__TensorEngine_Programs_AttnNet_attnPa_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_FormsOrder2_0__TensorEngine_Programs_AttnNet_attnPa_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_FormsOrder2_0__TensorEngine_Programs_AttnNet_attnPa_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bB___redArg(lean_object* v_t_1_){
_start:
{
lean_object* v___x_2_; lean_object* v___x_3_; lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_2_ = lean_unsigned_to_nat(16u);
v___x_3_ = lean_unsigned_to_nat(1u);
v___x_4_ = lean_nat_add(v_t_1_, v___x_3_);
v___x_5_ = lean_nat_mul(v___x_2_, v___x_4_);
lean_dec(v___x_4_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bB___redArg___boxed(lean_object* v_t_6_){
_start:
{
lean_object* v_res_7_; 
v_res_7_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_bB___redArg(v_t_6_);
lean_dec(v_t_6_);
return v_res_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bB(lean_object* v_T_8_, lean_object* v_t_9_){
_start:
{
lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; 
v___x_10_ = lean_unsigned_to_nat(16u);
v___x_11_ = lean_unsigned_to_nat(1u);
v___x_12_ = lean_nat_add(v_t_9_, v___x_11_);
v___x_13_ = lean_nat_mul(v___x_10_, v___x_12_);
lean_dec(v___x_12_);
return v___x_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_bB___boxed(lean_object* v_T_14_, lean_object* v_t_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_bB(v_T_14_, v_t_15_);
lean_dec(v_t_15_);
lean_dec(v_T_14_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_FormsOrder2_0__TensorEngine_Programs_AttnNet_instFintypeTag_match__5_splitter___redArg(lean_object* v_x_17_, lean_object* v_h__1_18_, lean_object* v_h__2_19_, lean_object* v_h__3_20_, lean_object* v_h__4_21_, lean_object* v_h__5_22_, lean_object* v_h__6_23_, lean_object* v_h__7_24_, lean_object* v_h__8_25_, lean_object* v_h__9_26_, lean_object* v_h__10_27_, lean_object* v_h__11_28_, lean_object* v_h__12_29_, lean_object* v_h__13_30_){
_start:
{
switch(lean_obj_tag(v_x_17_))
{
case 0:
{
lean_object* v_c_31_; lean_object* v___x_32_; 
lean_dec(v_h__13_30_);
lean_dec(v_h__12_29_);
lean_dec(v_h__11_28_);
lean_dec(v_h__10_27_);
lean_dec(v_h__9_26_);
lean_dec(v_h__8_25_);
lean_dec(v_h__7_24_);
lean_dec(v_h__6_23_);
lean_dec(v_h__5_22_);
lean_dec(v_h__4_21_);
lean_dec(v_h__3_20_);
lean_dec(v_h__2_19_);
v_c_31_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_c_31_);
lean_dec_ref_known(v_x_17_, 1);
v___x_32_ = lean_apply_1(v_h__1_18_, v_c_31_);
return v___x_32_;
}
case 1:
{
lean_object* v___x_33_; lean_object* v___x_34_; 
lean_dec(v_h__13_30_);
lean_dec(v_h__12_29_);
lean_dec(v_h__11_28_);
lean_dec(v_h__10_27_);
lean_dec(v_h__9_26_);
lean_dec(v_h__8_25_);
lean_dec(v_h__7_24_);
lean_dec(v_h__6_23_);
lean_dec(v_h__5_22_);
lean_dec(v_h__4_21_);
lean_dec(v_h__3_20_);
lean_dec(v_h__1_18_);
v___x_33_ = lean_box(0);
v___x_34_ = lean_apply_1(v_h__2_19_, v___x_33_);
return v___x_34_;
}
case 2:
{
lean_object* v_p_35_; lean_object* v_p_x27_36_; lean_object* v___x_37_; 
lean_dec(v_h__13_30_);
lean_dec(v_h__12_29_);
lean_dec(v_h__11_28_);
lean_dec(v_h__10_27_);
lean_dec(v_h__9_26_);
lean_dec(v_h__8_25_);
lean_dec(v_h__7_24_);
lean_dec(v_h__6_23_);
lean_dec(v_h__5_22_);
lean_dec(v_h__4_21_);
lean_dec(v_h__2_19_);
lean_dec(v_h__1_18_);
v_p_35_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_p_35_);
v_p_x27_36_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_p_x27_36_);
lean_dec_ref_known(v_x_17_, 2);
v___x_37_ = lean_apply_2(v_h__3_20_, v_p_35_, v_p_x27_36_);
return v___x_37_;
}
case 3:
{
lean_object* v_p_38_; lean_object* v___x_39_; 
lean_dec(v_h__13_30_);
lean_dec(v_h__12_29_);
lean_dec(v_h__11_28_);
lean_dec(v_h__10_27_);
lean_dec(v_h__9_26_);
lean_dec(v_h__8_25_);
lean_dec(v_h__7_24_);
lean_dec(v_h__6_23_);
lean_dec(v_h__5_22_);
lean_dec(v_h__3_20_);
lean_dec(v_h__2_19_);
lean_dec(v_h__1_18_);
v_p_38_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_p_38_);
lean_dec_ref_known(v_x_17_, 1);
v___x_39_ = lean_apply_1(v_h__4_21_, v_p_38_);
return v___x_39_;
}
case 4:
{
lean_object* v_p_40_; lean_object* v___x_41_; 
lean_dec(v_h__13_30_);
lean_dec(v_h__12_29_);
lean_dec(v_h__11_28_);
lean_dec(v_h__10_27_);
lean_dec(v_h__9_26_);
lean_dec(v_h__8_25_);
lean_dec(v_h__7_24_);
lean_dec(v_h__6_23_);
lean_dec(v_h__4_21_);
lean_dec(v_h__3_20_);
lean_dec(v_h__2_19_);
lean_dec(v_h__1_18_);
v_p_40_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_p_40_);
lean_dec_ref_known(v_x_17_, 1);
v___x_41_ = lean_apply_1(v_h__5_22_, v_p_40_);
return v___x_41_;
}
case 5:
{
lean_object* v_p_42_; lean_object* v___x_43_; 
lean_dec(v_h__13_30_);
lean_dec(v_h__12_29_);
lean_dec(v_h__11_28_);
lean_dec(v_h__10_27_);
lean_dec(v_h__9_26_);
lean_dec(v_h__8_25_);
lean_dec(v_h__7_24_);
lean_dec(v_h__5_22_);
lean_dec(v_h__4_21_);
lean_dec(v_h__3_20_);
lean_dec(v_h__2_19_);
lean_dec(v_h__1_18_);
v_p_42_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_p_42_);
lean_dec_ref_known(v_x_17_, 1);
v___x_43_ = lean_apply_1(v_h__6_23_, v_p_42_);
return v___x_43_;
}
case 6:
{
lean_object* v_t_44_; lean_object* v_p_45_; lean_object* v_q_46_; lean_object* v___x_47_; 
lean_dec(v_h__13_30_);
lean_dec(v_h__12_29_);
lean_dec(v_h__11_28_);
lean_dec(v_h__10_27_);
lean_dec(v_h__9_26_);
lean_dec(v_h__8_25_);
lean_dec(v_h__6_23_);
lean_dec(v_h__5_22_);
lean_dec(v_h__4_21_);
lean_dec(v_h__3_20_);
lean_dec(v_h__2_19_);
lean_dec(v_h__1_18_);
v_t_44_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_t_44_);
v_p_45_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_p_45_);
v_q_46_ = lean_ctor_get(v_x_17_, 2);
lean_inc(v_q_46_);
lean_dec_ref_known(v_x_17_, 3);
v___x_47_ = lean_apply_3(v_h__7_24_, v_t_44_, v_p_45_, v_q_46_);
return v___x_47_;
}
case 7:
{
lean_object* v_t_48_; lean_object* v_r_49_; lean_object* v_p_x27_50_; lean_object* v_p_51_; lean_object* v___x_52_; 
lean_dec(v_h__13_30_);
lean_dec(v_h__12_29_);
lean_dec(v_h__11_28_);
lean_dec(v_h__10_27_);
lean_dec(v_h__9_26_);
lean_dec(v_h__7_24_);
lean_dec(v_h__6_23_);
lean_dec(v_h__5_22_);
lean_dec(v_h__4_21_);
lean_dec(v_h__3_20_);
lean_dec(v_h__2_19_);
lean_dec(v_h__1_18_);
v_t_48_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_t_48_);
v_r_49_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_r_49_);
v_p_x27_50_ = lean_ctor_get(v_x_17_, 2);
lean_inc(v_p_x27_50_);
v_p_51_ = lean_ctor_get(v_x_17_, 3);
lean_inc(v_p_51_);
lean_dec_ref_known(v_x_17_, 4);
v___x_52_ = lean_apply_4(v_h__8_25_, v_t_48_, v_r_49_, v_p_x27_50_, v_p_51_);
return v___x_52_;
}
case 8:
{
lean_object* v_t_53_; lean_object* v_p_54_; lean_object* v___x_55_; 
lean_dec(v_h__13_30_);
lean_dec(v_h__12_29_);
lean_dec(v_h__11_28_);
lean_dec(v_h__10_27_);
lean_dec(v_h__8_25_);
lean_dec(v_h__7_24_);
lean_dec(v_h__6_23_);
lean_dec(v_h__5_22_);
lean_dec(v_h__4_21_);
lean_dec(v_h__3_20_);
lean_dec(v_h__2_19_);
lean_dec(v_h__1_18_);
v_t_53_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_t_53_);
v_p_54_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_p_54_);
lean_dec_ref_known(v_x_17_, 2);
v___x_55_ = lean_apply_2(v_h__9_26_, v_t_53_, v_p_54_);
return v___x_55_;
}
case 9:
{
lean_object* v_t_56_; lean_object* v_p_57_; lean_object* v___x_58_; 
lean_dec(v_h__13_30_);
lean_dec(v_h__12_29_);
lean_dec(v_h__11_28_);
lean_dec(v_h__9_26_);
lean_dec(v_h__8_25_);
lean_dec(v_h__7_24_);
lean_dec(v_h__6_23_);
lean_dec(v_h__5_22_);
lean_dec(v_h__4_21_);
lean_dec(v_h__3_20_);
lean_dec(v_h__2_19_);
lean_dec(v_h__1_18_);
v_t_56_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_t_56_);
v_p_57_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_p_57_);
lean_dec_ref_known(v_x_17_, 2);
v___x_58_ = lean_apply_2(v_h__10_27_, v_t_56_, v_p_57_);
return v___x_58_;
}
case 10:
{
lean_object* v_t_59_; lean_object* v_r_60_; lean_object* v_p_x27_61_; lean_object* v_p_62_; lean_object* v___x_63_; 
lean_dec(v_h__13_30_);
lean_dec(v_h__12_29_);
lean_dec(v_h__10_27_);
lean_dec(v_h__9_26_);
lean_dec(v_h__8_25_);
lean_dec(v_h__7_24_);
lean_dec(v_h__6_23_);
lean_dec(v_h__5_22_);
lean_dec(v_h__4_21_);
lean_dec(v_h__3_20_);
lean_dec(v_h__2_19_);
lean_dec(v_h__1_18_);
v_t_59_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_t_59_);
v_r_60_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_r_60_);
v_p_x27_61_ = lean_ctor_get(v_x_17_, 2);
lean_inc(v_p_x27_61_);
v_p_62_ = lean_ctor_get(v_x_17_, 3);
lean_inc(v_p_62_);
lean_dec_ref_known(v_x_17_, 4);
v___x_63_ = lean_apply_4(v_h__11_28_, v_t_59_, v_r_60_, v_p_x27_61_, v_p_62_);
return v___x_63_;
}
case 11:
{
lean_object* v_t_64_; lean_object* v_p_65_; lean_object* v___x_66_; 
lean_dec(v_h__13_30_);
lean_dec(v_h__11_28_);
lean_dec(v_h__10_27_);
lean_dec(v_h__9_26_);
lean_dec(v_h__8_25_);
lean_dec(v_h__7_24_);
lean_dec(v_h__6_23_);
lean_dec(v_h__5_22_);
lean_dec(v_h__4_21_);
lean_dec(v_h__3_20_);
lean_dec(v_h__2_19_);
lean_dec(v_h__1_18_);
v_t_64_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_t_64_);
v_p_65_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_p_65_);
lean_dec_ref_known(v_x_17_, 2);
v___x_66_ = lean_apply_2(v_h__12_29_, v_t_64_, v_p_65_);
return v___x_66_;
}
default: 
{
lean_object* v_t_67_; lean_object* v_p_68_; lean_object* v_q_69_; lean_object* v___x_70_; 
lean_dec(v_h__12_29_);
lean_dec(v_h__11_28_);
lean_dec(v_h__10_27_);
lean_dec(v_h__9_26_);
lean_dec(v_h__8_25_);
lean_dec(v_h__7_24_);
lean_dec(v_h__6_23_);
lean_dec(v_h__5_22_);
lean_dec(v_h__4_21_);
lean_dec(v_h__3_20_);
lean_dec(v_h__2_19_);
lean_dec(v_h__1_18_);
v_t_67_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_t_67_);
v_p_68_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_p_68_);
v_q_69_ = lean_ctor_get(v_x_17_, 2);
lean_inc(v_q_69_);
lean_dec_ref_known(v_x_17_, 3);
v___x_70_ = lean_apply_3(v_h__13_30_, v_t_67_, v_p_68_, v_q_69_);
return v___x_70_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_FormsOrder2_0__TensorEngine_Programs_AttnNet_instFintypeTag_match__5_splitter(lean_object* v_S_71_, lean_object* v_d_72_, lean_object* v_T_73_, lean_object* v_motive_74_, lean_object* v_x_75_, lean_object* v_h__1_76_, lean_object* v_h__2_77_, lean_object* v_h__3_78_, lean_object* v_h__4_79_, lean_object* v_h__5_80_, lean_object* v_h__6_81_, lean_object* v_h__7_82_, lean_object* v_h__8_83_, lean_object* v_h__9_84_, lean_object* v_h__10_85_, lean_object* v_h__11_86_, lean_object* v_h__12_87_, lean_object* v_h__13_88_){
_start:
{
switch(lean_obj_tag(v_x_75_))
{
case 0:
{
lean_object* v_c_89_; lean_object* v___x_90_; 
lean_dec(v_h__13_88_);
lean_dec(v_h__12_87_);
lean_dec(v_h__11_86_);
lean_dec(v_h__10_85_);
lean_dec(v_h__9_84_);
lean_dec(v_h__8_83_);
lean_dec(v_h__7_82_);
lean_dec(v_h__6_81_);
lean_dec(v_h__5_80_);
lean_dec(v_h__4_79_);
lean_dec(v_h__3_78_);
lean_dec(v_h__2_77_);
v_c_89_ = lean_ctor_get(v_x_75_, 0);
lean_inc(v_c_89_);
lean_dec_ref_known(v_x_75_, 1);
v___x_90_ = lean_apply_1(v_h__1_76_, v_c_89_);
return v___x_90_;
}
case 1:
{
lean_object* v___x_91_; lean_object* v___x_92_; 
lean_dec(v_h__13_88_);
lean_dec(v_h__12_87_);
lean_dec(v_h__11_86_);
lean_dec(v_h__10_85_);
lean_dec(v_h__9_84_);
lean_dec(v_h__8_83_);
lean_dec(v_h__7_82_);
lean_dec(v_h__6_81_);
lean_dec(v_h__5_80_);
lean_dec(v_h__4_79_);
lean_dec(v_h__3_78_);
lean_dec(v_h__1_76_);
v___x_91_ = lean_box(0);
v___x_92_ = lean_apply_1(v_h__2_77_, v___x_91_);
return v___x_92_;
}
case 2:
{
lean_object* v_p_93_; lean_object* v_p_x27_94_; lean_object* v___x_95_; 
lean_dec(v_h__13_88_);
lean_dec(v_h__12_87_);
lean_dec(v_h__11_86_);
lean_dec(v_h__10_85_);
lean_dec(v_h__9_84_);
lean_dec(v_h__8_83_);
lean_dec(v_h__7_82_);
lean_dec(v_h__6_81_);
lean_dec(v_h__5_80_);
lean_dec(v_h__4_79_);
lean_dec(v_h__2_77_);
lean_dec(v_h__1_76_);
v_p_93_ = lean_ctor_get(v_x_75_, 0);
lean_inc(v_p_93_);
v_p_x27_94_ = lean_ctor_get(v_x_75_, 1);
lean_inc(v_p_x27_94_);
lean_dec_ref_known(v_x_75_, 2);
v___x_95_ = lean_apply_2(v_h__3_78_, v_p_93_, v_p_x27_94_);
return v___x_95_;
}
case 3:
{
lean_object* v_p_96_; lean_object* v___x_97_; 
lean_dec(v_h__13_88_);
lean_dec(v_h__12_87_);
lean_dec(v_h__11_86_);
lean_dec(v_h__10_85_);
lean_dec(v_h__9_84_);
lean_dec(v_h__8_83_);
lean_dec(v_h__7_82_);
lean_dec(v_h__6_81_);
lean_dec(v_h__5_80_);
lean_dec(v_h__3_78_);
lean_dec(v_h__2_77_);
lean_dec(v_h__1_76_);
v_p_96_ = lean_ctor_get(v_x_75_, 0);
lean_inc(v_p_96_);
lean_dec_ref_known(v_x_75_, 1);
v___x_97_ = lean_apply_1(v_h__4_79_, v_p_96_);
return v___x_97_;
}
case 4:
{
lean_object* v_p_98_; lean_object* v___x_99_; 
lean_dec(v_h__13_88_);
lean_dec(v_h__12_87_);
lean_dec(v_h__11_86_);
lean_dec(v_h__10_85_);
lean_dec(v_h__9_84_);
lean_dec(v_h__8_83_);
lean_dec(v_h__7_82_);
lean_dec(v_h__6_81_);
lean_dec(v_h__4_79_);
lean_dec(v_h__3_78_);
lean_dec(v_h__2_77_);
lean_dec(v_h__1_76_);
v_p_98_ = lean_ctor_get(v_x_75_, 0);
lean_inc(v_p_98_);
lean_dec_ref_known(v_x_75_, 1);
v___x_99_ = lean_apply_1(v_h__5_80_, v_p_98_);
return v___x_99_;
}
case 5:
{
lean_object* v_p_100_; lean_object* v___x_101_; 
lean_dec(v_h__13_88_);
lean_dec(v_h__12_87_);
lean_dec(v_h__11_86_);
lean_dec(v_h__10_85_);
lean_dec(v_h__9_84_);
lean_dec(v_h__8_83_);
lean_dec(v_h__7_82_);
lean_dec(v_h__5_80_);
lean_dec(v_h__4_79_);
lean_dec(v_h__3_78_);
lean_dec(v_h__2_77_);
lean_dec(v_h__1_76_);
v_p_100_ = lean_ctor_get(v_x_75_, 0);
lean_inc(v_p_100_);
lean_dec_ref_known(v_x_75_, 1);
v___x_101_ = lean_apply_1(v_h__6_81_, v_p_100_);
return v___x_101_;
}
case 6:
{
lean_object* v_t_102_; lean_object* v_p_103_; lean_object* v_q_104_; lean_object* v___x_105_; 
lean_dec(v_h__13_88_);
lean_dec(v_h__12_87_);
lean_dec(v_h__11_86_);
lean_dec(v_h__10_85_);
lean_dec(v_h__9_84_);
lean_dec(v_h__8_83_);
lean_dec(v_h__6_81_);
lean_dec(v_h__5_80_);
lean_dec(v_h__4_79_);
lean_dec(v_h__3_78_);
lean_dec(v_h__2_77_);
lean_dec(v_h__1_76_);
v_t_102_ = lean_ctor_get(v_x_75_, 0);
lean_inc(v_t_102_);
v_p_103_ = lean_ctor_get(v_x_75_, 1);
lean_inc(v_p_103_);
v_q_104_ = lean_ctor_get(v_x_75_, 2);
lean_inc(v_q_104_);
lean_dec_ref_known(v_x_75_, 3);
v___x_105_ = lean_apply_3(v_h__7_82_, v_t_102_, v_p_103_, v_q_104_);
return v___x_105_;
}
case 7:
{
lean_object* v_t_106_; lean_object* v_r_107_; lean_object* v_p_x27_108_; lean_object* v_p_109_; lean_object* v___x_110_; 
lean_dec(v_h__13_88_);
lean_dec(v_h__12_87_);
lean_dec(v_h__11_86_);
lean_dec(v_h__10_85_);
lean_dec(v_h__9_84_);
lean_dec(v_h__7_82_);
lean_dec(v_h__6_81_);
lean_dec(v_h__5_80_);
lean_dec(v_h__4_79_);
lean_dec(v_h__3_78_);
lean_dec(v_h__2_77_);
lean_dec(v_h__1_76_);
v_t_106_ = lean_ctor_get(v_x_75_, 0);
lean_inc(v_t_106_);
v_r_107_ = lean_ctor_get(v_x_75_, 1);
lean_inc(v_r_107_);
v_p_x27_108_ = lean_ctor_get(v_x_75_, 2);
lean_inc(v_p_x27_108_);
v_p_109_ = lean_ctor_get(v_x_75_, 3);
lean_inc(v_p_109_);
lean_dec_ref_known(v_x_75_, 4);
v___x_110_ = lean_apply_4(v_h__8_83_, v_t_106_, v_r_107_, v_p_x27_108_, v_p_109_);
return v___x_110_;
}
case 8:
{
lean_object* v_t_111_; lean_object* v_p_112_; lean_object* v___x_113_; 
lean_dec(v_h__13_88_);
lean_dec(v_h__12_87_);
lean_dec(v_h__11_86_);
lean_dec(v_h__10_85_);
lean_dec(v_h__8_83_);
lean_dec(v_h__7_82_);
lean_dec(v_h__6_81_);
lean_dec(v_h__5_80_);
lean_dec(v_h__4_79_);
lean_dec(v_h__3_78_);
lean_dec(v_h__2_77_);
lean_dec(v_h__1_76_);
v_t_111_ = lean_ctor_get(v_x_75_, 0);
lean_inc(v_t_111_);
v_p_112_ = lean_ctor_get(v_x_75_, 1);
lean_inc(v_p_112_);
lean_dec_ref_known(v_x_75_, 2);
v___x_113_ = lean_apply_2(v_h__9_84_, v_t_111_, v_p_112_);
return v___x_113_;
}
case 9:
{
lean_object* v_t_114_; lean_object* v_p_115_; lean_object* v___x_116_; 
lean_dec(v_h__13_88_);
lean_dec(v_h__12_87_);
lean_dec(v_h__11_86_);
lean_dec(v_h__9_84_);
lean_dec(v_h__8_83_);
lean_dec(v_h__7_82_);
lean_dec(v_h__6_81_);
lean_dec(v_h__5_80_);
lean_dec(v_h__4_79_);
lean_dec(v_h__3_78_);
lean_dec(v_h__2_77_);
lean_dec(v_h__1_76_);
v_t_114_ = lean_ctor_get(v_x_75_, 0);
lean_inc(v_t_114_);
v_p_115_ = lean_ctor_get(v_x_75_, 1);
lean_inc(v_p_115_);
lean_dec_ref_known(v_x_75_, 2);
v___x_116_ = lean_apply_2(v_h__10_85_, v_t_114_, v_p_115_);
return v___x_116_;
}
case 10:
{
lean_object* v_t_117_; lean_object* v_r_118_; lean_object* v_p_x27_119_; lean_object* v_p_120_; lean_object* v___x_121_; 
lean_dec(v_h__13_88_);
lean_dec(v_h__12_87_);
lean_dec(v_h__10_85_);
lean_dec(v_h__9_84_);
lean_dec(v_h__8_83_);
lean_dec(v_h__7_82_);
lean_dec(v_h__6_81_);
lean_dec(v_h__5_80_);
lean_dec(v_h__4_79_);
lean_dec(v_h__3_78_);
lean_dec(v_h__2_77_);
lean_dec(v_h__1_76_);
v_t_117_ = lean_ctor_get(v_x_75_, 0);
lean_inc(v_t_117_);
v_r_118_ = lean_ctor_get(v_x_75_, 1);
lean_inc(v_r_118_);
v_p_x27_119_ = lean_ctor_get(v_x_75_, 2);
lean_inc(v_p_x27_119_);
v_p_120_ = lean_ctor_get(v_x_75_, 3);
lean_inc(v_p_120_);
lean_dec_ref_known(v_x_75_, 4);
v___x_121_ = lean_apply_4(v_h__11_86_, v_t_117_, v_r_118_, v_p_x27_119_, v_p_120_);
return v___x_121_;
}
case 11:
{
lean_object* v_t_122_; lean_object* v_p_123_; lean_object* v___x_124_; 
lean_dec(v_h__13_88_);
lean_dec(v_h__11_86_);
lean_dec(v_h__10_85_);
lean_dec(v_h__9_84_);
lean_dec(v_h__8_83_);
lean_dec(v_h__7_82_);
lean_dec(v_h__6_81_);
lean_dec(v_h__5_80_);
lean_dec(v_h__4_79_);
lean_dec(v_h__3_78_);
lean_dec(v_h__2_77_);
lean_dec(v_h__1_76_);
v_t_122_ = lean_ctor_get(v_x_75_, 0);
lean_inc(v_t_122_);
v_p_123_ = lean_ctor_get(v_x_75_, 1);
lean_inc(v_p_123_);
lean_dec_ref_known(v_x_75_, 2);
v___x_124_ = lean_apply_2(v_h__12_87_, v_t_122_, v_p_123_);
return v___x_124_;
}
default: 
{
lean_object* v_t_125_; lean_object* v_p_126_; lean_object* v_q_127_; lean_object* v___x_128_; 
lean_dec(v_h__12_87_);
lean_dec(v_h__11_86_);
lean_dec(v_h__10_85_);
lean_dec(v_h__9_84_);
lean_dec(v_h__8_83_);
lean_dec(v_h__7_82_);
lean_dec(v_h__6_81_);
lean_dec(v_h__5_80_);
lean_dec(v_h__4_79_);
lean_dec(v_h__3_78_);
lean_dec(v_h__2_77_);
lean_dec(v_h__1_76_);
v_t_125_ = lean_ctor_get(v_x_75_, 0);
lean_inc(v_t_125_);
v_p_126_ = lean_ctor_get(v_x_75_, 1);
lean_inc(v_p_126_);
v_q_127_ = lean_ctor_get(v_x_75_, 2);
lean_inc(v_q_127_);
lean_dec_ref_known(v_x_75_, 3);
v___x_128_ = lean_apply_3(v_h__13_88_, v_t_125_, v_p_126_, v_q_127_);
return v___x_128_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_FormsOrder2_0__TensorEngine_Programs_AttnNet_instFintypeTag_match__5_splitter___boxed(lean_object** _args){
lean_object* v_S_129_ = _args[0];
lean_object* v_d_130_ = _args[1];
lean_object* v_T_131_ = _args[2];
lean_object* v_motive_132_ = _args[3];
lean_object* v_x_133_ = _args[4];
lean_object* v_h__1_134_ = _args[5];
lean_object* v_h__2_135_ = _args[6];
lean_object* v_h__3_136_ = _args[7];
lean_object* v_h__4_137_ = _args[8];
lean_object* v_h__5_138_ = _args[9];
lean_object* v_h__6_139_ = _args[10];
lean_object* v_h__7_140_ = _args[11];
lean_object* v_h__8_141_ = _args[12];
lean_object* v_h__9_142_ = _args[13];
lean_object* v_h__10_143_ = _args[14];
lean_object* v_h__11_144_ = _args[15];
lean_object* v_h__12_145_ = _args[16];
lean_object* v_h__13_146_ = _args[17];
_start:
{
lean_object* v_res_147_; 
v_res_147_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_FormsOrder2_0__TensorEngine_Programs_AttnNet_instFintypeTag_match__5_splitter(v_S_129_, v_d_130_, v_T_131_, v_motive_132_, v_x_133_, v_h__1_134_, v_h__2_135_, v_h__3_136_, v_h__4_137_, v_h__5_138_, v_h__6_139_, v_h__7_140_, v_h__8_141_, v_h__9_142_, v_h__10_143_, v_h__11_144_, v_h__12_145_, v_h__13_146_);
lean_dec(v_T_131_);
lean_dec(v_d_130_);
lean_dec(v_S_129_);
return v_res_147_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_FormsOrder2_0__TensorEngine_Programs_AttnNet_attnPa_match__1_splitter___redArg(lean_object* v_x_148_, lean_object* v_x_149_, lean_object* v_h__1_150_, lean_object* v_h__2_151_, lean_object* v_h__3_152_, lean_object* v_h__4_153_, lean_object* v_h__5_154_, lean_object* v_h__6_155_, lean_object* v_h__7_156_){
_start:
{
switch(lean_obj_tag(v_x_148_))
{
case 2:
{
lean_object* v_p_157_; lean_object* v_p_x27_158_; lean_object* v___x_159_; 
lean_dec(v_h__7_156_);
lean_dec(v_h__6_155_);
lean_dec(v_h__5_154_);
lean_dec(v_h__4_153_);
lean_dec(v_h__3_152_);
lean_dec(v_h__2_151_);
v_p_157_ = lean_ctor_get(v_x_148_, 0);
lean_inc(v_p_157_);
v_p_x27_158_ = lean_ctor_get(v_x_148_, 1);
lean_inc(v_p_x27_158_);
lean_dec_ref_known(v_x_148_, 2);
v___x_159_ = lean_apply_3(v_h__1_150_, v_p_157_, v_p_x27_158_, v_x_149_);
return v___x_159_;
}
case 6:
{
lean_object* v_t_160_; lean_object* v_p_161_; lean_object* v_q_162_; lean_object* v___x_163_; 
lean_dec(v_h__7_156_);
lean_dec(v_h__6_155_);
lean_dec(v_h__5_154_);
lean_dec(v_h__4_153_);
lean_dec(v_h__3_152_);
lean_dec(v_h__1_150_);
v_t_160_ = lean_ctor_get(v_x_148_, 0);
lean_inc(v_t_160_);
v_p_161_ = lean_ctor_get(v_x_148_, 1);
lean_inc(v_p_161_);
v_q_162_ = lean_ctor_get(v_x_148_, 2);
lean_inc(v_q_162_);
lean_dec_ref_known(v_x_148_, 3);
v___x_163_ = lean_apply_4(v_h__2_151_, v_t_160_, v_p_161_, v_q_162_, v_x_149_);
return v___x_163_;
}
case 7:
{
lean_object* v_t_164_; lean_object* v_r_165_; lean_object* v_p_x27_166_; lean_object* v_p_167_; lean_object* v___x_168_; 
lean_dec(v_h__7_156_);
lean_dec(v_h__6_155_);
lean_dec(v_h__5_154_);
lean_dec(v_h__4_153_);
lean_dec(v_h__2_151_);
lean_dec(v_h__1_150_);
v_t_164_ = lean_ctor_get(v_x_148_, 0);
lean_inc(v_t_164_);
v_r_165_ = lean_ctor_get(v_x_148_, 1);
lean_inc(v_r_165_);
v_p_x27_166_ = lean_ctor_get(v_x_148_, 2);
lean_inc(v_p_x27_166_);
v_p_167_ = lean_ctor_get(v_x_148_, 3);
lean_inc(v_p_167_);
lean_dec_ref_known(v_x_148_, 4);
v___x_168_ = lean_apply_5(v_h__3_152_, v_t_164_, v_r_165_, v_p_x27_166_, v_p_167_, v_x_149_);
return v___x_168_;
}
case 9:
{
lean_object* v_t_169_; lean_object* v_p_170_; lean_object* v___x_171_; 
lean_dec(v_h__7_156_);
lean_dec(v_h__6_155_);
lean_dec(v_h__5_154_);
lean_dec(v_h__3_152_);
lean_dec(v_h__2_151_);
lean_dec(v_h__1_150_);
v_t_169_ = lean_ctor_get(v_x_148_, 0);
lean_inc(v_t_169_);
v_p_170_ = lean_ctor_get(v_x_148_, 1);
lean_inc(v_p_170_);
lean_dec_ref_known(v_x_148_, 2);
v___x_171_ = lean_apply_3(v_h__4_153_, v_t_169_, v_p_170_, v_x_149_);
return v___x_171_;
}
case 10:
{
lean_object* v_t_172_; lean_object* v_r_173_; lean_object* v_p_x27_174_; lean_object* v_p_175_; lean_object* v___x_176_; 
lean_dec(v_h__7_156_);
lean_dec(v_h__6_155_);
lean_dec(v_h__4_153_);
lean_dec(v_h__3_152_);
lean_dec(v_h__2_151_);
lean_dec(v_h__1_150_);
v_t_172_ = lean_ctor_get(v_x_148_, 0);
lean_inc(v_t_172_);
v_r_173_ = lean_ctor_get(v_x_148_, 1);
lean_inc(v_r_173_);
v_p_x27_174_ = lean_ctor_get(v_x_148_, 2);
lean_inc(v_p_x27_174_);
v_p_175_ = lean_ctor_get(v_x_148_, 3);
lean_inc(v_p_175_);
lean_dec_ref_known(v_x_148_, 4);
v___x_176_ = lean_apply_5(v_h__5_154_, v_t_172_, v_r_173_, v_p_x27_174_, v_p_175_, v_x_149_);
return v___x_176_;
}
case 12:
{
lean_object* v_t_177_; lean_object* v_p_178_; lean_object* v_q_179_; lean_object* v___x_180_; 
lean_dec(v_h__7_156_);
lean_dec(v_h__5_154_);
lean_dec(v_h__4_153_);
lean_dec(v_h__3_152_);
lean_dec(v_h__2_151_);
lean_dec(v_h__1_150_);
v_t_177_ = lean_ctor_get(v_x_148_, 0);
lean_inc(v_t_177_);
v_p_178_ = lean_ctor_get(v_x_148_, 1);
lean_inc(v_p_178_);
v_q_179_ = lean_ctor_get(v_x_148_, 2);
lean_inc(v_q_179_);
lean_dec_ref_known(v_x_148_, 3);
v___x_180_ = lean_apply_4(v_h__6_155_, v_t_177_, v_p_178_, v_q_179_, v_x_149_);
return v___x_180_;
}
default: 
{
lean_object* v___x_181_; 
lean_dec(v_h__6_155_);
lean_dec(v_h__5_154_);
lean_dec(v_h__4_153_);
lean_dec(v_h__3_152_);
lean_dec(v_h__2_151_);
lean_dec(v_h__1_150_);
v___x_181_ = lean_apply_8(v_h__7_156_, v_x_148_, v_x_149_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_181_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_FormsOrder2_0__TensorEngine_Programs_AttnNet_attnPa_match__1_splitter(lean_object* v_S_182_, lean_object* v_d_183_, lean_object* v_T_184_, lean_object* v_motive_185_, lean_object* v_x_186_, lean_object* v_x_187_, lean_object* v_h__1_188_, lean_object* v_h__2_189_, lean_object* v_h__3_190_, lean_object* v_h__4_191_, lean_object* v_h__5_192_, lean_object* v_h__6_193_, lean_object* v_h__7_194_){
_start:
{
switch(lean_obj_tag(v_x_186_))
{
case 2:
{
lean_object* v_p_195_; lean_object* v_p_x27_196_; lean_object* v___x_197_; 
lean_dec(v_h__7_194_);
lean_dec(v_h__6_193_);
lean_dec(v_h__5_192_);
lean_dec(v_h__4_191_);
lean_dec(v_h__3_190_);
lean_dec(v_h__2_189_);
v_p_195_ = lean_ctor_get(v_x_186_, 0);
lean_inc(v_p_195_);
v_p_x27_196_ = lean_ctor_get(v_x_186_, 1);
lean_inc(v_p_x27_196_);
lean_dec_ref_known(v_x_186_, 2);
v___x_197_ = lean_apply_3(v_h__1_188_, v_p_195_, v_p_x27_196_, v_x_187_);
return v___x_197_;
}
case 6:
{
lean_object* v_t_198_; lean_object* v_p_199_; lean_object* v_q_200_; lean_object* v___x_201_; 
lean_dec(v_h__7_194_);
lean_dec(v_h__6_193_);
lean_dec(v_h__5_192_);
lean_dec(v_h__4_191_);
lean_dec(v_h__3_190_);
lean_dec(v_h__1_188_);
v_t_198_ = lean_ctor_get(v_x_186_, 0);
lean_inc(v_t_198_);
v_p_199_ = lean_ctor_get(v_x_186_, 1);
lean_inc(v_p_199_);
v_q_200_ = lean_ctor_get(v_x_186_, 2);
lean_inc(v_q_200_);
lean_dec_ref_known(v_x_186_, 3);
v___x_201_ = lean_apply_4(v_h__2_189_, v_t_198_, v_p_199_, v_q_200_, v_x_187_);
return v___x_201_;
}
case 7:
{
lean_object* v_t_202_; lean_object* v_r_203_; lean_object* v_p_x27_204_; lean_object* v_p_205_; lean_object* v___x_206_; 
lean_dec(v_h__7_194_);
lean_dec(v_h__6_193_);
lean_dec(v_h__5_192_);
lean_dec(v_h__4_191_);
lean_dec(v_h__2_189_);
lean_dec(v_h__1_188_);
v_t_202_ = lean_ctor_get(v_x_186_, 0);
lean_inc(v_t_202_);
v_r_203_ = lean_ctor_get(v_x_186_, 1);
lean_inc(v_r_203_);
v_p_x27_204_ = lean_ctor_get(v_x_186_, 2);
lean_inc(v_p_x27_204_);
v_p_205_ = lean_ctor_get(v_x_186_, 3);
lean_inc(v_p_205_);
lean_dec_ref_known(v_x_186_, 4);
v___x_206_ = lean_apply_5(v_h__3_190_, v_t_202_, v_r_203_, v_p_x27_204_, v_p_205_, v_x_187_);
return v___x_206_;
}
case 9:
{
lean_object* v_t_207_; lean_object* v_p_208_; lean_object* v___x_209_; 
lean_dec(v_h__7_194_);
lean_dec(v_h__6_193_);
lean_dec(v_h__5_192_);
lean_dec(v_h__3_190_);
lean_dec(v_h__2_189_);
lean_dec(v_h__1_188_);
v_t_207_ = lean_ctor_get(v_x_186_, 0);
lean_inc(v_t_207_);
v_p_208_ = lean_ctor_get(v_x_186_, 1);
lean_inc(v_p_208_);
lean_dec_ref_known(v_x_186_, 2);
v___x_209_ = lean_apply_3(v_h__4_191_, v_t_207_, v_p_208_, v_x_187_);
return v___x_209_;
}
case 10:
{
lean_object* v_t_210_; lean_object* v_r_211_; lean_object* v_p_x27_212_; lean_object* v_p_213_; lean_object* v___x_214_; 
lean_dec(v_h__7_194_);
lean_dec(v_h__6_193_);
lean_dec(v_h__4_191_);
lean_dec(v_h__3_190_);
lean_dec(v_h__2_189_);
lean_dec(v_h__1_188_);
v_t_210_ = lean_ctor_get(v_x_186_, 0);
lean_inc(v_t_210_);
v_r_211_ = lean_ctor_get(v_x_186_, 1);
lean_inc(v_r_211_);
v_p_x27_212_ = lean_ctor_get(v_x_186_, 2);
lean_inc(v_p_x27_212_);
v_p_213_ = lean_ctor_get(v_x_186_, 3);
lean_inc(v_p_213_);
lean_dec_ref_known(v_x_186_, 4);
v___x_214_ = lean_apply_5(v_h__5_192_, v_t_210_, v_r_211_, v_p_x27_212_, v_p_213_, v_x_187_);
return v___x_214_;
}
case 12:
{
lean_object* v_t_215_; lean_object* v_p_216_; lean_object* v_q_217_; lean_object* v___x_218_; 
lean_dec(v_h__7_194_);
lean_dec(v_h__5_192_);
lean_dec(v_h__4_191_);
lean_dec(v_h__3_190_);
lean_dec(v_h__2_189_);
lean_dec(v_h__1_188_);
v_t_215_ = lean_ctor_get(v_x_186_, 0);
lean_inc(v_t_215_);
v_p_216_ = lean_ctor_get(v_x_186_, 1);
lean_inc(v_p_216_);
v_q_217_ = lean_ctor_get(v_x_186_, 2);
lean_inc(v_q_217_);
lean_dec_ref_known(v_x_186_, 3);
v___x_218_ = lean_apply_4(v_h__6_193_, v_t_215_, v_p_216_, v_q_217_, v_x_187_);
return v___x_218_;
}
default: 
{
lean_object* v___x_219_; 
lean_dec(v_h__6_193_);
lean_dec(v_h__5_192_);
lean_dec(v_h__4_191_);
lean_dec(v_h__3_190_);
lean_dec(v_h__2_189_);
lean_dec(v_h__1_188_);
v___x_219_ = lean_apply_8(v_h__7_194_, v_x_186_, v_x_187_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_219_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_FormsOrder2_0__TensorEngine_Programs_AttnNet_attnPa_match__1_splitter___boxed(lean_object* v_S_220_, lean_object* v_d_221_, lean_object* v_T_222_, lean_object* v_motive_223_, lean_object* v_x_224_, lean_object* v_x_225_, lean_object* v_h__1_226_, lean_object* v_h__2_227_, lean_object* v_h__3_228_, lean_object* v_h__4_229_, lean_object* v_h__5_230_, lean_object* v_h__6_231_, lean_object* v_h__7_232_){
_start:
{
lean_object* v_res_233_; 
v_res_233_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_FormsOrder2_0__TensorEngine_Programs_AttnNet_attnPa_match__1_splitter(v_S_220_, v_d_221_, v_T_222_, v_motive_223_, v_x_224_, v_x_225_, v_h__1_226_, v_h__2_227_, v_h__3_228_, v_h__4_229_, v_h__5_230_, v_h__6_231_, v_h__7_232_);
lean_dec(v_T_222_);
lean_dec(v_d_221_);
lean_dec(v_S_220_);
return v_res_233_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_Cases(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_ExecGen(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_FormsOrder(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_FormsOrder2(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Tactic_Cases(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_ExecGen(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_FormsOrder(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
