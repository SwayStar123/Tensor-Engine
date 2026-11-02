// Lean compiler output
// Module: TensorEngine.Proofs.AttentionHeads.Order
// Imports: public import Init public meta import Init public import Mathlib.Algebra.BigOperators.Ring.Finset public import Mathlib.Tactic.Cases public import TensorEngine.Proofs.AttentionHeads.Forms public import TensorEngine.Proofs.AttentionLimit.ExecGen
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_bB___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_bB___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_bB(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_bB___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Order_0__TensorEngine_Programs_Heads_instFintypeTag_match__5_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Order_0__TensorEngine_Programs_Heads_instFintypeTag_match__5_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Order_0__TensorEngine_Programs_Heads_instFintypeTag_match__5_splitter___boxed(lean_object**);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Order_0__TensorEngine_Programs_Heads_attnPa_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Order_0__TensorEngine_Programs_Heads_attnPa_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Order_0__TensorEngine_Programs_Heads_attnPa_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_bB___redArg(lean_object* v_t_1_){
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_bB___redArg___boxed(lean_object* v_t_6_){
_start:
{
lean_object* v_res_7_; 
v_res_7_ = lp_TensorEngine_TensorEngine_Programs_Heads_bB___redArg(v_t_6_);
lean_dec(v_t_6_);
return v_res_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_bB(lean_object* v_T_8_, lean_object* v_t_9_){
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_bB___boxed(lean_object* v_T_14_, lean_object* v_t_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Programs_Heads_bB(v_T_14_, v_t_15_);
lean_dec(v_t_15_);
lean_dec(v_T_14_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Order_0__TensorEngine_Programs_Heads_instFintypeTag_match__5_splitter___redArg(lean_object* v_x_17_, lean_object* v_h__1_18_, lean_object* v_h__2_19_, lean_object* v_h__3_20_, lean_object* v_h__4_21_, lean_object* v_h__5_22_, lean_object* v_h__6_23_, lean_object* v_h__7_24_, lean_object* v_h__8_25_, lean_object* v_h__9_26_, lean_object* v_h__10_27_, lean_object* v_h__11_28_, lean_object* v_h__12_29_, lean_object* v_h__13_30_){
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
lean_object* v_k_35_; lean_object* v_h_36_; lean_object* v_t_37_; lean_object* v_p_38_; lean_object* v___x_39_; 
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
v_k_35_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_k_35_);
v_h_36_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_h_36_);
v_t_37_ = lean_ctor_get(v_x_17_, 2);
lean_inc(v_t_37_);
v_p_38_ = lean_ctor_get(v_x_17_, 3);
lean_inc(v_p_38_);
lean_dec_ref_known(v_x_17_, 4);
v___x_39_ = lean_apply_4(v_h__3_20_, v_k_35_, v_h_36_, v_t_37_, v_p_38_);
return v___x_39_;
}
case 3:
{
lean_object* v_t_40_; lean_object* v_r_41_; lean_object* v_p_x27_42_; lean_object* v_p_43_; lean_object* v___x_44_; 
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
v_t_40_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_t_40_);
v_r_41_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_r_41_);
v_p_x27_42_ = lean_ctor_get(v_x_17_, 2);
lean_inc(v_p_x27_42_);
v_p_43_ = lean_ctor_get(v_x_17_, 3);
lean_inc(v_p_43_);
lean_dec_ref_known(v_x_17_, 4);
v___x_44_ = lean_apply_4(v_h__4_21_, v_t_40_, v_r_41_, v_p_x27_42_, v_p_43_);
return v___x_44_;
}
case 4:
{
lean_object* v_h_45_; lean_object* v_t_46_; lean_object* v_p_47_; lean_object* v_q_48_; lean_object* v___x_49_; 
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
v_h_45_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_h_45_);
v_t_46_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_t_46_);
v_p_47_ = lean_ctor_get(v_x_17_, 2);
lean_inc(v_p_47_);
v_q_48_ = lean_ctor_get(v_x_17_, 3);
lean_inc(v_q_48_);
lean_dec_ref_known(v_x_17_, 4);
v___x_49_ = lean_apply_4(v_h__5_22_, v_h_45_, v_t_46_, v_p_47_, v_q_48_);
return v___x_49_;
}
case 5:
{
lean_object* v_h_50_; lean_object* v_t_51_; lean_object* v_r_52_; lean_object* v_p_x27_53_; lean_object* v_p_54_; lean_object* v___x_55_; 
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
v_h_50_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_h_50_);
v_t_51_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_t_51_);
v_r_52_ = lean_ctor_get(v_x_17_, 2);
lean_inc(v_r_52_);
v_p_x27_53_ = lean_ctor_get(v_x_17_, 3);
lean_inc(v_p_x27_53_);
v_p_54_ = lean_ctor_get(v_x_17_, 4);
lean_inc(v_p_54_);
lean_dec_ref_known(v_x_17_, 5);
v___x_55_ = lean_apply_5(v_h__6_23_, v_h_50_, v_t_51_, v_r_52_, v_p_x27_53_, v_p_54_);
return v___x_55_;
}
case 6:
{
lean_object* v_h_56_; lean_object* v_t_57_; lean_object* v_p_58_; lean_object* v___x_59_; 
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
v_h_56_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_h_56_);
v_t_57_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_t_57_);
v_p_58_ = lean_ctor_get(v_x_17_, 2);
lean_inc(v_p_58_);
lean_dec_ref_known(v_x_17_, 3);
v___x_59_ = lean_apply_3(v_h__7_24_, v_h_56_, v_t_57_, v_p_58_);
return v___x_59_;
}
case 7:
{
lean_object* v_t_60_; lean_object* v_p_61_; lean_object* v___x_62_; 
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
v_t_60_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_t_60_);
v_p_61_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_p_61_);
lean_dec_ref_known(v_x_17_, 2);
v___x_62_ = lean_apply_2(v_h__8_25_, v_t_60_, v_p_61_);
return v___x_62_;
}
case 8:
{
lean_object* v_t_63_; lean_object* v_r_64_; lean_object* v_p_x27_65_; lean_object* v_p_66_; lean_object* v___x_67_; 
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
v_t_63_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_t_63_);
v_r_64_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_r_64_);
v_p_x27_65_ = lean_ctor_get(v_x_17_, 2);
lean_inc(v_p_x27_65_);
v_p_66_ = lean_ctor_get(v_x_17_, 3);
lean_inc(v_p_66_);
lean_dec_ref_known(v_x_17_, 4);
v___x_67_ = lean_apply_4(v_h__9_26_, v_t_63_, v_r_64_, v_p_x27_65_, v_p_66_);
return v___x_67_;
}
case 9:
{
lean_object* v_h_68_; lean_object* v_t_69_; lean_object* v_p_70_; lean_object* v___x_71_; 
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
v_h_68_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_h_68_);
v_t_69_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_t_69_);
v_p_70_ = lean_ctor_get(v_x_17_, 2);
lean_inc(v_p_70_);
lean_dec_ref_known(v_x_17_, 3);
v___x_71_ = lean_apply_3(v_h__10_27_, v_h_68_, v_t_69_, v_p_70_);
return v___x_71_;
}
case 10:
{
lean_object* v_h_72_; lean_object* v_t_73_; lean_object* v_p_74_; lean_object* v_q_75_; lean_object* v___x_76_; 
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
v_h_72_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_h_72_);
v_t_73_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_t_73_);
v_p_74_ = lean_ctor_get(v_x_17_, 2);
lean_inc(v_p_74_);
v_q_75_ = lean_ctor_get(v_x_17_, 3);
lean_inc(v_q_75_);
lean_dec_ref_known(v_x_17_, 4);
v___x_76_ = lean_apply_4(v_h__11_28_, v_h_72_, v_t_73_, v_p_74_, v_q_75_);
return v___x_76_;
}
case 11:
{
lean_object* v_k_77_; lean_object* v_h_78_; lean_object* v_t_79_; lean_object* v_p_80_; lean_object* v___x_81_; 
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
v_k_77_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_k_77_);
v_h_78_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_h_78_);
v_t_79_ = lean_ctor_get(v_x_17_, 2);
lean_inc(v_t_79_);
v_p_80_ = lean_ctor_get(v_x_17_, 3);
lean_inc(v_p_80_);
lean_dec_ref_known(v_x_17_, 4);
v___x_81_ = lean_apply_4(v_h__12_29_, v_k_77_, v_h_78_, v_t_79_, v_p_80_);
return v___x_81_;
}
default: 
{
lean_object* v_k_82_; lean_object* v_h_83_; lean_object* v_t_84_; lean_object* v_r_85_; lean_object* v_p_x27_86_; lean_object* v_p_87_; lean_object* v___x_88_; 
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
v_k_82_ = lean_ctor_get(v_x_17_, 0);
lean_inc(v_k_82_);
v_h_83_ = lean_ctor_get(v_x_17_, 1);
lean_inc(v_h_83_);
v_t_84_ = lean_ctor_get(v_x_17_, 2);
lean_inc(v_t_84_);
v_r_85_ = lean_ctor_get(v_x_17_, 3);
lean_inc(v_r_85_);
v_p_x27_86_ = lean_ctor_get(v_x_17_, 4);
lean_inc(v_p_x27_86_);
v_p_87_ = lean_ctor_get(v_x_17_, 5);
lean_inc(v_p_87_);
lean_dec_ref_known(v_x_17_, 6);
v___x_88_ = lean_apply_6(v_h__13_30_, v_k_82_, v_h_83_, v_t_84_, v_r_85_, v_p_x27_86_, v_p_87_);
return v___x_88_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Order_0__TensorEngine_Programs_Heads_instFintypeTag_match__5_splitter(lean_object* v_H_89_, lean_object* v_S_90_, lean_object* v_d_91_, lean_object* v_T_92_, lean_object* v_motive_93_, lean_object* v_x_94_, lean_object* v_h__1_95_, lean_object* v_h__2_96_, lean_object* v_h__3_97_, lean_object* v_h__4_98_, lean_object* v_h__5_99_, lean_object* v_h__6_100_, lean_object* v_h__7_101_, lean_object* v_h__8_102_, lean_object* v_h__9_103_, lean_object* v_h__10_104_, lean_object* v_h__11_105_, lean_object* v_h__12_106_, lean_object* v_h__13_107_){
_start:
{
switch(lean_obj_tag(v_x_94_))
{
case 0:
{
lean_object* v_c_108_; lean_object* v___x_109_; 
lean_dec(v_h__13_107_);
lean_dec(v_h__12_106_);
lean_dec(v_h__11_105_);
lean_dec(v_h__10_104_);
lean_dec(v_h__9_103_);
lean_dec(v_h__8_102_);
lean_dec(v_h__7_101_);
lean_dec(v_h__6_100_);
lean_dec(v_h__5_99_);
lean_dec(v_h__4_98_);
lean_dec(v_h__3_97_);
lean_dec(v_h__2_96_);
v_c_108_ = lean_ctor_get(v_x_94_, 0);
lean_inc(v_c_108_);
lean_dec_ref_known(v_x_94_, 1);
v___x_109_ = lean_apply_1(v_h__1_95_, v_c_108_);
return v___x_109_;
}
case 1:
{
lean_object* v___x_110_; lean_object* v___x_111_; 
lean_dec(v_h__13_107_);
lean_dec(v_h__12_106_);
lean_dec(v_h__11_105_);
lean_dec(v_h__10_104_);
lean_dec(v_h__9_103_);
lean_dec(v_h__8_102_);
lean_dec(v_h__7_101_);
lean_dec(v_h__6_100_);
lean_dec(v_h__5_99_);
lean_dec(v_h__4_98_);
lean_dec(v_h__3_97_);
lean_dec(v_h__1_95_);
v___x_110_ = lean_box(0);
v___x_111_ = lean_apply_1(v_h__2_96_, v___x_110_);
return v___x_111_;
}
case 2:
{
lean_object* v_k_112_; lean_object* v_h_113_; lean_object* v_t_114_; lean_object* v_p_115_; lean_object* v___x_116_; 
lean_dec(v_h__13_107_);
lean_dec(v_h__12_106_);
lean_dec(v_h__11_105_);
lean_dec(v_h__10_104_);
lean_dec(v_h__9_103_);
lean_dec(v_h__8_102_);
lean_dec(v_h__7_101_);
lean_dec(v_h__6_100_);
lean_dec(v_h__5_99_);
lean_dec(v_h__4_98_);
lean_dec(v_h__2_96_);
lean_dec(v_h__1_95_);
v_k_112_ = lean_ctor_get(v_x_94_, 0);
lean_inc(v_k_112_);
v_h_113_ = lean_ctor_get(v_x_94_, 1);
lean_inc(v_h_113_);
v_t_114_ = lean_ctor_get(v_x_94_, 2);
lean_inc(v_t_114_);
v_p_115_ = lean_ctor_get(v_x_94_, 3);
lean_inc(v_p_115_);
lean_dec_ref_known(v_x_94_, 4);
v___x_116_ = lean_apply_4(v_h__3_97_, v_k_112_, v_h_113_, v_t_114_, v_p_115_);
return v___x_116_;
}
case 3:
{
lean_object* v_t_117_; lean_object* v_r_118_; lean_object* v_p_x27_119_; lean_object* v_p_120_; lean_object* v___x_121_; 
lean_dec(v_h__13_107_);
lean_dec(v_h__12_106_);
lean_dec(v_h__11_105_);
lean_dec(v_h__10_104_);
lean_dec(v_h__9_103_);
lean_dec(v_h__8_102_);
lean_dec(v_h__7_101_);
lean_dec(v_h__6_100_);
lean_dec(v_h__5_99_);
lean_dec(v_h__3_97_);
lean_dec(v_h__2_96_);
lean_dec(v_h__1_95_);
v_t_117_ = lean_ctor_get(v_x_94_, 0);
lean_inc(v_t_117_);
v_r_118_ = lean_ctor_get(v_x_94_, 1);
lean_inc(v_r_118_);
v_p_x27_119_ = lean_ctor_get(v_x_94_, 2);
lean_inc(v_p_x27_119_);
v_p_120_ = lean_ctor_get(v_x_94_, 3);
lean_inc(v_p_120_);
lean_dec_ref_known(v_x_94_, 4);
v___x_121_ = lean_apply_4(v_h__4_98_, v_t_117_, v_r_118_, v_p_x27_119_, v_p_120_);
return v___x_121_;
}
case 4:
{
lean_object* v_h_122_; lean_object* v_t_123_; lean_object* v_p_124_; lean_object* v_q_125_; lean_object* v___x_126_; 
lean_dec(v_h__13_107_);
lean_dec(v_h__12_106_);
lean_dec(v_h__11_105_);
lean_dec(v_h__10_104_);
lean_dec(v_h__9_103_);
lean_dec(v_h__8_102_);
lean_dec(v_h__7_101_);
lean_dec(v_h__6_100_);
lean_dec(v_h__4_98_);
lean_dec(v_h__3_97_);
lean_dec(v_h__2_96_);
lean_dec(v_h__1_95_);
v_h_122_ = lean_ctor_get(v_x_94_, 0);
lean_inc(v_h_122_);
v_t_123_ = lean_ctor_get(v_x_94_, 1);
lean_inc(v_t_123_);
v_p_124_ = lean_ctor_get(v_x_94_, 2);
lean_inc(v_p_124_);
v_q_125_ = lean_ctor_get(v_x_94_, 3);
lean_inc(v_q_125_);
lean_dec_ref_known(v_x_94_, 4);
v___x_126_ = lean_apply_4(v_h__5_99_, v_h_122_, v_t_123_, v_p_124_, v_q_125_);
return v___x_126_;
}
case 5:
{
lean_object* v_h_127_; lean_object* v_t_128_; lean_object* v_r_129_; lean_object* v_p_x27_130_; lean_object* v_p_131_; lean_object* v___x_132_; 
lean_dec(v_h__13_107_);
lean_dec(v_h__12_106_);
lean_dec(v_h__11_105_);
lean_dec(v_h__10_104_);
lean_dec(v_h__9_103_);
lean_dec(v_h__8_102_);
lean_dec(v_h__7_101_);
lean_dec(v_h__5_99_);
lean_dec(v_h__4_98_);
lean_dec(v_h__3_97_);
lean_dec(v_h__2_96_);
lean_dec(v_h__1_95_);
v_h_127_ = lean_ctor_get(v_x_94_, 0);
lean_inc(v_h_127_);
v_t_128_ = lean_ctor_get(v_x_94_, 1);
lean_inc(v_t_128_);
v_r_129_ = lean_ctor_get(v_x_94_, 2);
lean_inc(v_r_129_);
v_p_x27_130_ = lean_ctor_get(v_x_94_, 3);
lean_inc(v_p_x27_130_);
v_p_131_ = lean_ctor_get(v_x_94_, 4);
lean_inc(v_p_131_);
lean_dec_ref_known(v_x_94_, 5);
v___x_132_ = lean_apply_5(v_h__6_100_, v_h_127_, v_t_128_, v_r_129_, v_p_x27_130_, v_p_131_);
return v___x_132_;
}
case 6:
{
lean_object* v_h_133_; lean_object* v_t_134_; lean_object* v_p_135_; lean_object* v___x_136_; 
lean_dec(v_h__13_107_);
lean_dec(v_h__12_106_);
lean_dec(v_h__11_105_);
lean_dec(v_h__10_104_);
lean_dec(v_h__9_103_);
lean_dec(v_h__8_102_);
lean_dec(v_h__6_100_);
lean_dec(v_h__5_99_);
lean_dec(v_h__4_98_);
lean_dec(v_h__3_97_);
lean_dec(v_h__2_96_);
lean_dec(v_h__1_95_);
v_h_133_ = lean_ctor_get(v_x_94_, 0);
lean_inc(v_h_133_);
v_t_134_ = lean_ctor_get(v_x_94_, 1);
lean_inc(v_t_134_);
v_p_135_ = lean_ctor_get(v_x_94_, 2);
lean_inc(v_p_135_);
lean_dec_ref_known(v_x_94_, 3);
v___x_136_ = lean_apply_3(v_h__7_101_, v_h_133_, v_t_134_, v_p_135_);
return v___x_136_;
}
case 7:
{
lean_object* v_t_137_; lean_object* v_p_138_; lean_object* v___x_139_; 
lean_dec(v_h__13_107_);
lean_dec(v_h__12_106_);
lean_dec(v_h__11_105_);
lean_dec(v_h__10_104_);
lean_dec(v_h__9_103_);
lean_dec(v_h__7_101_);
lean_dec(v_h__6_100_);
lean_dec(v_h__5_99_);
lean_dec(v_h__4_98_);
lean_dec(v_h__3_97_);
lean_dec(v_h__2_96_);
lean_dec(v_h__1_95_);
v_t_137_ = lean_ctor_get(v_x_94_, 0);
lean_inc(v_t_137_);
v_p_138_ = lean_ctor_get(v_x_94_, 1);
lean_inc(v_p_138_);
lean_dec_ref_known(v_x_94_, 2);
v___x_139_ = lean_apply_2(v_h__8_102_, v_t_137_, v_p_138_);
return v___x_139_;
}
case 8:
{
lean_object* v_t_140_; lean_object* v_r_141_; lean_object* v_p_x27_142_; lean_object* v_p_143_; lean_object* v___x_144_; 
lean_dec(v_h__13_107_);
lean_dec(v_h__12_106_);
lean_dec(v_h__11_105_);
lean_dec(v_h__10_104_);
lean_dec(v_h__8_102_);
lean_dec(v_h__7_101_);
lean_dec(v_h__6_100_);
lean_dec(v_h__5_99_);
lean_dec(v_h__4_98_);
lean_dec(v_h__3_97_);
lean_dec(v_h__2_96_);
lean_dec(v_h__1_95_);
v_t_140_ = lean_ctor_get(v_x_94_, 0);
lean_inc(v_t_140_);
v_r_141_ = lean_ctor_get(v_x_94_, 1);
lean_inc(v_r_141_);
v_p_x27_142_ = lean_ctor_get(v_x_94_, 2);
lean_inc(v_p_x27_142_);
v_p_143_ = lean_ctor_get(v_x_94_, 3);
lean_inc(v_p_143_);
lean_dec_ref_known(v_x_94_, 4);
v___x_144_ = lean_apply_4(v_h__9_103_, v_t_140_, v_r_141_, v_p_x27_142_, v_p_143_);
return v___x_144_;
}
case 9:
{
lean_object* v_h_145_; lean_object* v_t_146_; lean_object* v_p_147_; lean_object* v___x_148_; 
lean_dec(v_h__13_107_);
lean_dec(v_h__12_106_);
lean_dec(v_h__11_105_);
lean_dec(v_h__9_103_);
lean_dec(v_h__8_102_);
lean_dec(v_h__7_101_);
lean_dec(v_h__6_100_);
lean_dec(v_h__5_99_);
lean_dec(v_h__4_98_);
lean_dec(v_h__3_97_);
lean_dec(v_h__2_96_);
lean_dec(v_h__1_95_);
v_h_145_ = lean_ctor_get(v_x_94_, 0);
lean_inc(v_h_145_);
v_t_146_ = lean_ctor_get(v_x_94_, 1);
lean_inc(v_t_146_);
v_p_147_ = lean_ctor_get(v_x_94_, 2);
lean_inc(v_p_147_);
lean_dec_ref_known(v_x_94_, 3);
v___x_148_ = lean_apply_3(v_h__10_104_, v_h_145_, v_t_146_, v_p_147_);
return v___x_148_;
}
case 10:
{
lean_object* v_h_149_; lean_object* v_t_150_; lean_object* v_p_151_; lean_object* v_q_152_; lean_object* v___x_153_; 
lean_dec(v_h__13_107_);
lean_dec(v_h__12_106_);
lean_dec(v_h__10_104_);
lean_dec(v_h__9_103_);
lean_dec(v_h__8_102_);
lean_dec(v_h__7_101_);
lean_dec(v_h__6_100_);
lean_dec(v_h__5_99_);
lean_dec(v_h__4_98_);
lean_dec(v_h__3_97_);
lean_dec(v_h__2_96_);
lean_dec(v_h__1_95_);
v_h_149_ = lean_ctor_get(v_x_94_, 0);
lean_inc(v_h_149_);
v_t_150_ = lean_ctor_get(v_x_94_, 1);
lean_inc(v_t_150_);
v_p_151_ = lean_ctor_get(v_x_94_, 2);
lean_inc(v_p_151_);
v_q_152_ = lean_ctor_get(v_x_94_, 3);
lean_inc(v_q_152_);
lean_dec_ref_known(v_x_94_, 4);
v___x_153_ = lean_apply_4(v_h__11_105_, v_h_149_, v_t_150_, v_p_151_, v_q_152_);
return v___x_153_;
}
case 11:
{
lean_object* v_k_154_; lean_object* v_h_155_; lean_object* v_t_156_; lean_object* v_p_157_; lean_object* v___x_158_; 
lean_dec(v_h__13_107_);
lean_dec(v_h__11_105_);
lean_dec(v_h__10_104_);
lean_dec(v_h__9_103_);
lean_dec(v_h__8_102_);
lean_dec(v_h__7_101_);
lean_dec(v_h__6_100_);
lean_dec(v_h__5_99_);
lean_dec(v_h__4_98_);
lean_dec(v_h__3_97_);
lean_dec(v_h__2_96_);
lean_dec(v_h__1_95_);
v_k_154_ = lean_ctor_get(v_x_94_, 0);
lean_inc(v_k_154_);
v_h_155_ = lean_ctor_get(v_x_94_, 1);
lean_inc(v_h_155_);
v_t_156_ = lean_ctor_get(v_x_94_, 2);
lean_inc(v_t_156_);
v_p_157_ = lean_ctor_get(v_x_94_, 3);
lean_inc(v_p_157_);
lean_dec_ref_known(v_x_94_, 4);
v___x_158_ = lean_apply_4(v_h__12_106_, v_k_154_, v_h_155_, v_t_156_, v_p_157_);
return v___x_158_;
}
default: 
{
lean_object* v_k_159_; lean_object* v_h_160_; lean_object* v_t_161_; lean_object* v_r_162_; lean_object* v_p_x27_163_; lean_object* v_p_164_; lean_object* v___x_165_; 
lean_dec(v_h__12_106_);
lean_dec(v_h__11_105_);
lean_dec(v_h__10_104_);
lean_dec(v_h__9_103_);
lean_dec(v_h__8_102_);
lean_dec(v_h__7_101_);
lean_dec(v_h__6_100_);
lean_dec(v_h__5_99_);
lean_dec(v_h__4_98_);
lean_dec(v_h__3_97_);
lean_dec(v_h__2_96_);
lean_dec(v_h__1_95_);
v_k_159_ = lean_ctor_get(v_x_94_, 0);
lean_inc(v_k_159_);
v_h_160_ = lean_ctor_get(v_x_94_, 1);
lean_inc(v_h_160_);
v_t_161_ = lean_ctor_get(v_x_94_, 2);
lean_inc(v_t_161_);
v_r_162_ = lean_ctor_get(v_x_94_, 3);
lean_inc(v_r_162_);
v_p_x27_163_ = lean_ctor_get(v_x_94_, 4);
lean_inc(v_p_x27_163_);
v_p_164_ = lean_ctor_get(v_x_94_, 5);
lean_inc(v_p_164_);
lean_dec_ref_known(v_x_94_, 6);
v___x_165_ = lean_apply_6(v_h__13_107_, v_k_159_, v_h_160_, v_t_161_, v_r_162_, v_p_x27_163_, v_p_164_);
return v___x_165_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Order_0__TensorEngine_Programs_Heads_instFintypeTag_match__5_splitter___boxed(lean_object** _args){
lean_object* v_H_166_ = _args[0];
lean_object* v_S_167_ = _args[1];
lean_object* v_d_168_ = _args[2];
lean_object* v_T_169_ = _args[3];
lean_object* v_motive_170_ = _args[4];
lean_object* v_x_171_ = _args[5];
lean_object* v_h__1_172_ = _args[6];
lean_object* v_h__2_173_ = _args[7];
lean_object* v_h__3_174_ = _args[8];
lean_object* v_h__4_175_ = _args[9];
lean_object* v_h__5_176_ = _args[10];
lean_object* v_h__6_177_ = _args[11];
lean_object* v_h__7_178_ = _args[12];
lean_object* v_h__8_179_ = _args[13];
lean_object* v_h__9_180_ = _args[14];
lean_object* v_h__10_181_ = _args[15];
lean_object* v_h__11_182_ = _args[16];
lean_object* v_h__12_183_ = _args[17];
lean_object* v_h__13_184_ = _args[18];
_start:
{
lean_object* v_res_185_; 
v_res_185_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Order_0__TensorEngine_Programs_Heads_instFintypeTag_match__5_splitter(v_H_166_, v_S_167_, v_d_168_, v_T_169_, v_motive_170_, v_x_171_, v_h__1_172_, v_h__2_173_, v_h__3_174_, v_h__4_175_, v_h__5_176_, v_h__6_177_, v_h__7_178_, v_h__8_179_, v_h__9_180_, v_h__10_181_, v_h__11_182_, v_h__12_183_, v_h__13_184_);
lean_dec(v_T_169_);
lean_dec(v_d_168_);
lean_dec(v_S_167_);
lean_dec(v_H_166_);
return v_res_185_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Order_0__TensorEngine_Programs_Heads_attnPa_match__1_splitter___redArg(lean_object* v_x_186_, lean_object* v_x_187_, lean_object* v_h__1_188_, lean_object* v_h__2_189_, lean_object* v_h__3_190_, lean_object* v_h__4_191_, lean_object* v_h__5_192_, lean_object* v_h__6_193_, lean_object* v_h__7_194_, lean_object* v_h__8_195_){
_start:
{
switch(lean_obj_tag(v_x_186_))
{
case 3:
{
lean_object* v_t_196_; lean_object* v_r_197_; lean_object* v_p_x27_198_; lean_object* v_p_199_; lean_object* v___x_200_; 
lean_dec(v_h__8_195_);
lean_dec(v_h__7_194_);
lean_dec(v_h__6_193_);
lean_dec(v_h__5_192_);
lean_dec(v_h__4_191_);
lean_dec(v_h__3_190_);
lean_dec(v_h__2_189_);
v_t_196_ = lean_ctor_get(v_x_186_, 0);
lean_inc(v_t_196_);
v_r_197_ = lean_ctor_get(v_x_186_, 1);
lean_inc(v_r_197_);
v_p_x27_198_ = lean_ctor_get(v_x_186_, 2);
lean_inc(v_p_x27_198_);
v_p_199_ = lean_ctor_get(v_x_186_, 3);
lean_inc(v_p_199_);
lean_dec_ref_known(v_x_186_, 4);
v___x_200_ = lean_apply_5(v_h__1_188_, v_t_196_, v_r_197_, v_p_x27_198_, v_p_199_, v_x_187_);
return v___x_200_;
}
case 4:
{
lean_object* v_h_201_; lean_object* v_t_202_; lean_object* v_p_203_; lean_object* v_q_204_; lean_object* v___x_205_; 
lean_dec(v_h__8_195_);
lean_dec(v_h__7_194_);
lean_dec(v_h__6_193_);
lean_dec(v_h__5_192_);
lean_dec(v_h__4_191_);
lean_dec(v_h__3_190_);
lean_dec(v_h__1_188_);
v_h_201_ = lean_ctor_get(v_x_186_, 0);
lean_inc(v_h_201_);
v_t_202_ = lean_ctor_get(v_x_186_, 1);
lean_inc(v_t_202_);
v_p_203_ = lean_ctor_get(v_x_186_, 2);
lean_inc(v_p_203_);
v_q_204_ = lean_ctor_get(v_x_186_, 3);
lean_inc(v_q_204_);
lean_dec_ref_known(v_x_186_, 4);
v___x_205_ = lean_apply_5(v_h__2_189_, v_h_201_, v_t_202_, v_p_203_, v_q_204_, v_x_187_);
return v___x_205_;
}
case 5:
{
lean_object* v_h_206_; lean_object* v_t_207_; lean_object* v_r_208_; lean_object* v_p_x27_209_; lean_object* v_p_210_; lean_object* v___x_211_; 
lean_dec(v_h__8_195_);
lean_dec(v_h__7_194_);
lean_dec(v_h__6_193_);
lean_dec(v_h__5_192_);
lean_dec(v_h__4_191_);
lean_dec(v_h__2_189_);
lean_dec(v_h__1_188_);
v_h_206_ = lean_ctor_get(v_x_186_, 0);
lean_inc(v_h_206_);
v_t_207_ = lean_ctor_get(v_x_186_, 1);
lean_inc(v_t_207_);
v_r_208_ = lean_ctor_get(v_x_186_, 2);
lean_inc(v_r_208_);
v_p_x27_209_ = lean_ctor_get(v_x_186_, 3);
lean_inc(v_p_x27_209_);
v_p_210_ = lean_ctor_get(v_x_186_, 4);
lean_inc(v_p_210_);
lean_dec_ref_known(v_x_186_, 5);
v___x_211_ = lean_apply_6(v_h__3_190_, v_h_206_, v_t_207_, v_r_208_, v_p_x27_209_, v_p_210_, v_x_187_);
return v___x_211_;
}
case 7:
{
lean_object* v_t_212_; lean_object* v_p_213_; lean_object* v___x_214_; 
lean_dec(v_h__8_195_);
lean_dec(v_h__7_194_);
lean_dec(v_h__6_193_);
lean_dec(v_h__5_192_);
lean_dec(v_h__3_190_);
lean_dec(v_h__2_189_);
lean_dec(v_h__1_188_);
v_t_212_ = lean_ctor_get(v_x_186_, 0);
lean_inc(v_t_212_);
v_p_213_ = lean_ctor_get(v_x_186_, 1);
lean_inc(v_p_213_);
lean_dec_ref_known(v_x_186_, 2);
v___x_214_ = lean_apply_3(v_h__4_191_, v_t_212_, v_p_213_, v_x_187_);
return v___x_214_;
}
case 8:
{
lean_object* v_t_215_; lean_object* v_r_216_; lean_object* v_p_x27_217_; lean_object* v_p_218_; lean_object* v___x_219_; 
lean_dec(v_h__8_195_);
lean_dec(v_h__7_194_);
lean_dec(v_h__6_193_);
lean_dec(v_h__4_191_);
lean_dec(v_h__3_190_);
lean_dec(v_h__2_189_);
lean_dec(v_h__1_188_);
v_t_215_ = lean_ctor_get(v_x_186_, 0);
lean_inc(v_t_215_);
v_r_216_ = lean_ctor_get(v_x_186_, 1);
lean_inc(v_r_216_);
v_p_x27_217_ = lean_ctor_get(v_x_186_, 2);
lean_inc(v_p_x27_217_);
v_p_218_ = lean_ctor_get(v_x_186_, 3);
lean_inc(v_p_218_);
lean_dec_ref_known(v_x_186_, 4);
v___x_219_ = lean_apply_5(v_h__5_192_, v_t_215_, v_r_216_, v_p_x27_217_, v_p_218_, v_x_187_);
return v___x_219_;
}
case 10:
{
lean_object* v_h_220_; lean_object* v_t_221_; lean_object* v_p_222_; lean_object* v_q_223_; lean_object* v___x_224_; 
lean_dec(v_h__8_195_);
lean_dec(v_h__7_194_);
lean_dec(v_h__5_192_);
lean_dec(v_h__4_191_);
lean_dec(v_h__3_190_);
lean_dec(v_h__2_189_);
lean_dec(v_h__1_188_);
v_h_220_ = lean_ctor_get(v_x_186_, 0);
lean_inc(v_h_220_);
v_t_221_ = lean_ctor_get(v_x_186_, 1);
lean_inc(v_t_221_);
v_p_222_ = lean_ctor_get(v_x_186_, 2);
lean_inc(v_p_222_);
v_q_223_ = lean_ctor_get(v_x_186_, 3);
lean_inc(v_q_223_);
lean_dec_ref_known(v_x_186_, 4);
v___x_224_ = lean_apply_5(v_h__6_193_, v_h_220_, v_t_221_, v_p_222_, v_q_223_, v_x_187_);
return v___x_224_;
}
case 12:
{
lean_object* v_k_225_; lean_object* v_h_226_; lean_object* v_t_227_; lean_object* v_r_228_; lean_object* v_p_x27_229_; lean_object* v_p_230_; lean_object* v___x_231_; 
lean_dec(v_h__8_195_);
lean_dec(v_h__6_193_);
lean_dec(v_h__5_192_);
lean_dec(v_h__4_191_);
lean_dec(v_h__3_190_);
lean_dec(v_h__2_189_);
lean_dec(v_h__1_188_);
v_k_225_ = lean_ctor_get(v_x_186_, 0);
lean_inc(v_k_225_);
v_h_226_ = lean_ctor_get(v_x_186_, 1);
lean_inc(v_h_226_);
v_t_227_ = lean_ctor_get(v_x_186_, 2);
lean_inc(v_t_227_);
v_r_228_ = lean_ctor_get(v_x_186_, 3);
lean_inc(v_r_228_);
v_p_x27_229_ = lean_ctor_get(v_x_186_, 4);
lean_inc(v_p_x27_229_);
v_p_230_ = lean_ctor_get(v_x_186_, 5);
lean_inc(v_p_230_);
lean_dec_ref_known(v_x_186_, 6);
v___x_231_ = lean_apply_7(v_h__7_194_, v_k_225_, v_h_226_, v_t_227_, v_r_228_, v_p_x27_229_, v_p_230_, v_x_187_);
return v___x_231_;
}
default: 
{
lean_object* v___x_232_; 
lean_dec(v_h__7_194_);
lean_dec(v_h__6_193_);
lean_dec(v_h__5_192_);
lean_dec(v_h__4_191_);
lean_dec(v_h__3_190_);
lean_dec(v_h__2_189_);
lean_dec(v_h__1_188_);
v___x_232_ = lean_apply_9(v_h__8_195_, v_x_186_, v_x_187_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_232_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Order_0__TensorEngine_Programs_Heads_attnPa_match__1_splitter(lean_object* v_H_233_, lean_object* v_S_234_, lean_object* v_d_235_, lean_object* v_T_236_, lean_object* v_motive_237_, lean_object* v_x_238_, lean_object* v_x_239_, lean_object* v_h__1_240_, lean_object* v_h__2_241_, lean_object* v_h__3_242_, lean_object* v_h__4_243_, lean_object* v_h__5_244_, lean_object* v_h__6_245_, lean_object* v_h__7_246_, lean_object* v_h__8_247_){
_start:
{
switch(lean_obj_tag(v_x_238_))
{
case 3:
{
lean_object* v_t_248_; lean_object* v_r_249_; lean_object* v_p_x27_250_; lean_object* v_p_251_; lean_object* v___x_252_; 
lean_dec(v_h__8_247_);
lean_dec(v_h__7_246_);
lean_dec(v_h__6_245_);
lean_dec(v_h__5_244_);
lean_dec(v_h__4_243_);
lean_dec(v_h__3_242_);
lean_dec(v_h__2_241_);
v_t_248_ = lean_ctor_get(v_x_238_, 0);
lean_inc(v_t_248_);
v_r_249_ = lean_ctor_get(v_x_238_, 1);
lean_inc(v_r_249_);
v_p_x27_250_ = lean_ctor_get(v_x_238_, 2);
lean_inc(v_p_x27_250_);
v_p_251_ = lean_ctor_get(v_x_238_, 3);
lean_inc(v_p_251_);
lean_dec_ref_known(v_x_238_, 4);
v___x_252_ = lean_apply_5(v_h__1_240_, v_t_248_, v_r_249_, v_p_x27_250_, v_p_251_, v_x_239_);
return v___x_252_;
}
case 4:
{
lean_object* v_h_253_; lean_object* v_t_254_; lean_object* v_p_255_; lean_object* v_q_256_; lean_object* v___x_257_; 
lean_dec(v_h__8_247_);
lean_dec(v_h__7_246_);
lean_dec(v_h__6_245_);
lean_dec(v_h__5_244_);
lean_dec(v_h__4_243_);
lean_dec(v_h__3_242_);
lean_dec(v_h__1_240_);
v_h_253_ = lean_ctor_get(v_x_238_, 0);
lean_inc(v_h_253_);
v_t_254_ = lean_ctor_get(v_x_238_, 1);
lean_inc(v_t_254_);
v_p_255_ = lean_ctor_get(v_x_238_, 2);
lean_inc(v_p_255_);
v_q_256_ = lean_ctor_get(v_x_238_, 3);
lean_inc(v_q_256_);
lean_dec_ref_known(v_x_238_, 4);
v___x_257_ = lean_apply_5(v_h__2_241_, v_h_253_, v_t_254_, v_p_255_, v_q_256_, v_x_239_);
return v___x_257_;
}
case 5:
{
lean_object* v_h_258_; lean_object* v_t_259_; lean_object* v_r_260_; lean_object* v_p_x27_261_; lean_object* v_p_262_; lean_object* v___x_263_; 
lean_dec(v_h__8_247_);
lean_dec(v_h__7_246_);
lean_dec(v_h__6_245_);
lean_dec(v_h__5_244_);
lean_dec(v_h__4_243_);
lean_dec(v_h__2_241_);
lean_dec(v_h__1_240_);
v_h_258_ = lean_ctor_get(v_x_238_, 0);
lean_inc(v_h_258_);
v_t_259_ = lean_ctor_get(v_x_238_, 1);
lean_inc(v_t_259_);
v_r_260_ = lean_ctor_get(v_x_238_, 2);
lean_inc(v_r_260_);
v_p_x27_261_ = lean_ctor_get(v_x_238_, 3);
lean_inc(v_p_x27_261_);
v_p_262_ = lean_ctor_get(v_x_238_, 4);
lean_inc(v_p_262_);
lean_dec_ref_known(v_x_238_, 5);
v___x_263_ = lean_apply_6(v_h__3_242_, v_h_258_, v_t_259_, v_r_260_, v_p_x27_261_, v_p_262_, v_x_239_);
return v___x_263_;
}
case 7:
{
lean_object* v_t_264_; lean_object* v_p_265_; lean_object* v___x_266_; 
lean_dec(v_h__8_247_);
lean_dec(v_h__7_246_);
lean_dec(v_h__6_245_);
lean_dec(v_h__5_244_);
lean_dec(v_h__3_242_);
lean_dec(v_h__2_241_);
lean_dec(v_h__1_240_);
v_t_264_ = lean_ctor_get(v_x_238_, 0);
lean_inc(v_t_264_);
v_p_265_ = lean_ctor_get(v_x_238_, 1);
lean_inc(v_p_265_);
lean_dec_ref_known(v_x_238_, 2);
v___x_266_ = lean_apply_3(v_h__4_243_, v_t_264_, v_p_265_, v_x_239_);
return v___x_266_;
}
case 8:
{
lean_object* v_t_267_; lean_object* v_r_268_; lean_object* v_p_x27_269_; lean_object* v_p_270_; lean_object* v___x_271_; 
lean_dec(v_h__8_247_);
lean_dec(v_h__7_246_);
lean_dec(v_h__6_245_);
lean_dec(v_h__4_243_);
lean_dec(v_h__3_242_);
lean_dec(v_h__2_241_);
lean_dec(v_h__1_240_);
v_t_267_ = lean_ctor_get(v_x_238_, 0);
lean_inc(v_t_267_);
v_r_268_ = lean_ctor_get(v_x_238_, 1);
lean_inc(v_r_268_);
v_p_x27_269_ = lean_ctor_get(v_x_238_, 2);
lean_inc(v_p_x27_269_);
v_p_270_ = lean_ctor_get(v_x_238_, 3);
lean_inc(v_p_270_);
lean_dec_ref_known(v_x_238_, 4);
v___x_271_ = lean_apply_5(v_h__5_244_, v_t_267_, v_r_268_, v_p_x27_269_, v_p_270_, v_x_239_);
return v___x_271_;
}
case 10:
{
lean_object* v_h_272_; lean_object* v_t_273_; lean_object* v_p_274_; lean_object* v_q_275_; lean_object* v___x_276_; 
lean_dec(v_h__8_247_);
lean_dec(v_h__7_246_);
lean_dec(v_h__5_244_);
lean_dec(v_h__4_243_);
lean_dec(v_h__3_242_);
lean_dec(v_h__2_241_);
lean_dec(v_h__1_240_);
v_h_272_ = lean_ctor_get(v_x_238_, 0);
lean_inc(v_h_272_);
v_t_273_ = lean_ctor_get(v_x_238_, 1);
lean_inc(v_t_273_);
v_p_274_ = lean_ctor_get(v_x_238_, 2);
lean_inc(v_p_274_);
v_q_275_ = lean_ctor_get(v_x_238_, 3);
lean_inc(v_q_275_);
lean_dec_ref_known(v_x_238_, 4);
v___x_276_ = lean_apply_5(v_h__6_245_, v_h_272_, v_t_273_, v_p_274_, v_q_275_, v_x_239_);
return v___x_276_;
}
case 12:
{
lean_object* v_k_277_; lean_object* v_h_278_; lean_object* v_t_279_; lean_object* v_r_280_; lean_object* v_p_x27_281_; lean_object* v_p_282_; lean_object* v___x_283_; 
lean_dec(v_h__8_247_);
lean_dec(v_h__6_245_);
lean_dec(v_h__5_244_);
lean_dec(v_h__4_243_);
lean_dec(v_h__3_242_);
lean_dec(v_h__2_241_);
lean_dec(v_h__1_240_);
v_k_277_ = lean_ctor_get(v_x_238_, 0);
lean_inc(v_k_277_);
v_h_278_ = lean_ctor_get(v_x_238_, 1);
lean_inc(v_h_278_);
v_t_279_ = lean_ctor_get(v_x_238_, 2);
lean_inc(v_t_279_);
v_r_280_ = lean_ctor_get(v_x_238_, 3);
lean_inc(v_r_280_);
v_p_x27_281_ = lean_ctor_get(v_x_238_, 4);
lean_inc(v_p_x27_281_);
v_p_282_ = lean_ctor_get(v_x_238_, 5);
lean_inc(v_p_282_);
lean_dec_ref_known(v_x_238_, 6);
v___x_283_ = lean_apply_7(v_h__7_246_, v_k_277_, v_h_278_, v_t_279_, v_r_280_, v_p_x27_281_, v_p_282_, v_x_239_);
return v___x_283_;
}
default: 
{
lean_object* v___x_284_; 
lean_dec(v_h__7_246_);
lean_dec(v_h__6_245_);
lean_dec(v_h__5_244_);
lean_dec(v_h__4_243_);
lean_dec(v_h__3_242_);
lean_dec(v_h__2_241_);
lean_dec(v_h__1_240_);
v___x_284_ = lean_apply_9(v_h__8_247_, v_x_238_, v_x_239_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_284_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Order_0__TensorEngine_Programs_Heads_attnPa_match__1_splitter___boxed(lean_object* v_H_285_, lean_object* v_S_286_, lean_object* v_d_287_, lean_object* v_T_288_, lean_object* v_motive_289_, lean_object* v_x_290_, lean_object* v_x_291_, lean_object* v_h__1_292_, lean_object* v_h__2_293_, lean_object* v_h__3_294_, lean_object* v_h__4_295_, lean_object* v_h__5_296_, lean_object* v_h__6_297_, lean_object* v_h__7_298_, lean_object* v_h__8_299_){
_start:
{
lean_object* v_res_300_; 
v_res_300_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionHeads_Order_0__TensorEngine_Programs_Heads_attnPa_match__1_splitter(v_H_285_, v_S_286_, v_d_287_, v_T_288_, v_motive_289_, v_x_290_, v_x_291_, v_h__1_292_, v_h__2_293_, v_h__3_294_, v_h__4_295_, v_h__5_296_, v_h__6_297_, v_h__7_298_, v_h__8_299_);
lean_dec(v_T_288_);
lean_dec(v_d_287_);
lean_dec(v_S_286_);
lean_dec(v_H_285_);
return v_res_300_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_Cases(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Forms(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_ExecGen(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Order(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_ExecGen(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
