// Lean compiler output
// Module: TensorEngine.Proofs.Coefficients
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Generated.CoefficientReadoutBrackets public import TensorEngine.Proofs.Coefficients.DeepTransformerAdam public import TensorEngine.Proofs.Coefficients.DeepTransformerSgd public import TensorEngine.Proofs.Coefficients.FixedNorm public import TensorEngine.Proofs.Coefficients.MlpAdam public import TensorEngine.Proofs.Coefficients.MlpGeluAdam public import TensorEngine.Proofs.Coefficients.MlpMuon public import TensorEngine.Proofs.Coefficients.MlpSgd public import TensorEngine.Proofs.Coefficients.MlpSigmoidMuon public import TensorEngine.Proofs.Coefficients.MlpSiluSgd public import TensorEngine.Proofs.Coefficients.MlpTanhAdam public import TensorEngine.Proofs.Coefficients.SmoothShift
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_0__TensorEngine_Coefficients_evalI_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_0__TensorEngine_Coefficients_evalI_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_0__TensorEngine_Coefficients_Expr_eval_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_0__TensorEngine_Coefficients_Expr_eval_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_0__TensorEngine_Coefficients_check_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_0__TensorEngine_Coefficients_check_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_0__TensorEngine_Coefficients_evalI_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_, lean_object* v_h__3_4_, lean_object* v_h__4_5_, lean_object* v_h__5_6_, lean_object* v_h__6_7_, lean_object* v_h__7_8_, lean_object* v_h__8_9_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 0:
{
lean_object* v_q_10_; lean_object* v___x_11_; 
lean_dec(v_h__8_9_);
lean_dec(v_h__7_8_);
lean_dec(v_h__6_7_);
lean_dec(v_h__5_6_);
lean_dec(v_h__4_5_);
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
v_q_10_ = lean_ctor_get(v_x_1_, 0);
lean_inc_ref(v_q_10_);
lean_dec_ref_known(v_x_1_, 1);
v___x_11_ = lean_apply_1(v_h__1_2_, v_q_10_);
return v___x_11_;
}
case 1:
{
lean_object* v_i_12_; lean_object* v___x_13_; 
lean_dec(v_h__8_9_);
lean_dec(v_h__7_8_);
lean_dec(v_h__6_7_);
lean_dec(v_h__5_6_);
lean_dec(v_h__4_5_);
lean_dec(v_h__3_4_);
lean_dec(v_h__1_2_);
v_i_12_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_i_12_);
lean_dec_ref_known(v_x_1_, 1);
v___x_13_ = lean_apply_1(v_h__2_3_, v_i_12_);
return v___x_13_;
}
case 2:
{
lean_object* v_a_14_; lean_object* v_b_15_; lean_object* v___x_16_; 
lean_dec(v_h__8_9_);
lean_dec(v_h__7_8_);
lean_dec(v_h__6_7_);
lean_dec(v_h__5_6_);
lean_dec(v_h__4_5_);
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v_a_14_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_a_14_);
v_b_15_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_b_15_);
lean_dec_ref_known(v_x_1_, 2);
v___x_16_ = lean_apply_2(v_h__3_4_, v_a_14_, v_b_15_);
return v___x_16_;
}
case 3:
{
lean_object* v_a_17_; lean_object* v_b_18_; lean_object* v___x_19_; 
lean_dec(v_h__8_9_);
lean_dec(v_h__7_8_);
lean_dec(v_h__6_7_);
lean_dec(v_h__5_6_);
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v_a_17_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_a_17_);
v_b_18_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_b_18_);
lean_dec_ref_known(v_x_1_, 2);
v___x_19_ = lean_apply_2(v_h__4_5_, v_a_17_, v_b_18_);
return v___x_19_;
}
case 4:
{
lean_object* v_a_20_; lean_object* v___x_21_; 
lean_dec(v_h__8_9_);
lean_dec(v_h__7_8_);
lean_dec(v_h__6_7_);
lean_dec(v_h__4_5_);
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v_a_20_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_a_20_);
lean_dec_ref_known(v_x_1_, 1);
v___x_21_ = lean_apply_1(v_h__5_6_, v_a_20_);
return v___x_21_;
}
case 5:
{
lean_object* v_a_22_; lean_object* v___x_23_; 
lean_dec(v_h__8_9_);
lean_dec(v_h__7_8_);
lean_dec(v_h__5_6_);
lean_dec(v_h__4_5_);
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v_a_22_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_a_22_);
lean_dec_ref_known(v_x_1_, 1);
v___x_23_ = lean_apply_1(v_h__6_7_, v_a_22_);
return v___x_23_;
}
case 6:
{
lean_object* v___x_24_; lean_object* v___x_25_; 
lean_dec(v_h__8_9_);
lean_dec(v_h__6_7_);
lean_dec(v_h__5_6_);
lean_dec(v_h__4_5_);
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v___x_24_ = lean_box(0);
v___x_25_ = lean_apply_1(v_h__7_8_, v___x_24_);
return v___x_25_;
}
default: 
{
lean_object* v_k_26_; lean_object* v_a_27_; lean_object* v_out_28_; lean_object* v___x_29_; 
lean_dec(v_h__7_8_);
lean_dec(v_h__6_7_);
lean_dec(v_h__5_6_);
lean_dec(v_h__4_5_);
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v_k_26_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_k_26_);
v_a_27_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_a_27_);
v_out_28_ = lean_ctor_get(v_x_1_, 2);
lean_inc_ref(v_out_28_);
lean_dec_ref_known(v_x_1_, 3);
v___x_29_ = lean_apply_3(v_h__8_9_, v_k_26_, v_a_27_, v_out_28_);
return v___x_29_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_0__TensorEngine_Coefficients_evalI_match__1_splitter(lean_object* v_motive_30_, lean_object* v_x_31_, lean_object* v_h__1_32_, lean_object* v_h__2_33_, lean_object* v_h__3_34_, lean_object* v_h__4_35_, lean_object* v_h__5_36_, lean_object* v_h__6_37_, lean_object* v_h__7_38_, lean_object* v_h__8_39_){
_start:
{
switch(lean_obj_tag(v_x_31_))
{
case 0:
{
lean_object* v_q_40_; lean_object* v___x_41_; 
lean_dec(v_h__8_39_);
lean_dec(v_h__7_38_);
lean_dec(v_h__6_37_);
lean_dec(v_h__5_36_);
lean_dec(v_h__4_35_);
lean_dec(v_h__3_34_);
lean_dec(v_h__2_33_);
v_q_40_ = lean_ctor_get(v_x_31_, 0);
lean_inc_ref(v_q_40_);
lean_dec_ref_known(v_x_31_, 1);
v___x_41_ = lean_apply_1(v_h__1_32_, v_q_40_);
return v___x_41_;
}
case 1:
{
lean_object* v_i_42_; lean_object* v___x_43_; 
lean_dec(v_h__8_39_);
lean_dec(v_h__7_38_);
lean_dec(v_h__6_37_);
lean_dec(v_h__5_36_);
lean_dec(v_h__4_35_);
lean_dec(v_h__3_34_);
lean_dec(v_h__1_32_);
v_i_42_ = lean_ctor_get(v_x_31_, 0);
lean_inc(v_i_42_);
lean_dec_ref_known(v_x_31_, 1);
v___x_43_ = lean_apply_1(v_h__2_33_, v_i_42_);
return v___x_43_;
}
case 2:
{
lean_object* v_a_44_; lean_object* v_b_45_; lean_object* v___x_46_; 
lean_dec(v_h__8_39_);
lean_dec(v_h__7_38_);
lean_dec(v_h__6_37_);
lean_dec(v_h__5_36_);
lean_dec(v_h__4_35_);
lean_dec(v_h__2_33_);
lean_dec(v_h__1_32_);
v_a_44_ = lean_ctor_get(v_x_31_, 0);
lean_inc(v_a_44_);
v_b_45_ = lean_ctor_get(v_x_31_, 1);
lean_inc(v_b_45_);
lean_dec_ref_known(v_x_31_, 2);
v___x_46_ = lean_apply_2(v_h__3_34_, v_a_44_, v_b_45_);
return v___x_46_;
}
case 3:
{
lean_object* v_a_47_; lean_object* v_b_48_; lean_object* v___x_49_; 
lean_dec(v_h__8_39_);
lean_dec(v_h__7_38_);
lean_dec(v_h__6_37_);
lean_dec(v_h__5_36_);
lean_dec(v_h__3_34_);
lean_dec(v_h__2_33_);
lean_dec(v_h__1_32_);
v_a_47_ = lean_ctor_get(v_x_31_, 0);
lean_inc(v_a_47_);
v_b_48_ = lean_ctor_get(v_x_31_, 1);
lean_inc(v_b_48_);
lean_dec_ref_known(v_x_31_, 2);
v___x_49_ = lean_apply_2(v_h__4_35_, v_a_47_, v_b_48_);
return v___x_49_;
}
case 4:
{
lean_object* v_a_50_; lean_object* v___x_51_; 
lean_dec(v_h__8_39_);
lean_dec(v_h__7_38_);
lean_dec(v_h__6_37_);
lean_dec(v_h__4_35_);
lean_dec(v_h__3_34_);
lean_dec(v_h__2_33_);
lean_dec(v_h__1_32_);
v_a_50_ = lean_ctor_get(v_x_31_, 0);
lean_inc(v_a_50_);
lean_dec_ref_known(v_x_31_, 1);
v___x_51_ = lean_apply_1(v_h__5_36_, v_a_50_);
return v___x_51_;
}
case 5:
{
lean_object* v_a_52_; lean_object* v___x_53_; 
lean_dec(v_h__8_39_);
lean_dec(v_h__7_38_);
lean_dec(v_h__5_36_);
lean_dec(v_h__4_35_);
lean_dec(v_h__3_34_);
lean_dec(v_h__2_33_);
lean_dec(v_h__1_32_);
v_a_52_ = lean_ctor_get(v_x_31_, 0);
lean_inc(v_a_52_);
lean_dec_ref_known(v_x_31_, 1);
v___x_53_ = lean_apply_1(v_h__6_37_, v_a_52_);
return v___x_53_;
}
case 6:
{
lean_object* v___x_54_; lean_object* v___x_55_; 
lean_dec(v_h__8_39_);
lean_dec(v_h__6_37_);
lean_dec(v_h__5_36_);
lean_dec(v_h__4_35_);
lean_dec(v_h__3_34_);
lean_dec(v_h__2_33_);
lean_dec(v_h__1_32_);
v___x_54_ = lean_box(0);
v___x_55_ = lean_apply_1(v_h__7_38_, v___x_54_);
return v___x_55_;
}
default: 
{
lean_object* v_k_56_; lean_object* v_a_57_; lean_object* v_out_58_; lean_object* v___x_59_; 
lean_dec(v_h__7_38_);
lean_dec(v_h__6_37_);
lean_dec(v_h__5_36_);
lean_dec(v_h__4_35_);
lean_dec(v_h__3_34_);
lean_dec(v_h__2_33_);
lean_dec(v_h__1_32_);
v_k_56_ = lean_ctor_get(v_x_31_, 0);
lean_inc(v_k_56_);
v_a_57_ = lean_ctor_get(v_x_31_, 1);
lean_inc(v_a_57_);
v_out_58_ = lean_ctor_get(v_x_31_, 2);
lean_inc_ref(v_out_58_);
lean_dec_ref_known(v_x_31_, 3);
v___x_59_ = lean_apply_3(v_h__8_39_, v_k_56_, v_a_57_, v_out_58_);
return v___x_59_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_0__TensorEngine_Coefficients_Expr_eval_match__1_splitter___redArg(lean_object* v_x_60_, lean_object* v_h__1_61_, lean_object* v_h__2_62_, lean_object* v_h__3_63_, lean_object* v_h__4_64_, lean_object* v_h__5_65_, lean_object* v_h__6_66_, lean_object* v_h__7_67_, lean_object* v_h__8_68_){
_start:
{
switch(lean_obj_tag(v_x_60_))
{
case 0:
{
lean_object* v_q_69_; lean_object* v___x_70_; 
lean_dec(v_h__8_68_);
lean_dec(v_h__7_67_);
lean_dec(v_h__6_66_);
lean_dec(v_h__5_65_);
lean_dec(v_h__4_64_);
lean_dec(v_h__3_63_);
lean_dec(v_h__2_62_);
v_q_69_ = lean_ctor_get(v_x_60_, 0);
lean_inc_ref(v_q_69_);
lean_dec_ref_known(v_x_60_, 1);
v___x_70_ = lean_apply_1(v_h__1_61_, v_q_69_);
return v___x_70_;
}
case 1:
{
lean_object* v_i_71_; lean_object* v___x_72_; 
lean_dec(v_h__8_68_);
lean_dec(v_h__7_67_);
lean_dec(v_h__6_66_);
lean_dec(v_h__5_65_);
lean_dec(v_h__4_64_);
lean_dec(v_h__3_63_);
lean_dec(v_h__1_61_);
v_i_71_ = lean_ctor_get(v_x_60_, 0);
lean_inc(v_i_71_);
lean_dec_ref_known(v_x_60_, 1);
v___x_72_ = lean_apply_1(v_h__2_62_, v_i_71_);
return v___x_72_;
}
case 2:
{
lean_object* v_a_73_; lean_object* v_b_74_; lean_object* v___x_75_; 
lean_dec(v_h__8_68_);
lean_dec(v_h__7_67_);
lean_dec(v_h__6_66_);
lean_dec(v_h__5_65_);
lean_dec(v_h__4_64_);
lean_dec(v_h__2_62_);
lean_dec(v_h__1_61_);
v_a_73_ = lean_ctor_get(v_x_60_, 0);
lean_inc(v_a_73_);
v_b_74_ = lean_ctor_get(v_x_60_, 1);
lean_inc(v_b_74_);
lean_dec_ref_known(v_x_60_, 2);
v___x_75_ = lean_apply_2(v_h__3_63_, v_a_73_, v_b_74_);
return v___x_75_;
}
case 3:
{
lean_object* v_a_76_; lean_object* v_b_77_; lean_object* v___x_78_; 
lean_dec(v_h__8_68_);
lean_dec(v_h__7_67_);
lean_dec(v_h__6_66_);
lean_dec(v_h__5_65_);
lean_dec(v_h__3_63_);
lean_dec(v_h__2_62_);
lean_dec(v_h__1_61_);
v_a_76_ = lean_ctor_get(v_x_60_, 0);
lean_inc(v_a_76_);
v_b_77_ = lean_ctor_get(v_x_60_, 1);
lean_inc(v_b_77_);
lean_dec_ref_known(v_x_60_, 2);
v___x_78_ = lean_apply_2(v_h__4_64_, v_a_76_, v_b_77_);
return v___x_78_;
}
case 4:
{
lean_object* v_a_79_; lean_object* v___x_80_; 
lean_dec(v_h__8_68_);
lean_dec(v_h__7_67_);
lean_dec(v_h__6_66_);
lean_dec(v_h__4_64_);
lean_dec(v_h__3_63_);
lean_dec(v_h__2_62_);
lean_dec(v_h__1_61_);
v_a_79_ = lean_ctor_get(v_x_60_, 0);
lean_inc(v_a_79_);
lean_dec_ref_known(v_x_60_, 1);
v___x_80_ = lean_apply_1(v_h__5_65_, v_a_79_);
return v___x_80_;
}
case 5:
{
lean_object* v_a_81_; lean_object* v___x_82_; 
lean_dec(v_h__8_68_);
lean_dec(v_h__7_67_);
lean_dec(v_h__5_65_);
lean_dec(v_h__4_64_);
lean_dec(v_h__3_63_);
lean_dec(v_h__2_62_);
lean_dec(v_h__1_61_);
v_a_81_ = lean_ctor_get(v_x_60_, 0);
lean_inc(v_a_81_);
lean_dec_ref_known(v_x_60_, 1);
v___x_82_ = lean_apply_1(v_h__6_66_, v_a_81_);
return v___x_82_;
}
case 6:
{
lean_object* v___x_83_; lean_object* v___x_84_; 
lean_dec(v_h__8_68_);
lean_dec(v_h__6_66_);
lean_dec(v_h__5_65_);
lean_dec(v_h__4_64_);
lean_dec(v_h__3_63_);
lean_dec(v_h__2_62_);
lean_dec(v_h__1_61_);
v___x_83_ = lean_box(0);
v___x_84_ = lean_apply_1(v_h__7_67_, v___x_83_);
return v___x_84_;
}
default: 
{
lean_object* v_k_85_; lean_object* v_a_86_; lean_object* v_out_87_; lean_object* v___x_88_; 
lean_dec(v_h__7_67_);
lean_dec(v_h__6_66_);
lean_dec(v_h__5_65_);
lean_dec(v_h__4_64_);
lean_dec(v_h__3_63_);
lean_dec(v_h__2_62_);
lean_dec(v_h__1_61_);
v_k_85_ = lean_ctor_get(v_x_60_, 0);
lean_inc(v_k_85_);
v_a_86_ = lean_ctor_get(v_x_60_, 1);
lean_inc(v_a_86_);
v_out_87_ = lean_ctor_get(v_x_60_, 2);
lean_inc_ref(v_out_87_);
lean_dec_ref_known(v_x_60_, 3);
v___x_88_ = lean_apply_3(v_h__8_68_, v_k_85_, v_a_86_, v_out_87_);
return v___x_88_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_0__TensorEngine_Coefficients_Expr_eval_match__1_splitter(lean_object* v_motive_89_, lean_object* v_x_90_, lean_object* v_h__1_91_, lean_object* v_h__2_92_, lean_object* v_h__3_93_, lean_object* v_h__4_94_, lean_object* v_h__5_95_, lean_object* v_h__6_96_, lean_object* v_h__7_97_, lean_object* v_h__8_98_){
_start:
{
switch(lean_obj_tag(v_x_90_))
{
case 0:
{
lean_object* v_q_99_; lean_object* v___x_100_; 
lean_dec(v_h__8_98_);
lean_dec(v_h__7_97_);
lean_dec(v_h__6_96_);
lean_dec(v_h__5_95_);
lean_dec(v_h__4_94_);
lean_dec(v_h__3_93_);
lean_dec(v_h__2_92_);
v_q_99_ = lean_ctor_get(v_x_90_, 0);
lean_inc_ref(v_q_99_);
lean_dec_ref_known(v_x_90_, 1);
v___x_100_ = lean_apply_1(v_h__1_91_, v_q_99_);
return v___x_100_;
}
case 1:
{
lean_object* v_i_101_; lean_object* v___x_102_; 
lean_dec(v_h__8_98_);
lean_dec(v_h__7_97_);
lean_dec(v_h__6_96_);
lean_dec(v_h__5_95_);
lean_dec(v_h__4_94_);
lean_dec(v_h__3_93_);
lean_dec(v_h__1_91_);
v_i_101_ = lean_ctor_get(v_x_90_, 0);
lean_inc(v_i_101_);
lean_dec_ref_known(v_x_90_, 1);
v___x_102_ = lean_apply_1(v_h__2_92_, v_i_101_);
return v___x_102_;
}
case 2:
{
lean_object* v_a_103_; lean_object* v_b_104_; lean_object* v___x_105_; 
lean_dec(v_h__8_98_);
lean_dec(v_h__7_97_);
lean_dec(v_h__6_96_);
lean_dec(v_h__5_95_);
lean_dec(v_h__4_94_);
lean_dec(v_h__2_92_);
lean_dec(v_h__1_91_);
v_a_103_ = lean_ctor_get(v_x_90_, 0);
lean_inc(v_a_103_);
v_b_104_ = lean_ctor_get(v_x_90_, 1);
lean_inc(v_b_104_);
lean_dec_ref_known(v_x_90_, 2);
v___x_105_ = lean_apply_2(v_h__3_93_, v_a_103_, v_b_104_);
return v___x_105_;
}
case 3:
{
lean_object* v_a_106_; lean_object* v_b_107_; lean_object* v___x_108_; 
lean_dec(v_h__8_98_);
lean_dec(v_h__7_97_);
lean_dec(v_h__6_96_);
lean_dec(v_h__5_95_);
lean_dec(v_h__3_93_);
lean_dec(v_h__2_92_);
lean_dec(v_h__1_91_);
v_a_106_ = lean_ctor_get(v_x_90_, 0);
lean_inc(v_a_106_);
v_b_107_ = lean_ctor_get(v_x_90_, 1);
lean_inc(v_b_107_);
lean_dec_ref_known(v_x_90_, 2);
v___x_108_ = lean_apply_2(v_h__4_94_, v_a_106_, v_b_107_);
return v___x_108_;
}
case 4:
{
lean_object* v_a_109_; lean_object* v___x_110_; 
lean_dec(v_h__8_98_);
lean_dec(v_h__7_97_);
lean_dec(v_h__6_96_);
lean_dec(v_h__4_94_);
lean_dec(v_h__3_93_);
lean_dec(v_h__2_92_);
lean_dec(v_h__1_91_);
v_a_109_ = lean_ctor_get(v_x_90_, 0);
lean_inc(v_a_109_);
lean_dec_ref_known(v_x_90_, 1);
v___x_110_ = lean_apply_1(v_h__5_95_, v_a_109_);
return v___x_110_;
}
case 5:
{
lean_object* v_a_111_; lean_object* v___x_112_; 
lean_dec(v_h__8_98_);
lean_dec(v_h__7_97_);
lean_dec(v_h__5_95_);
lean_dec(v_h__4_94_);
lean_dec(v_h__3_93_);
lean_dec(v_h__2_92_);
lean_dec(v_h__1_91_);
v_a_111_ = lean_ctor_get(v_x_90_, 0);
lean_inc(v_a_111_);
lean_dec_ref_known(v_x_90_, 1);
v___x_112_ = lean_apply_1(v_h__6_96_, v_a_111_);
return v___x_112_;
}
case 6:
{
lean_object* v___x_113_; lean_object* v___x_114_; 
lean_dec(v_h__8_98_);
lean_dec(v_h__6_96_);
lean_dec(v_h__5_95_);
lean_dec(v_h__4_94_);
lean_dec(v_h__3_93_);
lean_dec(v_h__2_92_);
lean_dec(v_h__1_91_);
v___x_113_ = lean_box(0);
v___x_114_ = lean_apply_1(v_h__7_97_, v___x_113_);
return v___x_114_;
}
default: 
{
lean_object* v_k_115_; lean_object* v_a_116_; lean_object* v_out_117_; lean_object* v___x_118_; 
lean_dec(v_h__7_97_);
lean_dec(v_h__6_96_);
lean_dec(v_h__5_95_);
lean_dec(v_h__4_94_);
lean_dec(v_h__3_93_);
lean_dec(v_h__2_92_);
lean_dec(v_h__1_91_);
v_k_115_ = lean_ctor_get(v_x_90_, 0);
lean_inc(v_k_115_);
v_a_116_ = lean_ctor_get(v_x_90_, 1);
lean_inc(v_a_116_);
v_out_117_ = lean_ctor_get(v_x_90_, 2);
lean_inc_ref(v_out_117_);
lean_dec_ref_known(v_x_90_, 3);
v___x_118_ = lean_apply_3(v_h__8_98_, v_k_115_, v_a_116_, v_out_117_);
return v___x_118_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_0__TensorEngine_Coefficients_check_match__1_splitter___redArg(lean_object* v_x_119_, lean_object* v_h__1_120_, lean_object* v_h__2_121_){
_start:
{
if (lean_obj_tag(v_x_119_) == 0)
{
lean_object* v___x_122_; lean_object* v___x_123_; 
lean_dec(v_h__1_120_);
v___x_122_ = lean_box(0);
v___x_123_ = lean_apply_1(v_h__2_121_, v___x_122_);
return v___x_123_;
}
else
{
lean_object* v_val_124_; lean_object* v___x_125_; 
lean_dec(v_h__2_121_);
v_val_124_ = lean_ctor_get(v_x_119_, 0);
lean_inc(v_val_124_);
lean_dec_ref_known(v_x_119_, 1);
v___x_125_ = lean_apply_1(v_h__1_120_, v_val_124_);
return v___x_125_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Coefficients_0__TensorEngine_Coefficients_check_match__1_splitter(lean_object* v_motive_126_, lean_object* v_x_127_, lean_object* v_h__1_128_, lean_object* v_h__2_129_){
_start:
{
if (lean_obj_tag(v_x_127_) == 0)
{
lean_object* v___x_130_; lean_object* v___x_131_; 
lean_dec(v_h__1_128_);
v___x_130_ = lean_box(0);
v___x_131_ = lean_apply_1(v_h__2_129_, v___x_130_);
return v___x_131_;
}
else
{
lean_object* v_val_132_; lean_object* v___x_133_; 
lean_dec(v_h__2_129_);
v_val_132_ = lean_ctor_get(v_x_127_, 0);
lean_inc(v_val_132_);
lean_dec_ref_known(v_x_127_, 1);
v___x_133_ = lean_apply_1(v_h__1_128_, v_val_132_);
return v___x_133_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Generated_CoefficientReadoutBrackets(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_DeepTransformerAdam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_DeepTransformerSgd(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_FixedNorm(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpAdam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpGeluAdam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpMuon(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpSgd(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpSigmoidMuon(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpSiluSgd(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpTanhAdam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_SmoothShift(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_Real_Sqrt(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Generated_CoefficientReadoutBrackets(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Coefficients_DeepTransformerAdam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Coefficients_DeepTransformerSgd(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Coefficients_FixedNorm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpAdam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpGeluAdam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpMuon(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpSgd(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpSigmoidMuon(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpSiluSgd(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpTanhAdam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Coefficients_SmoothShift(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
