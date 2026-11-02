// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.Lower
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.LowerRule public import TensorEngine.Proofs.RuleCheck.Sweep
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_Claim_termValue_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_Claim_termValue_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_l2Shift_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_l2Shift_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_need_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_need_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_biasOK_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_biasOK_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_addOK_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_addOK_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_nodeRun_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_nodeRun_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_Claim_termValue_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
if (lean_obj_tag(v_x_1_) == 0)
{
lean_object* v___x_4_; lean_object* v___x_5_; 
lean_dec(v_h__1_2_);
v___x_4_ = lean_box(0);
v___x_5_ = lean_apply_1(v_h__2_3_, v___x_4_);
return v___x_5_;
}
else
{
lean_object* v_val_6_; lean_object* v_fst_7_; lean_object* v_snd_8_; lean_object* v___x_9_; 
lean_dec(v_h__2_3_);
v_val_6_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_val_6_);
lean_dec_ref_known(v_x_1_, 1);
v_fst_7_ = lean_ctor_get(v_val_6_, 0);
lean_inc(v_fst_7_);
v_snd_8_ = lean_ctor_get(v_val_6_, 1);
lean_inc(v_snd_8_);
lean_dec(v_val_6_);
v___x_9_ = lean_apply_2(v_h__1_2_, v_fst_7_, v_snd_8_);
return v___x_9_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_Claim_termValue_match__1_splitter(lean_object* v_motive_10_, lean_object* v_x_11_, lean_object* v_h__1_12_, lean_object* v_h__2_13_){
_start:
{
if (lean_obj_tag(v_x_11_) == 0)
{
lean_object* v___x_14_; lean_object* v___x_15_; 
lean_dec(v_h__1_12_);
v___x_14_ = lean_box(0);
v___x_15_ = lean_apply_1(v_h__2_13_, v___x_14_);
return v___x_15_;
}
else
{
lean_object* v_val_16_; lean_object* v_fst_17_; lean_object* v_snd_18_; lean_object* v___x_19_; 
lean_dec(v_h__2_13_);
v_val_16_ = lean_ctor_get(v_x_11_, 0);
lean_inc(v_val_16_);
lean_dec_ref_known(v_x_11_, 1);
v_fst_17_ = lean_ctor_get(v_val_16_, 0);
lean_inc(v_fst_17_);
v_snd_18_ = lean_ctor_get(v_val_16_, 1);
lean_inc(v_snd_18_);
lean_dec(v_val_16_);
v___x_19_ = lean_apply_2(v_h__1_12_, v_fst_17_, v_snd_18_);
return v___x_19_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_l2Shift_match__1_splitter___redArg(lean_object* v_____do__lift_20_, lean_object* v_h__1_21_, lean_object* v_h__2_22_){
_start:
{
if (lean_obj_tag(v_____do__lift_20_) == 1)
{
lean_object* v_tail_23_; 
v_tail_23_ = lean_ctor_get(v_____do__lift_20_, 1);
if (lean_obj_tag(v_tail_23_) == 0)
{
lean_object* v_head_24_; lean_object* v___x_25_; 
lean_dec(v_h__2_22_);
v_head_24_ = lean_ctor_get(v_____do__lift_20_, 0);
lean_inc(v_head_24_);
lean_dec_ref_known(v_____do__lift_20_, 2);
v___x_25_ = lean_apply_1(v_h__1_21_, v_head_24_);
return v___x_25_;
}
else
{
lean_object* v___x_26_; 
lean_dec(v_h__1_21_);
v___x_26_ = lean_apply_2(v_h__2_22_, v_____do__lift_20_, lean_box(0));
return v___x_26_;
}
}
else
{
lean_object* v___x_27_; 
lean_dec(v_h__1_21_);
v___x_27_ = lean_apply_2(v_h__2_22_, v_____do__lift_20_, lean_box(0));
return v___x_27_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_l2Shift_match__1_splitter(lean_object* v_motive_28_, lean_object* v_____do__lift_29_, lean_object* v_h__1_30_, lean_object* v_h__2_31_){
_start:
{
if (lean_obj_tag(v_____do__lift_29_) == 1)
{
lean_object* v_tail_32_; 
v_tail_32_ = lean_ctor_get(v_____do__lift_29_, 1);
if (lean_obj_tag(v_tail_32_) == 0)
{
lean_object* v_head_33_; lean_object* v___x_34_; 
lean_dec(v_h__2_31_);
v_head_33_ = lean_ctor_get(v_____do__lift_29_, 0);
lean_inc(v_head_33_);
lean_dec_ref_known(v_____do__lift_29_, 2);
v___x_34_ = lean_apply_1(v_h__1_30_, v_head_33_);
return v___x_34_;
}
else
{
lean_object* v___x_35_; 
lean_dec(v_h__1_30_);
v___x_35_ = lean_apply_2(v_h__2_31_, v_____do__lift_29_, lean_box(0));
return v___x_35_;
}
}
else
{
lean_object* v___x_36_; 
lean_dec(v_h__1_30_);
v___x_36_ = lean_apply_2(v_h__2_31_, v_____do__lift_29_, lean_box(0));
return v___x_36_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_need_match__1_splitter___redArg(lean_object* v_x_37_, lean_object* v_h__1_38_, lean_object* v_h__2_39_){
_start:
{
if (lean_obj_tag(v_x_37_) == 0)
{
lean_object* v___x_40_; lean_object* v___x_41_; 
lean_dec(v_h__1_38_);
v___x_40_ = lean_box(0);
v___x_41_ = lean_apply_1(v_h__2_39_, v___x_40_);
return v___x_41_;
}
else
{
lean_object* v_val_42_; lean_object* v___x_43_; 
lean_dec(v_h__2_39_);
v_val_42_ = lean_ctor_get(v_x_37_, 0);
lean_inc(v_val_42_);
lean_dec_ref_known(v_x_37_, 1);
v___x_43_ = lean_apply_1(v_h__1_38_, v_val_42_);
return v___x_43_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_need_match__1_splitter(lean_object* v_00_u03b1_44_, lean_object* v_motive_45_, lean_object* v_x_46_, lean_object* v_h__1_47_, lean_object* v_h__2_48_){
_start:
{
if (lean_obj_tag(v_x_46_) == 0)
{
lean_object* v___x_49_; lean_object* v___x_50_; 
lean_dec(v_h__1_47_);
v___x_49_ = lean_box(0);
v___x_50_ = lean_apply_1(v_h__2_48_, v___x_49_);
return v___x_50_;
}
else
{
lean_object* v_val_51_; lean_object* v___x_52_; 
lean_dec(v_h__2_48_);
v_val_51_ = lean_ctor_get(v_x_46_, 0);
lean_inc(v_val_51_);
lean_dec_ref_known(v_x_46_, 1);
v___x_52_ = lean_apply_1(v_h__1_47_, v_val_51_);
return v___x_52_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_biasOK_match__1_splitter___redArg(lean_object* v_x_53_, lean_object* v_x_54_, lean_object* v_h__1_55_, lean_object* v_h__2_56_){
_start:
{
if (lean_obj_tag(v_x_53_) == 1)
{
lean_object* v_val_57_; lean_object* v_sigma_58_; 
v_val_57_ = lean_ctor_get(v_x_53_, 0);
v_sigma_58_ = lean_ctor_get(v_val_57_, 0);
if (lean_obj_tag(v_sigma_58_) == 0)
{
lean_object* v_grown_59_; 
v_grown_59_ = lean_ctor_get(v_val_57_, 2);
if (lean_obj_tag(v_grown_59_) == 1)
{
if (lean_obj_tag(v_x_54_) == 1)
{
lean_object* v_mu_60_; lean_object* v_val_61_; lean_object* v_head_62_; lean_object* v_tail_63_; lean_object* v___x_64_; 
lean_inc_ref(v_grown_59_);
lean_inc(v_val_57_);
lean_dec_ref_known(v_x_53_, 1);
lean_dec(v_h__2_56_);
v_mu_60_ = lean_ctor_get(v_val_57_, 1);
lean_inc(v_mu_60_);
lean_dec(v_val_57_);
v_val_61_ = lean_ctor_get(v_grown_59_, 0);
lean_inc(v_val_61_);
lean_dec_ref_known(v_grown_59_, 1);
v_head_62_ = lean_ctor_get(v_x_54_, 0);
lean_inc(v_head_62_);
v_tail_63_ = lean_ctor_get(v_x_54_, 1);
lean_inc(v_tail_63_);
lean_dec_ref_known(v_x_54_, 2);
v___x_64_ = lean_apply_4(v_h__1_55_, v_mu_60_, v_val_61_, v_head_62_, v_tail_63_);
return v___x_64_;
}
else
{
lean_object* v___x_65_; 
lean_dec(v_h__1_55_);
v___x_65_ = lean_apply_3(v_h__2_56_, v_x_53_, v_x_54_, lean_box(0));
return v___x_65_;
}
}
else
{
lean_object* v___x_66_; 
lean_dec(v_h__1_55_);
v___x_66_ = lean_apply_3(v_h__2_56_, v_x_53_, v_x_54_, lean_box(0));
return v___x_66_;
}
}
else
{
lean_object* v___x_67_; 
lean_dec(v_h__1_55_);
v___x_67_ = lean_apply_3(v_h__2_56_, v_x_53_, v_x_54_, lean_box(0));
return v___x_67_;
}
}
else
{
lean_object* v___x_68_; 
lean_dec(v_h__1_55_);
v___x_68_ = lean_apply_3(v_h__2_56_, v_x_53_, v_x_54_, lean_box(0));
return v___x_68_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_biasOK_match__1_splitter(lean_object* v_motive_69_, lean_object* v_x_70_, lean_object* v_x_71_, lean_object* v_h__1_72_, lean_object* v_h__2_73_){
_start:
{
if (lean_obj_tag(v_x_70_) == 1)
{
lean_object* v_val_74_; lean_object* v_sigma_75_; 
v_val_74_ = lean_ctor_get(v_x_70_, 0);
v_sigma_75_ = lean_ctor_get(v_val_74_, 0);
if (lean_obj_tag(v_sigma_75_) == 0)
{
lean_object* v_grown_76_; 
v_grown_76_ = lean_ctor_get(v_val_74_, 2);
if (lean_obj_tag(v_grown_76_) == 1)
{
if (lean_obj_tag(v_x_71_) == 1)
{
lean_object* v_mu_77_; lean_object* v_val_78_; lean_object* v_head_79_; lean_object* v_tail_80_; lean_object* v___x_81_; 
lean_inc_ref(v_grown_76_);
lean_inc(v_val_74_);
lean_dec_ref_known(v_x_70_, 1);
lean_dec(v_h__2_73_);
v_mu_77_ = lean_ctor_get(v_val_74_, 1);
lean_inc(v_mu_77_);
lean_dec(v_val_74_);
v_val_78_ = lean_ctor_get(v_grown_76_, 0);
lean_inc(v_val_78_);
lean_dec_ref_known(v_grown_76_, 1);
v_head_79_ = lean_ctor_get(v_x_71_, 0);
lean_inc(v_head_79_);
v_tail_80_ = lean_ctor_get(v_x_71_, 1);
lean_inc(v_tail_80_);
lean_dec_ref_known(v_x_71_, 2);
v___x_81_ = lean_apply_4(v_h__1_72_, v_mu_77_, v_val_78_, v_head_79_, v_tail_80_);
return v___x_81_;
}
else
{
lean_object* v___x_82_; 
lean_dec(v_h__1_72_);
v___x_82_ = lean_apply_3(v_h__2_73_, v_x_70_, v_x_71_, lean_box(0));
return v___x_82_;
}
}
else
{
lean_object* v___x_83_; 
lean_dec(v_h__1_72_);
v___x_83_ = lean_apply_3(v_h__2_73_, v_x_70_, v_x_71_, lean_box(0));
return v___x_83_;
}
}
else
{
lean_object* v___x_84_; 
lean_dec(v_h__1_72_);
v___x_84_ = lean_apply_3(v_h__2_73_, v_x_70_, v_x_71_, lean_box(0));
return v___x_84_;
}
}
else
{
lean_object* v___x_85_; 
lean_dec(v_h__1_72_);
v___x_85_ = lean_apply_3(v_h__2_73_, v_x_70_, v_x_71_, lean_box(0));
return v___x_85_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_addOK_match__1_splitter___redArg(lean_object* v_x_86_, lean_object* v_h__1_87_, lean_object* v_h__2_88_){
_start:
{
if (lean_obj_tag(v_x_86_) == 1)
{
lean_object* v_tail_89_; 
v_tail_89_ = lean_ctor_get(v_x_86_, 1);
if (lean_obj_tag(v_tail_89_) == 1)
{
lean_object* v_head_90_; lean_object* v_head_91_; lean_object* v_tail_92_; lean_object* v___x_93_; 
lean_inc_ref(v_tail_89_);
lean_dec(v_h__2_88_);
v_head_90_ = lean_ctor_get(v_x_86_, 0);
lean_inc(v_head_90_);
lean_dec_ref_known(v_x_86_, 2);
v_head_91_ = lean_ctor_get(v_tail_89_, 0);
lean_inc(v_head_91_);
v_tail_92_ = lean_ctor_get(v_tail_89_, 1);
lean_inc(v_tail_92_);
lean_dec_ref_known(v_tail_89_, 2);
v___x_93_ = lean_apply_3(v_h__1_87_, v_head_90_, v_head_91_, v_tail_92_);
return v___x_93_;
}
else
{
lean_object* v___x_94_; 
lean_dec(v_h__1_87_);
v___x_94_ = lean_apply_2(v_h__2_88_, v_x_86_, lean_box(0));
return v___x_94_;
}
}
else
{
lean_object* v___x_95_; 
lean_dec(v_h__1_87_);
v___x_95_ = lean_apply_2(v_h__2_88_, v_x_86_, lean_box(0));
return v___x_95_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_addOK_match__1_splitter(lean_object* v_motive_96_, lean_object* v_x_97_, lean_object* v_h__1_98_, lean_object* v_h__2_99_){
_start:
{
if (lean_obj_tag(v_x_97_) == 1)
{
lean_object* v_tail_100_; 
v_tail_100_ = lean_ctor_get(v_x_97_, 1);
if (lean_obj_tag(v_tail_100_) == 1)
{
lean_object* v_head_101_; lean_object* v_head_102_; lean_object* v_tail_103_; lean_object* v___x_104_; 
lean_inc_ref(v_tail_100_);
lean_dec(v_h__2_99_);
v_head_101_ = lean_ctor_get(v_x_97_, 0);
lean_inc(v_head_101_);
lean_dec_ref_known(v_x_97_, 2);
v_head_102_ = lean_ctor_get(v_tail_100_, 0);
lean_inc(v_head_102_);
v_tail_103_ = lean_ctor_get(v_tail_100_, 1);
lean_inc(v_tail_103_);
lean_dec_ref_known(v_tail_100_, 2);
v___x_104_ = lean_apply_3(v_h__1_98_, v_head_101_, v_head_102_, v_tail_103_);
return v___x_104_;
}
else
{
lean_object* v___x_105_; 
lean_dec(v_h__1_98_);
v___x_105_ = lean_apply_2(v_h__2_99_, v_x_97_, lean_box(0));
return v___x_105_;
}
}
else
{
lean_object* v___x_106_; 
lean_dec(v_h__1_98_);
v___x_106_ = lean_apply_2(v_h__2_99_, v_x_97_, lean_box(0));
return v___x_106_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_nodeRun_match__1_splitter___redArg(lean_object* v_x_107_, lean_object* v_x_108_, lean_object* v_h__1_109_, lean_object* v_h__2_110_){
_start:
{
if (lean_obj_tag(v_x_107_) == 1)
{
if (lean_obj_tag(v_x_108_) == 1)
{
lean_object* v_a_111_; lean_object* v_a_112_; lean_object* v_fst_113_; lean_object* v_snd_114_; lean_object* v_fst_115_; lean_object* v_snd_116_; lean_object* v_snd_117_; lean_object* v_fst_118_; lean_object* v_fst_119_; lean_object* v_snd_120_; lean_object* v___x_121_; 
v_a_111_ = lean_ctor_get(v_x_107_, 0);
lean_inc(v_a_111_);
lean_dec_ref_known(v_x_107_, 1);
lean_dec(v_h__2_110_);
v_a_112_ = lean_ctor_get(v_x_108_, 0);
lean_inc(v_a_112_);
lean_dec_ref_known(v_x_108_, 1);
v_fst_113_ = lean_ctor_get(v_a_112_, 0);
lean_inc(v_fst_113_);
v_snd_114_ = lean_ctor_get(v_fst_113_, 1);
lean_inc(v_snd_114_);
v_fst_115_ = lean_ctor_get(v_a_111_, 0);
lean_inc(v_fst_115_);
v_snd_116_ = lean_ctor_get(v_a_111_, 1);
lean_inc(v_snd_116_);
lean_dec(v_a_111_);
v_snd_117_ = lean_ctor_get(v_a_112_, 1);
lean_inc(v_snd_117_);
lean_dec(v_a_112_);
v_fst_118_ = lean_ctor_get(v_fst_113_, 0);
lean_inc(v_fst_118_);
lean_dec(v_fst_113_);
v_fst_119_ = lean_ctor_get(v_snd_114_, 0);
lean_inc(v_fst_119_);
v_snd_120_ = lean_ctor_get(v_snd_114_, 1);
lean_inc(v_snd_120_);
lean_dec(v_snd_114_);
v___x_121_ = lean_apply_6(v_h__1_109_, v_fst_115_, v_snd_116_, v_fst_118_, v_fst_119_, v_snd_120_, v_snd_117_);
return v___x_121_;
}
else
{
lean_object* v___x_122_; 
lean_dec(v_h__1_109_);
v___x_122_ = lean_apply_3(v_h__2_110_, v_x_107_, v_x_108_, lean_box(0));
return v___x_122_;
}
}
else
{
lean_object* v___x_123_; 
lean_dec(v_h__1_109_);
v___x_123_ = lean_apply_3(v_h__2_110_, v_x_107_, v_x_108_, lean_box(0));
return v___x_123_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Lower_0__TensorEngine_Rules_nodeRun_match__1_splitter(lean_object* v_motive_124_, lean_object* v_x_125_, lean_object* v_x_126_, lean_object* v_h__1_127_, lean_object* v_h__2_128_){
_start:
{
if (lean_obj_tag(v_x_125_) == 1)
{
if (lean_obj_tag(v_x_126_) == 1)
{
lean_object* v_a_129_; lean_object* v_a_130_; lean_object* v_fst_131_; lean_object* v_snd_132_; lean_object* v_fst_133_; lean_object* v_snd_134_; lean_object* v_snd_135_; lean_object* v_fst_136_; lean_object* v_fst_137_; lean_object* v_snd_138_; lean_object* v___x_139_; 
v_a_129_ = lean_ctor_get(v_x_125_, 0);
lean_inc(v_a_129_);
lean_dec_ref_known(v_x_125_, 1);
lean_dec(v_h__2_128_);
v_a_130_ = lean_ctor_get(v_x_126_, 0);
lean_inc(v_a_130_);
lean_dec_ref_known(v_x_126_, 1);
v_fst_131_ = lean_ctor_get(v_a_130_, 0);
lean_inc(v_fst_131_);
v_snd_132_ = lean_ctor_get(v_fst_131_, 1);
lean_inc(v_snd_132_);
v_fst_133_ = lean_ctor_get(v_a_129_, 0);
lean_inc(v_fst_133_);
v_snd_134_ = lean_ctor_get(v_a_129_, 1);
lean_inc(v_snd_134_);
lean_dec(v_a_129_);
v_snd_135_ = lean_ctor_get(v_a_130_, 1);
lean_inc(v_snd_135_);
lean_dec(v_a_130_);
v_fst_136_ = lean_ctor_get(v_fst_131_, 0);
lean_inc(v_fst_136_);
lean_dec(v_fst_131_);
v_fst_137_ = lean_ctor_get(v_snd_132_, 0);
lean_inc(v_fst_137_);
v_snd_138_ = lean_ctor_get(v_snd_132_, 1);
lean_inc(v_snd_138_);
lean_dec(v_snd_132_);
v___x_139_ = lean_apply_6(v_h__1_127_, v_fst_133_, v_snd_134_, v_fst_136_, v_fst_137_, v_snd_138_, v_snd_135_);
return v___x_139_;
}
else
{
lean_object* v___x_140_; 
lean_dec(v_h__1_127_);
v___x_140_ = lean_apply_3(v_h__2_128_, v_x_125_, v_x_126_, lean_box(0));
return v___x_140_;
}
}
else
{
lean_object* v___x_141_; 
lean_dec(v_h__1_127_);
v___x_141_ = lean_apply_3(v_h__2_128_, v_x_125_, v_x_126_, lean_box(0));
return v___x_141_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LowerRule(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Sweep(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Lower(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LowerRule(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Sweep(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
