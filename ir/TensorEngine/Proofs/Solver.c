// Lean compiler output
// Module: TensorEngine.Proofs.Solver
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Generated.Solver public import TensorEngine.Proofs.Solver.AttentionScaledAdam public import TensorEngine.Proofs.Solver.AttentionUnitScoresAdam public import TensorEngine.Proofs.Solver.DeepGqaAdam public import TensorEngine.Proofs.Solver.DeepTiedAdam public import TensorEngine.Proofs.Solver.DeepTransformerAdam public import TensorEngine.Proofs.Solver.MlpAdam public import TensorEngine.Proofs.Solver.MlpMuon public import TensorEngine.Proofs.Solver.MlpPositionsAdam public import TensorEngine.Proofs.Solver.MlpSgd public import TensorEngine.Proofs.Solver.NgptAdam public import TensorEngine.Proofs.Solver.PrenormTanhHalfSgd public import TensorEngine.Proofs.Solver.TransformerAdam public import TensorEngine.Proofs.Solver.AttentionUnitScoresAdam public import TensorEngine.Proofs.Solver.AdapterPinnedAdam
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
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_stepsOk_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_stepsOk_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_LexLEReal_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_LexLEReal_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_lexLE_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_lexLE_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__5_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__5_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__5_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__5_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__3_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__3_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_leavesLE_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_leavesLE_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_leavesLE_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_leavesLE_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchCheck_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchCheck_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_proofOk_match__3_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_proofOk_match__3_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_proofOk_match__3_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_proofOk_match__3_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_proofOk_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_proofOk_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_lexOk_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_lexOk_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_envelopeOk_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_envelopeOk_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_stepsOk_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_x_2_, lean_object* v_h__1_3_, lean_object* v_h__2_4_){
_start:
{
if (lean_obj_tag(v_x_2_) == 0)
{
lean_object* v___x_5_; 
lean_dec(v_h__2_4_);
v___x_5_ = lean_apply_1(v_h__1_3_, v_x_1_);
return v___x_5_;
}
else
{
lean_object* v_head_6_; lean_object* v_tail_7_; lean_object* v___x_8_; 
lean_dec(v_h__1_3_);
v_head_6_ = lean_ctor_get(v_x_2_, 0);
lean_inc(v_head_6_);
v_tail_7_ = lean_ctor_get(v_x_2_, 1);
lean_inc(v_tail_7_);
lean_dec_ref_known(v_x_2_, 2);
v___x_8_ = lean_apply_3(v_h__2_4_, v_x_1_, v_head_6_, v_tail_7_);
return v___x_8_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_stepsOk_match__1_splitter(lean_object* v_motive_9_, lean_object* v_x_10_, lean_object* v_x_11_, lean_object* v_h__1_12_, lean_object* v_h__2_13_){
_start:
{
if (lean_obj_tag(v_x_11_) == 0)
{
lean_object* v___x_14_; 
lean_dec(v_h__2_13_);
v___x_14_ = lean_apply_1(v_h__1_12_, v_x_10_);
return v___x_14_;
}
else
{
lean_object* v_head_15_; lean_object* v_tail_16_; lean_object* v___x_17_; 
lean_dec(v_h__1_12_);
v_head_15_ = lean_ctor_get(v_x_11_, 0);
lean_inc(v_head_15_);
v_tail_16_ = lean_ctor_get(v_x_11_, 1);
lean_inc(v_tail_16_);
lean_dec_ref_known(v_x_11_, 2);
v___x_17_ = lean_apply_3(v_h__2_13_, v_x_10_, v_head_15_, v_tail_16_);
return v___x_17_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_LexLEReal_match__1_splitter___redArg(lean_object* v_x_18_, lean_object* v_x_19_, lean_object* v_x_20_, lean_object* v_h__1_21_, lean_object* v_h__2_22_){
_start:
{
if (lean_obj_tag(v_x_18_) == 0)
{
lean_object* v___x_23_; 
lean_dec(v_h__2_22_);
v___x_23_ = lean_apply_2(v_h__1_21_, v_x_19_, v_x_20_);
return v___x_23_;
}
else
{
lean_object* v_head_24_; lean_object* v_tail_25_; lean_object* v___x_26_; 
lean_dec(v_h__1_21_);
v_head_24_ = lean_ctor_get(v_x_18_, 0);
lean_inc(v_head_24_);
v_tail_25_ = lean_ctor_get(v_x_18_, 1);
lean_inc(v_tail_25_);
lean_dec_ref_known(v_x_18_, 2);
v___x_26_ = lean_apply_4(v_h__2_22_, v_head_24_, v_tail_25_, v_x_19_, v_x_20_);
return v___x_26_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_LexLEReal_match__1_splitter(lean_object* v_motive_27_, lean_object* v_x_28_, lean_object* v_x_29_, lean_object* v_x_30_, lean_object* v_h__1_31_, lean_object* v_h__2_32_){
_start:
{
if (lean_obj_tag(v_x_28_) == 0)
{
lean_object* v___x_33_; 
lean_dec(v_h__2_32_);
v___x_33_ = lean_apply_2(v_h__1_31_, v_x_29_, v_x_30_);
return v___x_33_;
}
else
{
lean_object* v_head_34_; lean_object* v_tail_35_; lean_object* v___x_36_; 
lean_dec(v_h__1_31_);
v_head_34_ = lean_ctor_get(v_x_28_, 0);
lean_inc(v_head_34_);
v_tail_35_ = lean_ctor_get(v_x_28_, 1);
lean_inc(v_tail_35_);
lean_dec_ref_known(v_x_28_, 2);
v___x_36_ = lean_apply_4(v_h__2_32_, v_head_34_, v_tail_35_, v_x_29_, v_x_30_);
return v___x_36_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_lexLE_match__1_splitter___redArg(lean_object* v_order_37_, lean_object* v_h__1_38_, lean_object* v_h__2_39_){
_start:
{
if (lean_obj_tag(v_order_37_) == 0)
{
lean_object* v___x_40_; lean_object* v___x_41_; 
lean_dec(v_h__2_39_);
v___x_40_ = lean_box(0);
v___x_41_ = lean_apply_1(v_h__1_38_, v___x_40_);
return v___x_41_;
}
else
{
lean_object* v_head_42_; lean_object* v_tail_43_; lean_object* v___x_44_; 
lean_dec(v_h__1_38_);
v_head_42_ = lean_ctor_get(v_order_37_, 0);
lean_inc(v_head_42_);
v_tail_43_ = lean_ctor_get(v_order_37_, 1);
lean_inc(v_tail_43_);
lean_dec_ref_known(v_order_37_, 2);
v___x_44_ = lean_apply_2(v_h__2_39_, v_head_42_, v_tail_43_);
return v___x_44_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_lexLE_match__1_splitter(lean_object* v_motive_45_, lean_object* v_order_46_, lean_object* v_h__1_47_, lean_object* v_h__2_48_){
_start:
{
if (lean_obj_tag(v_order_46_) == 0)
{
lean_object* v___x_49_; lean_object* v___x_50_; 
lean_dec(v_h__2_48_);
v___x_49_ = lean_box(0);
v___x_50_ = lean_apply_1(v_h__1_47_, v___x_49_);
return v___x_50_;
}
else
{
lean_object* v_head_51_; lean_object* v_tail_52_; lean_object* v___x_53_; 
lean_dec(v_h__1_47_);
v_head_51_ = lean_ctor_get(v_order_46_, 0);
lean_inc(v_head_51_);
v_tail_52_ = lean_ctor_get(v_order_46_, 1);
lean_inc(v_tail_52_);
lean_dec_ref_known(v_order_46_, 2);
v___x_53_ = lean_apply_2(v_h__2_48_, v_head_51_, v_tail_52_);
return v___x_53_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__5_splitter___redArg(lean_object* v_x_54_, lean_object* v_x_55_, lean_object* v_x_56_, lean_object* v_x_57_, lean_object* v_x_58_, lean_object* v_h__1_59_, lean_object* v_h__2_60_, lean_object* v_h__3_61_){
_start:
{
lean_object* v_zero_62_; uint8_t v_isZero_63_; 
v_zero_62_ = lean_unsigned_to_nat(0u);
v_isZero_63_ = lean_nat_dec_eq(v_x_54_, v_zero_62_);
if (v_isZero_63_ == 1)
{
lean_object* v___x_64_; 
lean_dec(v_h__3_61_);
lean_dec(v_h__2_60_);
v___x_64_ = lean_apply_4(v_h__1_59_, v_x_55_, v_x_56_, v_x_57_, v_x_58_);
return v___x_64_;
}
else
{
lean_object* v_one_65_; lean_object* v_n_66_; 
lean_dec(v_h__1_59_);
v_one_65_ = lean_unsigned_to_nat(1u);
v_n_66_ = lean_nat_sub(v_x_54_, v_one_65_);
if (lean_obj_tag(v_x_58_) == 0)
{
lean_object* v_certificate_67_; lean_object* v___x_68_; 
lean_dec(v_h__3_61_);
v_certificate_67_ = lean_ctor_get(v_x_58_, 0);
lean_inc_ref(v_certificate_67_);
lean_dec_ref_known(v_x_58_, 1);
v___x_68_ = lean_apply_5(v_h__2_60_, v_n_66_, v_x_55_, v_x_56_, v_x_57_, v_certificate_67_);
return v___x_68_;
}
else
{
lean_object* v_disjunction_69_; lean_object* v_children_70_; lean_object* v___x_71_; 
lean_dec(v_h__2_60_);
v_disjunction_69_ = lean_ctor_get(v_x_58_, 0);
lean_inc(v_disjunction_69_);
v_children_70_ = lean_ctor_get(v_x_58_, 1);
lean_inc(v_children_70_);
lean_dec_ref_known(v_x_58_, 2);
v___x_71_ = lean_apply_6(v_h__3_61_, v_n_66_, v_x_55_, v_x_56_, v_x_57_, v_disjunction_69_, v_children_70_);
return v___x_71_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__5_splitter___redArg___boxed(lean_object* v_x_72_, lean_object* v_x_73_, lean_object* v_x_74_, lean_object* v_x_75_, lean_object* v_x_76_, lean_object* v_h__1_77_, lean_object* v_h__2_78_, lean_object* v_h__3_79_){
_start:
{
lean_object* v_res_80_; 
v_res_80_ = lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__5_splitter___redArg(v_x_72_, v_x_73_, v_x_74_, v_x_75_, v_x_76_, v_h__1_77_, v_h__2_78_, v_h__3_79_);
lean_dec(v_x_72_);
return v_res_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__5_splitter(lean_object* v_motive_81_, lean_object* v_x_82_, lean_object* v_x_83_, lean_object* v_x_84_, lean_object* v_x_85_, lean_object* v_x_86_, lean_object* v_h__1_87_, lean_object* v_h__2_88_, lean_object* v_h__3_89_){
_start:
{
lean_object* v_zero_90_; uint8_t v_isZero_91_; 
v_zero_90_ = lean_unsigned_to_nat(0u);
v_isZero_91_ = lean_nat_dec_eq(v_x_82_, v_zero_90_);
if (v_isZero_91_ == 1)
{
lean_object* v___x_92_; 
lean_dec(v_h__3_89_);
lean_dec(v_h__2_88_);
v___x_92_ = lean_apply_4(v_h__1_87_, v_x_83_, v_x_84_, v_x_85_, v_x_86_);
return v___x_92_;
}
else
{
lean_object* v_one_93_; lean_object* v_n_94_; 
lean_dec(v_h__1_87_);
v_one_93_ = lean_unsigned_to_nat(1u);
v_n_94_ = lean_nat_sub(v_x_82_, v_one_93_);
if (lean_obj_tag(v_x_86_) == 0)
{
lean_object* v_certificate_95_; lean_object* v___x_96_; 
lean_dec(v_h__3_89_);
v_certificate_95_ = lean_ctor_get(v_x_86_, 0);
lean_inc_ref(v_certificate_95_);
lean_dec_ref_known(v_x_86_, 1);
v___x_96_ = lean_apply_5(v_h__2_88_, v_n_94_, v_x_83_, v_x_84_, v_x_85_, v_certificate_95_);
return v___x_96_;
}
else
{
lean_object* v_disjunction_97_; lean_object* v_children_98_; lean_object* v___x_99_; 
lean_dec(v_h__2_88_);
v_disjunction_97_ = lean_ctor_get(v_x_86_, 0);
lean_inc(v_disjunction_97_);
v_children_98_ = lean_ctor_get(v_x_86_, 1);
lean_inc(v_children_98_);
lean_dec_ref_known(v_x_86_, 2);
v___x_99_ = lean_apply_6(v_h__3_89_, v_n_94_, v_x_83_, v_x_84_, v_x_85_, v_disjunction_97_, v_children_98_);
return v___x_99_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__5_splitter___boxed(lean_object* v_motive_100_, lean_object* v_x_101_, lean_object* v_x_102_, lean_object* v_x_103_, lean_object* v_x_104_, lean_object* v_x_105_, lean_object* v_h__1_106_, lean_object* v_h__2_107_, lean_object* v_h__3_108_){
_start:
{
lean_object* v_res_109_; 
v_res_109_ = lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__5_splitter(v_motive_100_, v_x_101_, v_x_102_, v_x_103_, v_x_104_, v_x_105_, v_h__1_106_, v_h__2_107_, v_h__3_108_);
lean_dec(v_x_101_);
return v_res_109_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__3_splitter___redArg(lean_object* v_x_110_, lean_object* v_h__1_111_, lean_object* v_h__2_112_){
_start:
{
if (lean_obj_tag(v_x_110_) == 0)
{
lean_object* v___x_113_; lean_object* v___x_114_; 
lean_dec(v_h__2_112_);
v___x_113_ = lean_box(0);
v___x_114_ = lean_apply_1(v_h__1_111_, v___x_113_);
return v___x_114_;
}
else
{
lean_object* v_val_115_; lean_object* v___x_116_; 
lean_dec(v_h__1_111_);
v_val_115_ = lean_ctor_get(v_x_110_, 0);
lean_inc(v_val_115_);
lean_dec_ref_known(v_x_110_, 1);
v___x_116_ = lean_apply_1(v_h__2_112_, v_val_115_);
return v___x_116_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__3_splitter(lean_object* v_motive_117_, lean_object* v_x_118_, lean_object* v_h__1_119_, lean_object* v_h__2_120_){
_start:
{
if (lean_obj_tag(v_x_118_) == 0)
{
lean_object* v___x_121_; lean_object* v___x_122_; 
lean_dec(v_h__2_120_);
v___x_121_ = lean_box(0);
v___x_122_ = lean_apply_1(v_h__1_119_, v___x_121_);
return v___x_122_;
}
else
{
lean_object* v_val_123_; lean_object* v___x_124_; 
lean_dec(v_h__1_119_);
v_val_123_ = lean_ctor_get(v_x_118_, 0);
lean_inc(v_val_123_);
lean_dec_ref_known(v_x_118_, 1);
v___x_124_ = lean_apply_1(v_h__2_120_, v_val_123_);
return v___x_124_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__1_splitter___redArg(lean_object* v_x_125_, lean_object* v_x_126_, lean_object* v_h__1_127_, lean_object* v_h__2_128_){
_start:
{
if (lean_obj_tag(v_x_125_) == 1)
{
if (lean_obj_tag(v_x_126_) == 1)
{
lean_object* v_val_129_; lean_object* v_val_130_; lean_object* v___x_131_; 
lean_dec(v_h__2_128_);
v_val_129_ = lean_ctor_get(v_x_125_, 0);
lean_inc(v_val_129_);
lean_dec_ref_known(v_x_125_, 1);
v_val_130_ = lean_ctor_get(v_x_126_, 0);
lean_inc(v_val_130_);
lean_dec_ref_known(v_x_126_, 1);
v___x_131_ = lean_apply_2(v_h__1_127_, v_val_129_, v_val_130_);
return v___x_131_;
}
else
{
lean_object* v___x_132_; 
lean_dec(v_h__1_127_);
v___x_132_ = lean_apply_3(v_h__2_128_, v_x_125_, v_x_126_, lean_box(0));
return v___x_132_;
}
}
else
{
lean_object* v___x_133_; 
lean_dec(v_h__1_127_);
v___x_133_ = lean_apply_3(v_h__2_128_, v_x_125_, v_x_126_, lean_box(0));
return v___x_133_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchTreeOk_match__1_splitter(lean_object* v_motive_134_, lean_object* v_x_135_, lean_object* v_x_136_, lean_object* v_h__1_137_, lean_object* v_h__2_138_){
_start:
{
if (lean_obj_tag(v_x_135_) == 1)
{
if (lean_obj_tag(v_x_136_) == 1)
{
lean_object* v_val_139_; lean_object* v_val_140_; lean_object* v___x_141_; 
lean_dec(v_h__2_138_);
v_val_139_ = lean_ctor_get(v_x_135_, 0);
lean_inc(v_val_139_);
lean_dec_ref_known(v_x_135_, 1);
v_val_140_ = lean_ctor_get(v_x_136_, 0);
lean_inc(v_val_140_);
lean_dec_ref_known(v_x_136_, 1);
v___x_141_ = lean_apply_2(v_h__1_137_, v_val_139_, v_val_140_);
return v___x_141_;
}
else
{
lean_object* v___x_142_; 
lean_dec(v_h__1_137_);
v___x_142_ = lean_apply_3(v_h__2_138_, v_x_135_, v_x_136_, lean_box(0));
return v___x_142_;
}
}
else
{
lean_object* v___x_143_; 
lean_dec(v_h__1_137_);
v___x_143_ = lean_apply_3(v_h__2_138_, v_x_135_, v_x_136_, lean_box(0));
return v___x_143_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_leavesLE_match__1_splitter___redArg(lean_object* v_x_144_, lean_object* v_x_145_, lean_object* v_h__1_146_, lean_object* v_h__2_147_, lean_object* v_h__3_148_){
_start:
{
lean_object* v_zero_149_; uint8_t v_isZero_150_; 
v_zero_149_ = lean_unsigned_to_nat(0u);
v_isZero_150_ = lean_nat_dec_eq(v_x_144_, v_zero_149_);
if (v_isZero_150_ == 1)
{
lean_object* v___x_151_; 
lean_dec(v_h__3_148_);
lean_dec(v_h__2_147_);
v___x_151_ = lean_apply_1(v_h__1_146_, v_x_145_);
return v___x_151_;
}
else
{
lean_object* v_one_152_; lean_object* v_n_153_; 
lean_dec(v_h__1_146_);
v_one_152_ = lean_unsigned_to_nat(1u);
v_n_153_ = lean_nat_sub(v_x_144_, v_one_152_);
if (lean_obj_tag(v_x_145_) == 0)
{
lean_object* v_certificate_154_; lean_object* v___x_155_; 
lean_dec(v_h__3_148_);
v_certificate_154_ = lean_ctor_get(v_x_145_, 0);
lean_inc_ref(v_certificate_154_);
lean_dec_ref_known(v_x_145_, 1);
v___x_155_ = lean_apply_2(v_h__2_147_, v_n_153_, v_certificate_154_);
return v___x_155_;
}
else
{
lean_object* v_disjunction_156_; lean_object* v_children_157_; lean_object* v___x_158_; 
lean_dec(v_h__2_147_);
v_disjunction_156_ = lean_ctor_get(v_x_145_, 0);
lean_inc(v_disjunction_156_);
v_children_157_ = lean_ctor_get(v_x_145_, 1);
lean_inc(v_children_157_);
lean_dec_ref_known(v_x_145_, 2);
v___x_158_ = lean_apply_3(v_h__3_148_, v_n_153_, v_disjunction_156_, v_children_157_);
return v___x_158_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_leavesLE_match__1_splitter___redArg___boxed(lean_object* v_x_159_, lean_object* v_x_160_, lean_object* v_h__1_161_, lean_object* v_h__2_162_, lean_object* v_h__3_163_){
_start:
{
lean_object* v_res_164_; 
v_res_164_ = lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_leavesLE_match__1_splitter___redArg(v_x_159_, v_x_160_, v_h__1_161_, v_h__2_162_, v_h__3_163_);
lean_dec(v_x_159_);
return v_res_164_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_leavesLE_match__1_splitter(lean_object* v_motive_165_, lean_object* v_x_166_, lean_object* v_x_167_, lean_object* v_h__1_168_, lean_object* v_h__2_169_, lean_object* v_h__3_170_){
_start:
{
lean_object* v_zero_171_; uint8_t v_isZero_172_; 
v_zero_171_ = lean_unsigned_to_nat(0u);
v_isZero_172_ = lean_nat_dec_eq(v_x_166_, v_zero_171_);
if (v_isZero_172_ == 1)
{
lean_object* v___x_173_; 
lean_dec(v_h__3_170_);
lean_dec(v_h__2_169_);
v___x_173_ = lean_apply_1(v_h__1_168_, v_x_167_);
return v___x_173_;
}
else
{
lean_object* v_one_174_; lean_object* v_n_175_; 
lean_dec(v_h__1_168_);
v_one_174_ = lean_unsigned_to_nat(1u);
v_n_175_ = lean_nat_sub(v_x_166_, v_one_174_);
if (lean_obj_tag(v_x_167_) == 0)
{
lean_object* v_certificate_176_; lean_object* v___x_177_; 
lean_dec(v_h__3_170_);
v_certificate_176_ = lean_ctor_get(v_x_167_, 0);
lean_inc_ref(v_certificate_176_);
lean_dec_ref_known(v_x_167_, 1);
v___x_177_ = lean_apply_2(v_h__2_169_, v_n_175_, v_certificate_176_);
return v___x_177_;
}
else
{
lean_object* v_disjunction_178_; lean_object* v_children_179_; lean_object* v___x_180_; 
lean_dec(v_h__2_169_);
v_disjunction_178_ = lean_ctor_get(v_x_167_, 0);
lean_inc(v_disjunction_178_);
v_children_179_ = lean_ctor_get(v_x_167_, 1);
lean_inc(v_children_179_);
lean_dec_ref_known(v_x_167_, 2);
v___x_180_ = lean_apply_3(v_h__3_170_, v_n_175_, v_disjunction_178_, v_children_179_);
return v___x_180_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_leavesLE_match__1_splitter___boxed(lean_object* v_motive_181_, lean_object* v_x_182_, lean_object* v_x_183_, lean_object* v_h__1_184_, lean_object* v_h__2_185_, lean_object* v_h__3_186_){
_start:
{
lean_object* v_res_187_; 
v_res_187_ = lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_leavesLE_match__1_splitter(v_motive_181_, v_x_182_, v_x_183_, v_h__1_184_, v_h__2_185_, v_h__3_186_);
lean_dec(v_x_182_);
return v_res_187_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchCheck_match__1_splitter___redArg(lean_object* v_x_188_, lean_object* v_h__1_189_, lean_object* v_h__2_190_){
_start:
{
if (lean_obj_tag(v_x_188_) == 0)
{
lean_object* v___x_191_; lean_object* v___x_192_; 
lean_dec(v_h__2_190_);
v___x_191_ = lean_box(0);
v___x_192_ = lean_apply_1(v_h__1_189_, v___x_191_);
return v___x_192_;
}
else
{
lean_object* v_val_193_; lean_object* v___x_194_; 
lean_dec(v_h__1_189_);
v_val_193_ = lean_ctor_get(v_x_188_, 0);
lean_inc(v_val_193_);
lean_dec_ref_known(v_x_188_, 1);
v___x_194_ = lean_apply_1(v_h__2_190_, v_val_193_);
return v___x_194_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_searchCheck_match__1_splitter(lean_object* v_motive_195_, lean_object* v_x_196_, lean_object* v_h__1_197_, lean_object* v_h__2_198_){
_start:
{
if (lean_obj_tag(v_x_196_) == 0)
{
lean_object* v___x_199_; lean_object* v___x_200_; 
lean_dec(v_h__2_198_);
v___x_199_ = lean_box(0);
v___x_200_ = lean_apply_1(v_h__1_197_, v___x_199_);
return v___x_200_;
}
else
{
lean_object* v_val_201_; lean_object* v___x_202_; 
lean_dec(v_h__1_197_);
v_val_201_ = lean_ctor_get(v_x_196_, 0);
lean_inc(v_val_201_);
lean_dec_ref_known(v_x_196_, 1);
v___x_202_ = lean_apply_1(v_h__2_198_, v_val_201_);
return v___x_202_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_proofOk_match__3_splitter___redArg(lean_object* v_x_203_, lean_object* v_x_204_, lean_object* v_x_205_, lean_object* v_h__1_206_, lean_object* v_h__2_207_, lean_object* v_h__3_208_, lean_object* v_h__4_209_){
_start:
{
lean_object* v_zero_210_; uint8_t v_isZero_211_; 
v_zero_210_ = lean_unsigned_to_nat(0u);
v_isZero_211_ = lean_nat_dec_eq(v_x_203_, v_zero_210_);
if (v_isZero_211_ == 1)
{
lean_object* v___x_212_; 
lean_dec(v_h__4_209_);
lean_dec(v_h__3_208_);
lean_dec(v_h__2_207_);
v___x_212_ = lean_apply_2(v_h__1_206_, v_x_204_, v_x_205_);
return v___x_212_;
}
else
{
lean_object* v_one_213_; lean_object* v_n_214_; 
lean_dec(v_h__1_206_);
v_one_213_ = lean_unsigned_to_nat(1u);
v_n_214_ = lean_nat_sub(v_x_203_, v_one_213_);
switch(lean_obj_tag(v_x_205_))
{
case 0:
{
lean_object* v_dual_215_; lean_object* v___x_216_; 
lean_dec(v_h__4_209_);
lean_dec(v_h__3_208_);
v_dual_215_ = lean_ctor_get(v_x_205_, 0);
lean_inc(v_dual_215_);
lean_dec_ref_known(v_x_205_, 1);
v___x_216_ = lean_apply_3(v_h__2_207_, v_n_214_, v_x_204_, v_dual_215_);
return v___x_216_;
}
case 1:
{
lean_object* v_dual_217_; lean_object* v___x_218_; 
lean_dec(v_h__4_209_);
lean_dec(v_h__2_207_);
v_dual_217_ = lean_ctor_get(v_x_205_, 0);
lean_inc(v_dual_217_);
lean_dec_ref_known(v_x_205_, 1);
v___x_218_ = lean_apply_3(v_h__3_208_, v_n_214_, v_x_204_, v_dual_217_);
return v___x_218_;
}
default: 
{
lean_object* v_disj_219_; lean_object* v_children_220_; lean_object* v___x_221_; 
lean_dec(v_h__3_208_);
lean_dec(v_h__2_207_);
v_disj_219_ = lean_ctor_get(v_x_205_, 0);
lean_inc(v_disj_219_);
v_children_220_ = lean_ctor_get(v_x_205_, 1);
lean_inc(v_children_220_);
lean_dec_ref_known(v_x_205_, 2);
v___x_221_ = lean_apply_4(v_h__4_209_, v_n_214_, v_x_204_, v_disj_219_, v_children_220_);
return v___x_221_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_proofOk_match__3_splitter___redArg___boxed(lean_object* v_x_222_, lean_object* v_x_223_, lean_object* v_x_224_, lean_object* v_h__1_225_, lean_object* v_h__2_226_, lean_object* v_h__3_227_, lean_object* v_h__4_228_){
_start:
{
lean_object* v_res_229_; 
v_res_229_ = lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_proofOk_match__3_splitter___redArg(v_x_222_, v_x_223_, v_x_224_, v_h__1_225_, v_h__2_226_, v_h__3_227_, v_h__4_228_);
lean_dec(v_x_222_);
return v_res_229_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_proofOk_match__3_splitter(lean_object* v_motive_230_, lean_object* v_x_231_, lean_object* v_x_232_, lean_object* v_x_233_, lean_object* v_h__1_234_, lean_object* v_h__2_235_, lean_object* v_h__3_236_, lean_object* v_h__4_237_){
_start:
{
lean_object* v_zero_238_; uint8_t v_isZero_239_; 
v_zero_238_ = lean_unsigned_to_nat(0u);
v_isZero_239_ = lean_nat_dec_eq(v_x_231_, v_zero_238_);
if (v_isZero_239_ == 1)
{
lean_object* v___x_240_; 
lean_dec(v_h__4_237_);
lean_dec(v_h__3_236_);
lean_dec(v_h__2_235_);
v___x_240_ = lean_apply_2(v_h__1_234_, v_x_232_, v_x_233_);
return v___x_240_;
}
else
{
lean_object* v_one_241_; lean_object* v_n_242_; 
lean_dec(v_h__1_234_);
v_one_241_ = lean_unsigned_to_nat(1u);
v_n_242_ = lean_nat_sub(v_x_231_, v_one_241_);
switch(lean_obj_tag(v_x_233_))
{
case 0:
{
lean_object* v_dual_243_; lean_object* v___x_244_; 
lean_dec(v_h__4_237_);
lean_dec(v_h__3_236_);
v_dual_243_ = lean_ctor_get(v_x_233_, 0);
lean_inc(v_dual_243_);
lean_dec_ref_known(v_x_233_, 1);
v___x_244_ = lean_apply_3(v_h__2_235_, v_n_242_, v_x_232_, v_dual_243_);
return v___x_244_;
}
case 1:
{
lean_object* v_dual_245_; lean_object* v___x_246_; 
lean_dec(v_h__4_237_);
lean_dec(v_h__2_235_);
v_dual_245_ = lean_ctor_get(v_x_233_, 0);
lean_inc(v_dual_245_);
lean_dec_ref_known(v_x_233_, 1);
v___x_246_ = lean_apply_3(v_h__3_236_, v_n_242_, v_x_232_, v_dual_245_);
return v___x_246_;
}
default: 
{
lean_object* v_disj_247_; lean_object* v_children_248_; lean_object* v___x_249_; 
lean_dec(v_h__3_236_);
lean_dec(v_h__2_235_);
v_disj_247_ = lean_ctor_get(v_x_233_, 0);
lean_inc(v_disj_247_);
v_children_248_ = lean_ctor_get(v_x_233_, 1);
lean_inc(v_children_248_);
lean_dec_ref_known(v_x_233_, 2);
v___x_249_ = lean_apply_4(v_h__4_237_, v_n_242_, v_x_232_, v_disj_247_, v_children_248_);
return v___x_249_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_proofOk_match__3_splitter___boxed(lean_object* v_motive_250_, lean_object* v_x_251_, lean_object* v_x_252_, lean_object* v_x_253_, lean_object* v_h__1_254_, lean_object* v_h__2_255_, lean_object* v_h__3_256_, lean_object* v_h__4_257_){
_start:
{
lean_object* v_res_258_; 
v_res_258_ = lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_proofOk_match__3_splitter(v_motive_250_, v_x_251_, v_x_252_, v_x_253_, v_h__1_254_, v_h__2_255_, v_h__3_256_, v_h__4_257_);
lean_dec(v_x_251_);
return v_res_258_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_proofOk_match__1_splitter___redArg(lean_object* v_x_259_, lean_object* v_x_260_, lean_object* v_h__1_261_, lean_object* v_h__2_262_){
_start:
{
if (lean_obj_tag(v_x_259_) == 1)
{
if (lean_obj_tag(v_x_260_) == 1)
{
lean_object* v_val_263_; lean_object* v_val_264_; lean_object* v___x_265_; 
lean_dec(v_h__2_262_);
v_val_263_ = lean_ctor_get(v_x_259_, 0);
lean_inc(v_val_263_);
lean_dec_ref_known(v_x_259_, 1);
v_val_264_ = lean_ctor_get(v_x_260_, 0);
lean_inc(v_val_264_);
lean_dec_ref_known(v_x_260_, 1);
v___x_265_ = lean_apply_2(v_h__1_261_, v_val_263_, v_val_264_);
return v___x_265_;
}
else
{
lean_object* v___x_266_; 
lean_dec(v_h__1_261_);
v___x_266_ = lean_apply_3(v_h__2_262_, v_x_259_, v_x_260_, lean_box(0));
return v___x_266_;
}
}
else
{
lean_object* v___x_267_; 
lean_dec(v_h__1_261_);
v___x_267_ = lean_apply_3(v_h__2_262_, v_x_259_, v_x_260_, lean_box(0));
return v___x_267_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_proofOk_match__1_splitter(lean_object* v_motive_268_, lean_object* v_x_269_, lean_object* v_x_270_, lean_object* v_h__1_271_, lean_object* v_h__2_272_){
_start:
{
if (lean_obj_tag(v_x_269_) == 1)
{
if (lean_obj_tag(v_x_270_) == 1)
{
lean_object* v_val_273_; lean_object* v_val_274_; lean_object* v___x_275_; 
lean_dec(v_h__2_272_);
v_val_273_ = lean_ctor_get(v_x_269_, 0);
lean_inc(v_val_273_);
lean_dec_ref_known(v_x_269_, 1);
v_val_274_ = lean_ctor_get(v_x_270_, 0);
lean_inc(v_val_274_);
lean_dec_ref_known(v_x_270_, 1);
v___x_275_ = lean_apply_2(v_h__1_271_, v_val_273_, v_val_274_);
return v___x_275_;
}
else
{
lean_object* v___x_276_; 
lean_dec(v_h__1_271_);
v___x_276_ = lean_apply_3(v_h__2_272_, v_x_269_, v_x_270_, lean_box(0));
return v___x_276_;
}
}
else
{
lean_object* v___x_277_; 
lean_dec(v_h__1_271_);
v___x_277_ = lean_apply_3(v_h__2_272_, v_x_269_, v_x_270_, lean_box(0));
return v___x_277_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_lexOk_match__1_splitter___redArg(lean_object* v_x_278_, lean_object* v_x_279_, lean_object* v_h__1_280_, lean_object* v_h__2_281_){
_start:
{
if (lean_obj_tag(v_x_278_) == 1)
{
if (lean_obj_tag(v_x_279_) == 1)
{
lean_object* v_val_282_; lean_object* v_val_283_; lean_object* v___x_284_; 
lean_dec(v_h__2_281_);
v_val_282_ = lean_ctor_get(v_x_278_, 0);
lean_inc(v_val_282_);
lean_dec_ref_known(v_x_278_, 1);
v_val_283_ = lean_ctor_get(v_x_279_, 0);
lean_inc(v_val_283_);
lean_dec_ref_known(v_x_279_, 1);
v___x_284_ = lean_apply_2(v_h__1_280_, v_val_282_, v_val_283_);
return v___x_284_;
}
else
{
lean_object* v___x_285_; 
lean_dec(v_h__1_280_);
v___x_285_ = lean_apply_3(v_h__2_281_, v_x_278_, v_x_279_, lean_box(0));
return v___x_285_;
}
}
else
{
lean_object* v___x_286_; 
lean_dec(v_h__1_280_);
v___x_286_ = lean_apply_3(v_h__2_281_, v_x_278_, v_x_279_, lean_box(0));
return v___x_286_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_lexOk_match__1_splitter(lean_object* v_motive_287_, lean_object* v_x_288_, lean_object* v_x_289_, lean_object* v_h__1_290_, lean_object* v_h__2_291_){
_start:
{
if (lean_obj_tag(v_x_288_) == 1)
{
if (lean_obj_tag(v_x_289_) == 1)
{
lean_object* v_val_292_; lean_object* v_val_293_; lean_object* v___x_294_; 
lean_dec(v_h__2_291_);
v_val_292_ = lean_ctor_get(v_x_288_, 0);
lean_inc(v_val_292_);
lean_dec_ref_known(v_x_288_, 1);
v_val_293_ = lean_ctor_get(v_x_289_, 0);
lean_inc(v_val_293_);
lean_dec_ref_known(v_x_289_, 1);
v___x_294_ = lean_apply_2(v_h__1_290_, v_val_292_, v_val_293_);
return v___x_294_;
}
else
{
lean_object* v___x_295_; 
lean_dec(v_h__1_290_);
v___x_295_ = lean_apply_3(v_h__2_291_, v_x_288_, v_x_289_, lean_box(0));
return v___x_295_;
}
}
else
{
lean_object* v___x_296_; 
lean_dec(v_h__1_290_);
v___x_296_ = lean_apply_3(v_h__2_291_, v_x_288_, v_x_289_, lean_box(0));
return v___x_296_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_envelopeOk_match__1_splitter___redArg(lean_object* v_x_297_, lean_object* v_h__1_298_, lean_object* v_h__2_299_){
_start:
{
if (lean_obj_tag(v_x_297_) == 0)
{
lean_object* v___x_300_; lean_object* v___x_301_; 
lean_dec(v_h__1_298_);
v___x_300_ = lean_box(0);
v___x_301_ = lean_apply_1(v_h__2_299_, v___x_300_);
return v___x_301_;
}
else
{
lean_object* v_val_302_; lean_object* v___x_303_; 
lean_dec(v_h__2_299_);
v_val_302_ = lean_ctor_get(v_x_297_, 0);
lean_inc(v_val_302_);
lean_dec_ref_known(v_x_297_, 1);
v___x_303_ = lean_apply_1(v_h__1_298_, v_val_302_);
return v___x_303_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Solver_0__TensorEngine_Solver_envelopeOk_match__1_splitter(lean_object* v_motive_304_, lean_object* v_x_305_, lean_object* v_h__1_306_, lean_object* v_h__2_307_){
_start:
{
if (lean_obj_tag(v_x_305_) == 0)
{
lean_object* v___x_308_; lean_object* v___x_309_; 
lean_dec(v_h__1_306_);
v___x_308_ = lean_box(0);
v___x_309_ = lean_apply_1(v_h__2_307_, v___x_308_);
return v___x_309_;
}
else
{
lean_object* v_val_310_; lean_object* v___x_311_; 
lean_dec(v_h__2_307_);
v_val_310_ = lean_ctor_get(v_x_305_, 0);
lean_inc(v_val_310_);
lean_dec_ref_known(v_x_305_, 1);
v___x_311_ = lean_apply_1(v_h__1_306_, v_val_310_);
return v___x_311_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Generated_Solver(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_AttentionScaledAdam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_AttentionUnitScoresAdam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_DeepGqaAdam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_DeepTiedAdam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_DeepTransformerAdam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_MlpAdam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_MlpMuon(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_MlpPositionsAdam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_MlpSgd(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_NgptAdam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_PrenormTanhHalfSgd(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_TransformerAdam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_AttentionUnitScoresAdam(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver_AdapterPinnedAdam(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Solver(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Generated_Solver(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Solver_AttentionScaledAdam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Solver_AttentionUnitScoresAdam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Solver_DeepGqaAdam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Solver_DeepTiedAdam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Solver_DeepTransformerAdam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Solver_MlpAdam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Solver_MlpMuon(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Solver_MlpPositionsAdam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Solver_MlpSgd(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Solver_NgptAdam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Solver_PrenormTanhHalfSgd(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Solver_TransformerAdam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Solver_AttentionUnitScoresAdam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Solver_AdapterPinnedAdam(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
