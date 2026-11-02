// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.WitnessNet
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Common public import TensorEngine.Proofs.RuleCheck.LinkMlp2Basic public import TensorEngine.Proofs.RuleCheck.Witness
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
lean_object* lean_nat_mod(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_wA___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "width"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_wA___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_wA___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_wA___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_wA___closed__0_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_wA___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_wA___closed__1_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_wA = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_wA___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_wr(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_wr___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_Exp_get_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_Exp_get_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_wd0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_wd0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_wn3(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_wn3___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx1___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx2___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx2___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx3___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx3___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_linearChange_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_linearChange_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_linearChange_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_linearChange_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_stepIn_match__1_splitter___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_stepIn_match__1_splitter___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_stepIn_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_stepIn_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_wr(lean_object* v_x_6_){
_start:
{
lean_object* v___x_7_; 
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_wr___boxed(lean_object* v_x_8_){
_start:
{
lean_object* v_res_9_; 
v_res_9_ = lp_TensorEngine_TensorEngine_Rules_wr(v_x_8_);
lean_dec_ref(v_x_8_);
return v_res_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_Exp_get_match__1_splitter___redArg(lean_object* v_x_10_, lean_object* v_h__1_11_, lean_object* v_h__2_12_){
_start:
{
if (lean_obj_tag(v_x_10_) == 0)
{
lean_object* v___x_13_; lean_object* v___x_14_; 
lean_dec(v_h__1_11_);
v___x_13_ = lean_box(0);
v___x_14_ = lean_apply_1(v_h__2_12_, v___x_13_);
return v___x_14_;
}
else
{
lean_object* v_val_15_; lean_object* v___x_16_; 
lean_dec(v_h__2_12_);
v_val_15_ = lean_ctor_get(v_x_10_, 0);
lean_inc(v_val_15_);
lean_dec_ref_known(v_x_10_, 1);
v___x_16_ = lean_apply_1(v_h__1_11_, v_val_15_);
return v___x_16_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_Exp_get_match__1_splitter(lean_object* v_motive_17_, lean_object* v_x_18_, lean_object* v_h__1_19_, lean_object* v_h__2_20_){
_start:
{
if (lean_obj_tag(v_x_18_) == 0)
{
lean_object* v___x_21_; lean_object* v___x_22_; 
lean_dec(v_h__1_19_);
v___x_21_ = lean_box(0);
v___x_22_ = lean_apply_1(v_h__2_20_, v___x_21_);
return v___x_22_;
}
else
{
lean_object* v_val_23_; lean_object* v___x_24_; 
lean_dec(v_h__2_20_);
v_val_23_ = lean_ctor_get(v_x_18_, 0);
lean_inc(v_val_23_);
lean_dec_ref_known(v_x_18_, 1);
v___x_24_ = lean_apply_1(v_h__1_19_, v_val_23_);
return v___x_24_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_wd0(lean_object* v_x_25_){
_start:
{
lean_object* v___x_26_; 
v___x_26_ = lean_unsigned_to_nat(1u);
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_wd0___boxed(lean_object* v_x_27_){
_start:
{
lean_object* v_res_28_; 
v_res_28_ = lp_TensorEngine_TensorEngine_Rules_wd0(v_x_27_);
lean_dec(v_x_27_);
return v_res_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_wn3(lean_object* v_x_29_){
_start:
{
lean_object* v___x_30_; 
v___x_30_ = lean_unsigned_to_nat(1u);
return v___x_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_wn3___boxed(lean_object* v_x_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine_TensorEngine_Rules_wn3(v_x_31_);
lean_dec(v_x_31_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx1___redArg(lean_object* v_i_33_, lean_object* v_j_34_){
_start:
{
lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_35_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_35_, 0, v_i_33_);
lean_ctor_set(v___x_35_, 1, v_j_34_);
v___x_36_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_36_, 0, v___x_35_);
return v___x_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx1(lean_object* v_x_37_, lean_object* v_i_38_, lean_object* v_j_39_){
_start:
{
lean_object* v___x_40_; 
v___x_40_ = lp_TensorEngine_TensorEngine_Rules_idx1___redArg(v_i_38_, v_j_39_);
return v___x_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx1___boxed(lean_object* v_x_41_, lean_object* v_i_42_, lean_object* v_j_43_){
_start:
{
lean_object* v_res_44_; 
v_res_44_ = lp_TensorEngine_TensorEngine_Rules_idx1(v_x_41_, v_i_42_, v_j_43_);
lean_dec(v_x_41_);
return v_res_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx2___redArg(lean_object* v_i_45_, lean_object* v_j_46_){
_start:
{
lean_object* v___x_47_; lean_object* v___x_48_; lean_object* v___x_49_; 
v___x_47_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_47_, 0, v_i_45_);
lean_ctor_set(v___x_47_, 1, v_j_46_);
v___x_48_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_48_, 0, v___x_47_);
v___x_49_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_49_, 0, v___x_48_);
return v___x_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx2(lean_object* v_x_50_, lean_object* v_i_51_, lean_object* v_j_52_){
_start:
{
lean_object* v___x_53_; 
v___x_53_ = lp_TensorEngine_TensorEngine_Rules_idx2___redArg(v_i_51_, v_j_52_);
return v___x_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx2___boxed(lean_object* v_x_54_, lean_object* v_i_55_, lean_object* v_j_56_){
_start:
{
lean_object* v_res_57_; 
v_res_57_ = lp_TensorEngine_TensorEngine_Rules_idx2(v_x_54_, v_i_55_, v_j_56_);
lean_dec(v_x_54_);
return v_res_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx3___redArg(lean_object* v_i_58_, lean_object* v_j_59_){
_start:
{
lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; 
v___x_60_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_60_, 0, v_i_58_);
lean_ctor_set(v___x_60_, 1, v_j_59_);
v___x_61_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_61_, 0, v___x_60_);
v___x_62_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_62_, 0, v___x_61_);
return v___x_62_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx3(lean_object* v_x_63_, lean_object* v_i_64_, lean_object* v_j_65_){
_start:
{
lean_object* v___x_66_; 
v___x_66_ = lp_TensorEngine_TensorEngine_Rules_idx3___redArg(v_i_64_, v_j_65_);
return v___x_66_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_idx3___boxed(lean_object* v_x_67_, lean_object* v_i_68_, lean_object* v_j_69_){
_start:
{
lean_object* v_res_70_; 
v_res_70_ = lp_TensorEngine_TensorEngine_Rules_idx3(v_x_67_, v_i_68_, v_j_69_);
lean_dec(v_x_67_);
return v_res_70_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_linearChange_match__1_splitter___redArg(lean_object* v_x_71_, lean_object* v_h__1_72_, lean_object* v_h__2_73_, lean_object* v_h__3_74_){
_start:
{
lean_object* v_zero_75_; uint8_t v_isZero_76_; 
v_zero_75_ = lean_unsigned_to_nat(0u);
v_isZero_76_ = lean_nat_dec_eq(v_x_71_, v_zero_75_);
if (v_isZero_76_ == 1)
{
lean_object* v___x_77_; lean_object* v___x_78_; 
lean_dec(v_h__3_74_);
lean_dec(v_h__2_73_);
v___x_77_ = lean_box(0);
v___x_78_ = lean_apply_1(v_h__1_72_, v___x_77_);
return v___x_78_;
}
else
{
lean_object* v_one_79_; lean_object* v_n_80_; uint8_t v_isZero_81_; 
lean_dec(v_h__1_72_);
v_one_79_ = lean_unsigned_to_nat(1u);
v_n_80_ = lean_nat_sub(v_x_71_, v_one_79_);
v_isZero_81_ = lean_nat_dec_eq(v_n_80_, v_zero_75_);
if (v_isZero_81_ == 1)
{
lean_object* v___x_82_; lean_object* v___x_83_; 
lean_dec(v_n_80_);
lean_dec(v_h__3_74_);
v___x_82_ = lean_box(0);
v___x_83_ = lean_apply_1(v_h__2_73_, v___x_82_);
return v___x_83_;
}
else
{
lean_object* v_n_84_; uint8_t v_isZero_85_; lean_object* v___x_86_; lean_object* v___x_87_; 
lean_dec(v_h__2_73_);
v_n_84_ = lean_nat_sub(v_n_80_, v_one_79_);
lean_dec(v_n_80_);
v_isZero_85_ = lean_nat_dec_eq(v_n_84_, v_zero_75_);
lean_dec(v_n_84_);
v___x_86_ = lean_box(0);
v___x_87_ = lean_apply_1(v_h__3_74_, v___x_86_);
return v___x_87_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_linearChange_match__1_splitter___redArg___boxed(lean_object* v_x_88_, lean_object* v_h__1_89_, lean_object* v_h__2_90_, lean_object* v_h__3_91_){
_start:
{
lean_object* v_res_92_; 
v_res_92_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_linearChange_match__1_splitter___redArg(v_x_88_, v_h__1_89_, v_h__2_90_, v_h__3_91_);
lean_dec(v_x_88_);
return v_res_92_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_linearChange_match__1_splitter(lean_object* v_motive_93_, lean_object* v_x_94_, lean_object* v_h__1_95_, lean_object* v_h__2_96_, lean_object* v_h__3_97_){
_start:
{
lean_object* v_zero_98_; uint8_t v_isZero_99_; 
v_zero_98_ = lean_unsigned_to_nat(0u);
v_isZero_99_ = lean_nat_dec_eq(v_x_94_, v_zero_98_);
if (v_isZero_99_ == 1)
{
lean_object* v___x_100_; lean_object* v___x_101_; 
lean_dec(v_h__3_97_);
lean_dec(v_h__2_96_);
v___x_100_ = lean_box(0);
v___x_101_ = lean_apply_1(v_h__1_95_, v___x_100_);
return v___x_101_;
}
else
{
lean_object* v_one_102_; lean_object* v_n_103_; uint8_t v_isZero_104_; 
lean_dec(v_h__1_95_);
v_one_102_ = lean_unsigned_to_nat(1u);
v_n_103_ = lean_nat_sub(v_x_94_, v_one_102_);
v_isZero_104_ = lean_nat_dec_eq(v_n_103_, v_zero_98_);
if (v_isZero_104_ == 1)
{
lean_object* v___x_105_; lean_object* v___x_106_; 
lean_dec(v_n_103_);
lean_dec(v_h__3_97_);
v___x_105_ = lean_box(0);
v___x_106_ = lean_apply_1(v_h__2_96_, v___x_105_);
return v___x_106_;
}
else
{
lean_object* v_n_107_; uint8_t v_isZero_108_; lean_object* v___x_109_; lean_object* v___x_110_; 
lean_dec(v_h__2_96_);
v_n_107_ = lean_nat_sub(v_n_103_, v_one_102_);
lean_dec(v_n_103_);
v_isZero_108_ = lean_nat_dec_eq(v_n_107_, v_zero_98_);
lean_dec(v_n_107_);
v___x_109_ = lean_box(0);
v___x_110_ = lean_apply_1(v_h__3_97_, v___x_109_);
return v___x_110_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_linearChange_match__1_splitter___boxed(lean_object* v_motive_111_, lean_object* v_x_112_, lean_object* v_h__1_113_, lean_object* v_h__2_114_, lean_object* v_h__3_115_){
_start:
{
lean_object* v_res_116_; 
v_res_116_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_linearChange_match__1_splitter(v_motive_111_, v_x_112_, v_h__1_113_, v_h__2_114_, v_h__3_115_);
lean_dec(v_x_112_);
return v_res_116_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_stepIn_match__1_splitter___redArg___closed__0(void){
_start:
{
lean_object* v___x_117_; lean_object* v___x_118_; lean_object* v___x_119_; 
v___x_117_ = lean_unsigned_to_nat(3u);
v___x_118_ = lean_unsigned_to_nat(0u);
v___x_119_ = lean_nat_mod(v___x_118_, v___x_117_);
return v___x_119_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_stepIn_match__1_splitter___redArg(lean_object* v_x_120_, lean_object* v_h__1_121_, lean_object* v_h__2_122_){
_start:
{
lean_object* v___x_123_; uint8_t v___x_124_; 
v___x_123_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_stepIn_match__1_splitter___redArg___closed__0, &lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_stepIn_match__1_splitter___redArg___closed__0_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_stepIn_match__1_splitter___redArg___closed__0);
v___x_124_ = lean_nat_dec_eq(v_x_120_, v___x_123_);
if (v___x_124_ == 0)
{
lean_object* v___x_125_; 
lean_dec(v_h__1_121_);
v___x_125_ = lean_apply_2(v_h__2_122_, v_x_120_, lean_box(0));
return v___x_125_;
}
else
{
lean_object* v___x_126_; lean_object* v___x_127_; 
lean_dec(v_h__2_122_);
lean_dec(v_x_120_);
v___x_126_ = lean_box(0);
v___x_127_ = lean_apply_1(v_h__1_121_, v___x_126_);
return v___x_127_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_stepIn_match__1_splitter(lean_object* v_motive_128_, lean_object* v_x_129_, lean_object* v_h__1_130_, lean_object* v_h__2_131_){
_start:
{
lean_object* v___x_132_; uint8_t v___x_133_; 
v___x_132_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_stepIn_match__1_splitter___redArg___closed__0, &lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_stepIn_match__1_splitter___redArg___closed__0_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessNet_0__TensorEngine_Rules_stepIn_match__1_splitter___redArg___closed__0);
v___x_133_ = lean_nat_dec_eq(v_x_129_, v___x_132_);
if (v___x_133_ == 0)
{
lean_object* v___x_134_; 
lean_dec(v_h__1_130_);
v___x_134_ = lean_apply_2(v_h__2_131_, v_x_129_, lean_box(0));
return v___x_134_;
}
else
{
lean_object* v___x_135_; lean_object* v___x_136_; 
lean_dec(v_h__2_131_);
lean_dec(v_x_129_);
v___x_135_ = lean_box(0);
v___x_136_ = lean_apply_1(v_h__1_130_, v___x_135_);
return v___x_136_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Common(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkMlp2Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Witness(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_WitnessNet(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Common(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkMlp2Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Witness(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
