// Lean compiler output
// Module: TensorEngine.Proofs.RuleBundles.WitDeepNet
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.RuleBundles.Restate public import TensorEngine.Proofs.RuleBundles.WitDeepData public import TensorEngine.Proofs.RuleBundles.WitStatic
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
lean_object* lean_nat_mod(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_streamChg_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_d1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_d1___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_Bundles_dq_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_Bundles_dq_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(3u);
v___x_2_ = lean_unsigned_to_nat(2u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg(lean_object* v_x_4_, lean_object* v_h__1_5_, lean_object* v_h__2_6_){
_start:
{
lean_object* v___x_7_; uint8_t v___x_8_; 
v___x_7_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0, &lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0);
v___x_8_ = lean_nat_dec_eq(v_x_4_, v___x_7_);
if (v___x_8_ == 0)
{
lean_object* v___x_9_; 
lean_dec(v_h__1_5_);
v___x_9_ = lean_apply_2(v_h__2_6_, v_x_4_, lean_box(0));
return v___x_9_;
}
else
{
lean_object* v___x_10_; lean_object* v___x_11_; 
lean_dec(v_h__2_6_);
lean_dec(v_x_4_);
v___x_10_ = lean_box(0);
v___x_11_ = lean_apply_1(v_h__1_5_, v___x_10_);
return v___x_11_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_streamChg_match__1_splitter(lean_object* v_motive_12_, lean_object* v_x_13_, lean_object* v_h__1_14_, lean_object* v_h__2_15_){
_start:
{
lean_object* v___x_16_; uint8_t v___x_17_; 
v___x_16_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0, &lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0);
v___x_17_ = lean_nat_dec_eq(v_x_13_, v___x_16_);
if (v___x_17_ == 0)
{
lean_object* v___x_18_; 
lean_dec(v_h__1_14_);
v___x_18_ = lean_apply_2(v_h__2_15_, v_x_13_, lean_box(0));
return v___x_18_;
}
else
{
lean_object* v___x_19_; lean_object* v___x_20_; 
lean_dec(v_h__2_15_);
lean_dec(v_x_13_);
v___x_19_ = lean_box(0);
v___x_20_ = lean_apply_1(v_h__1_14_, v___x_19_);
return v___x_20_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_d1(lean_object* v_x_21_){
_start:
{
lean_object* v___x_22_; 
v___x_22_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_d1___boxed(lean_object* v_x_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_TensorEngine_TensorEngine_Rules_Bundles_d1(v_x_23_);
lean_dec(v_x_23_);
return v_res_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_Bundles_dq_match__1_splitter___redArg(lean_object* v_x_25_, lean_object* v_h__1_26_, lean_object* v_h__2_27_, lean_object* v_h__3_28_, lean_object* v_h__4_29_, lean_object* v_h__5_30_, lean_object* v_h__6_31_, lean_object* v_h__7_32_, lean_object* v_h__8_33_, lean_object* v_h__9_34_, lean_object* v_h__10_35_, lean_object* v_h__11_36_){
_start:
{
lean_object* v___x_37_; uint8_t v___x_38_; 
v___x_37_ = lean_unsigned_to_nat(14u);
v___x_38_ = lean_nat_dec_eq(v_x_25_, v___x_37_);
if (v___x_38_ == 0)
{
lean_object* v___x_39_; uint8_t v___x_40_; 
lean_dec(v_h__1_26_);
v___x_39_ = lean_unsigned_to_nat(19u);
v___x_40_ = lean_nat_dec_eq(v_x_25_, v___x_39_);
if (v___x_40_ == 0)
{
lean_object* v___x_41_; uint8_t v___x_42_; 
lean_dec(v_h__2_27_);
v___x_41_ = lean_unsigned_to_nat(21u);
v___x_42_ = lean_nat_dec_eq(v_x_25_, v___x_41_);
if (v___x_42_ == 0)
{
lean_object* v___x_43_; uint8_t v___x_44_; 
lean_dec(v_h__3_28_);
v___x_43_ = lean_unsigned_to_nat(4u);
v___x_44_ = lean_nat_dec_eq(v_x_25_, v___x_43_);
if (v___x_44_ == 0)
{
lean_object* v___x_45_; uint8_t v___x_46_; 
lean_dec(v_h__4_29_);
v___x_45_ = lean_unsigned_to_nat(5u);
v___x_46_ = lean_nat_dec_eq(v_x_25_, v___x_45_);
if (v___x_46_ == 0)
{
lean_object* v___x_47_; uint8_t v___x_48_; 
lean_dec(v_h__5_30_);
v___x_47_ = lean_unsigned_to_nat(9u);
v___x_48_ = lean_nat_dec_eq(v_x_25_, v___x_47_);
if (v___x_48_ == 0)
{
lean_object* v___x_49_; uint8_t v___x_50_; 
lean_dec(v_h__6_31_);
v___x_49_ = lean_unsigned_to_nat(16u);
v___x_50_ = lean_nat_dec_eq(v_x_25_, v___x_49_);
if (v___x_50_ == 0)
{
lean_object* v___x_51_; uint8_t v___x_52_; 
lean_dec(v_h__7_32_);
v___x_51_ = lean_unsigned_to_nat(17u);
v___x_52_ = lean_nat_dec_eq(v_x_25_, v___x_51_);
if (v___x_52_ == 0)
{
lean_object* v___x_53_; uint8_t v___x_54_; 
lean_dec(v_h__8_33_);
v___x_53_ = lean_unsigned_to_nat(13u);
v___x_54_ = lean_nat_dec_eq(v_x_25_, v___x_53_);
if (v___x_54_ == 0)
{
lean_object* v___x_55_; uint8_t v___x_56_; 
lean_dec(v_h__9_34_);
v___x_55_ = lean_unsigned_to_nat(18u);
v___x_56_ = lean_nat_dec_eq(v_x_25_, v___x_55_);
if (v___x_56_ == 0)
{
lean_object* v___x_57_; 
lean_dec(v_h__10_35_);
v___x_57_ = lean_apply_11(v_h__11_36_, v_x_25_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_57_;
}
else
{
lean_object* v___x_58_; lean_object* v___x_59_; 
lean_dec(v_h__11_36_);
lean_dec(v_x_25_);
v___x_58_ = lean_box(0);
v___x_59_ = lean_apply_1(v_h__10_35_, v___x_58_);
return v___x_59_;
}
}
else
{
lean_object* v___x_60_; lean_object* v___x_61_; 
lean_dec(v_h__11_36_);
lean_dec(v_h__10_35_);
lean_dec(v_x_25_);
v___x_60_ = lean_box(0);
v___x_61_ = lean_apply_1(v_h__9_34_, v___x_60_);
return v___x_61_;
}
}
else
{
lean_object* v___x_62_; lean_object* v___x_63_; 
lean_dec(v_h__11_36_);
lean_dec(v_h__10_35_);
lean_dec(v_h__9_34_);
lean_dec(v_x_25_);
v___x_62_ = lean_box(0);
v___x_63_ = lean_apply_1(v_h__8_33_, v___x_62_);
return v___x_63_;
}
}
else
{
lean_object* v___x_64_; lean_object* v___x_65_; 
lean_dec(v_h__11_36_);
lean_dec(v_h__10_35_);
lean_dec(v_h__9_34_);
lean_dec(v_h__8_33_);
lean_dec(v_x_25_);
v___x_64_ = lean_box(0);
v___x_65_ = lean_apply_1(v_h__7_32_, v___x_64_);
return v___x_65_;
}
}
else
{
lean_object* v___x_66_; lean_object* v___x_67_; 
lean_dec(v_h__11_36_);
lean_dec(v_h__10_35_);
lean_dec(v_h__9_34_);
lean_dec(v_h__8_33_);
lean_dec(v_h__7_32_);
lean_dec(v_x_25_);
v___x_66_ = lean_box(0);
v___x_67_ = lean_apply_1(v_h__6_31_, v___x_66_);
return v___x_67_;
}
}
else
{
lean_object* v___x_68_; lean_object* v___x_69_; 
lean_dec(v_h__11_36_);
lean_dec(v_h__10_35_);
lean_dec(v_h__9_34_);
lean_dec(v_h__8_33_);
lean_dec(v_h__7_32_);
lean_dec(v_h__6_31_);
lean_dec(v_x_25_);
v___x_68_ = lean_box(0);
v___x_69_ = lean_apply_1(v_h__5_30_, v___x_68_);
return v___x_69_;
}
}
else
{
lean_object* v___x_70_; lean_object* v___x_71_; 
lean_dec(v_h__11_36_);
lean_dec(v_h__10_35_);
lean_dec(v_h__9_34_);
lean_dec(v_h__8_33_);
lean_dec(v_h__7_32_);
lean_dec(v_h__6_31_);
lean_dec(v_h__5_30_);
lean_dec(v_x_25_);
v___x_70_ = lean_box(0);
v___x_71_ = lean_apply_1(v_h__4_29_, v___x_70_);
return v___x_71_;
}
}
else
{
lean_object* v___x_72_; lean_object* v___x_73_; 
lean_dec(v_h__11_36_);
lean_dec(v_h__10_35_);
lean_dec(v_h__9_34_);
lean_dec(v_h__8_33_);
lean_dec(v_h__7_32_);
lean_dec(v_h__6_31_);
lean_dec(v_h__5_30_);
lean_dec(v_h__4_29_);
lean_dec(v_x_25_);
v___x_72_ = lean_box(0);
v___x_73_ = lean_apply_1(v_h__3_28_, v___x_72_);
return v___x_73_;
}
}
else
{
lean_object* v___x_74_; lean_object* v___x_75_; 
lean_dec(v_h__11_36_);
lean_dec(v_h__10_35_);
lean_dec(v_h__9_34_);
lean_dec(v_h__8_33_);
lean_dec(v_h__7_32_);
lean_dec(v_h__6_31_);
lean_dec(v_h__5_30_);
lean_dec(v_h__4_29_);
lean_dec(v_h__3_28_);
lean_dec(v_x_25_);
v___x_74_ = lean_box(0);
v___x_75_ = lean_apply_1(v_h__2_27_, v___x_74_);
return v___x_75_;
}
}
else
{
lean_object* v___x_76_; lean_object* v___x_77_; 
lean_dec(v_h__11_36_);
lean_dec(v_h__10_35_);
lean_dec(v_h__9_34_);
lean_dec(v_h__8_33_);
lean_dec(v_h__7_32_);
lean_dec(v_h__6_31_);
lean_dec(v_h__5_30_);
lean_dec(v_h__4_29_);
lean_dec(v_h__3_28_);
lean_dec(v_h__2_27_);
lean_dec(v_x_25_);
v___x_76_ = lean_box(0);
v___x_77_ = lean_apply_1(v_h__1_26_, v___x_76_);
return v___x_77_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitDeepNet_0__TensorEngine_Rules_Bundles_dq_match__1_splitter(lean_object* v_motive_78_, lean_object* v_x_79_, lean_object* v_h__1_80_, lean_object* v_h__2_81_, lean_object* v_h__3_82_, lean_object* v_h__4_83_, lean_object* v_h__5_84_, lean_object* v_h__6_85_, lean_object* v_h__7_86_, lean_object* v_h__8_87_, lean_object* v_h__9_88_, lean_object* v_h__10_89_, lean_object* v_h__11_90_){
_start:
{
lean_object* v___x_91_; uint8_t v___x_92_; 
v___x_91_ = lean_unsigned_to_nat(14u);
v___x_92_ = lean_nat_dec_eq(v_x_79_, v___x_91_);
if (v___x_92_ == 0)
{
lean_object* v___x_93_; uint8_t v___x_94_; 
lean_dec(v_h__1_80_);
v___x_93_ = lean_unsigned_to_nat(19u);
v___x_94_ = lean_nat_dec_eq(v_x_79_, v___x_93_);
if (v___x_94_ == 0)
{
lean_object* v___x_95_; uint8_t v___x_96_; 
lean_dec(v_h__2_81_);
v___x_95_ = lean_unsigned_to_nat(21u);
v___x_96_ = lean_nat_dec_eq(v_x_79_, v___x_95_);
if (v___x_96_ == 0)
{
lean_object* v___x_97_; uint8_t v___x_98_; 
lean_dec(v_h__3_82_);
v___x_97_ = lean_unsigned_to_nat(4u);
v___x_98_ = lean_nat_dec_eq(v_x_79_, v___x_97_);
if (v___x_98_ == 0)
{
lean_object* v___x_99_; uint8_t v___x_100_; 
lean_dec(v_h__4_83_);
v___x_99_ = lean_unsigned_to_nat(5u);
v___x_100_ = lean_nat_dec_eq(v_x_79_, v___x_99_);
if (v___x_100_ == 0)
{
lean_object* v___x_101_; uint8_t v___x_102_; 
lean_dec(v_h__5_84_);
v___x_101_ = lean_unsigned_to_nat(9u);
v___x_102_ = lean_nat_dec_eq(v_x_79_, v___x_101_);
if (v___x_102_ == 0)
{
lean_object* v___x_103_; uint8_t v___x_104_; 
lean_dec(v_h__6_85_);
v___x_103_ = lean_unsigned_to_nat(16u);
v___x_104_ = lean_nat_dec_eq(v_x_79_, v___x_103_);
if (v___x_104_ == 0)
{
lean_object* v___x_105_; uint8_t v___x_106_; 
lean_dec(v_h__7_86_);
v___x_105_ = lean_unsigned_to_nat(17u);
v___x_106_ = lean_nat_dec_eq(v_x_79_, v___x_105_);
if (v___x_106_ == 0)
{
lean_object* v___x_107_; uint8_t v___x_108_; 
lean_dec(v_h__8_87_);
v___x_107_ = lean_unsigned_to_nat(13u);
v___x_108_ = lean_nat_dec_eq(v_x_79_, v___x_107_);
if (v___x_108_ == 0)
{
lean_object* v___x_109_; uint8_t v___x_110_; 
lean_dec(v_h__9_88_);
v___x_109_ = lean_unsigned_to_nat(18u);
v___x_110_ = lean_nat_dec_eq(v_x_79_, v___x_109_);
if (v___x_110_ == 0)
{
lean_object* v___x_111_; 
lean_dec(v_h__10_89_);
v___x_111_ = lean_apply_11(v_h__11_90_, v_x_79_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_111_;
}
else
{
lean_object* v___x_112_; lean_object* v___x_113_; 
lean_dec(v_h__11_90_);
lean_dec(v_x_79_);
v___x_112_ = lean_box(0);
v___x_113_ = lean_apply_1(v_h__10_89_, v___x_112_);
return v___x_113_;
}
}
else
{
lean_object* v___x_114_; lean_object* v___x_115_; 
lean_dec(v_h__11_90_);
lean_dec(v_h__10_89_);
lean_dec(v_x_79_);
v___x_114_ = lean_box(0);
v___x_115_ = lean_apply_1(v_h__9_88_, v___x_114_);
return v___x_115_;
}
}
else
{
lean_object* v___x_116_; lean_object* v___x_117_; 
lean_dec(v_h__11_90_);
lean_dec(v_h__10_89_);
lean_dec(v_h__9_88_);
lean_dec(v_x_79_);
v___x_116_ = lean_box(0);
v___x_117_ = lean_apply_1(v_h__8_87_, v___x_116_);
return v___x_117_;
}
}
else
{
lean_object* v___x_118_; lean_object* v___x_119_; 
lean_dec(v_h__11_90_);
lean_dec(v_h__10_89_);
lean_dec(v_h__9_88_);
lean_dec(v_h__8_87_);
lean_dec(v_x_79_);
v___x_118_ = lean_box(0);
v___x_119_ = lean_apply_1(v_h__7_86_, v___x_118_);
return v___x_119_;
}
}
else
{
lean_object* v___x_120_; lean_object* v___x_121_; 
lean_dec(v_h__11_90_);
lean_dec(v_h__10_89_);
lean_dec(v_h__9_88_);
lean_dec(v_h__8_87_);
lean_dec(v_h__7_86_);
lean_dec(v_x_79_);
v___x_120_ = lean_box(0);
v___x_121_ = lean_apply_1(v_h__6_85_, v___x_120_);
return v___x_121_;
}
}
else
{
lean_object* v___x_122_; lean_object* v___x_123_; 
lean_dec(v_h__11_90_);
lean_dec(v_h__10_89_);
lean_dec(v_h__9_88_);
lean_dec(v_h__8_87_);
lean_dec(v_h__7_86_);
lean_dec(v_h__6_85_);
lean_dec(v_x_79_);
v___x_122_ = lean_box(0);
v___x_123_ = lean_apply_1(v_h__5_84_, v___x_122_);
return v___x_123_;
}
}
else
{
lean_object* v___x_124_; lean_object* v___x_125_; 
lean_dec(v_h__11_90_);
lean_dec(v_h__10_89_);
lean_dec(v_h__9_88_);
lean_dec(v_h__8_87_);
lean_dec(v_h__7_86_);
lean_dec(v_h__6_85_);
lean_dec(v_h__5_84_);
lean_dec(v_x_79_);
v___x_124_ = lean_box(0);
v___x_125_ = lean_apply_1(v_h__4_83_, v___x_124_);
return v___x_125_;
}
}
else
{
lean_object* v___x_126_; lean_object* v___x_127_; 
lean_dec(v_h__11_90_);
lean_dec(v_h__10_89_);
lean_dec(v_h__9_88_);
lean_dec(v_h__8_87_);
lean_dec(v_h__7_86_);
lean_dec(v_h__6_85_);
lean_dec(v_h__5_84_);
lean_dec(v_h__4_83_);
lean_dec(v_x_79_);
v___x_126_ = lean_box(0);
v___x_127_ = lean_apply_1(v_h__3_82_, v___x_126_);
return v___x_127_;
}
}
else
{
lean_object* v___x_128_; lean_object* v___x_129_; 
lean_dec(v_h__11_90_);
lean_dec(v_h__10_89_);
lean_dec(v_h__9_88_);
lean_dec(v_h__8_87_);
lean_dec(v_h__7_86_);
lean_dec(v_h__6_85_);
lean_dec(v_h__5_84_);
lean_dec(v_h__4_83_);
lean_dec(v_h__3_82_);
lean_dec(v_x_79_);
v___x_128_ = lean_box(0);
v___x_129_ = lean_apply_1(v_h__2_81_, v___x_128_);
return v___x_129_;
}
}
else
{
lean_object* v___x_130_; lean_object* v___x_131_; 
lean_dec(v_h__11_90_);
lean_dec(v_h__10_89_);
lean_dec(v_h__9_88_);
lean_dec(v_h__8_87_);
lean_dec(v_h__7_86_);
lean_dec(v_h__6_85_);
lean_dec(v_h__5_84_);
lean_dec(v_h__4_83_);
lean_dec(v_h__3_82_);
lean_dec(v_h__2_81_);
lean_dec(v_x_79_);
v___x_130_ = lean_box(0);
v___x_131_ = lean_apply_1(v_h__1_80_, v___x_130_);
return v___x_131_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_Restate(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitDeepData(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitStatic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitDeepNet(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_Restate(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitDeepData(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitStatic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
