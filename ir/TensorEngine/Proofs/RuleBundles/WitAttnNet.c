// Lean compiler output
// Module: TensorEngine.Proofs.RuleBundles.WitAttnNet
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.RuleBundles.Restate public import TensorEngine.Proofs.RuleBundles.WitAttend public import TensorEngine.Proofs.RuleBundles.WitStatic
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* l_instDecidableEqString___boxed(lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_ndinsert___redArg(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "width"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "seq"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__2_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__3;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_anA;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_anr(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_anr___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitAttnNet_0__TensorEngine_Rules_Exp_get_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitAttnNet_0__TensorEngine_Rules_Exp_get_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_af0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_af0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_af2(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_af2___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_af12(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_af12___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitAttnNet_0__TensorEngine_Rules_Bundles_aq_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitAttnNet_0__TensorEngine_Rules_Bundles_aq_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitAttnNet_0__TensorEngine_Rules_Bundles_aq_match__1_splitter___boxed(lean_object**);
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__3(void){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
v___x_6_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__2));
v___x_7_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__0));
v___x_8_ = lean_alloc_closure((void*)(l_instDecidableEqString___boxed), 2, 0);
v___x_9_ = lp_mathlib_Multiset_ndinsert___redArg(v___x_8_, v___x_7_, v___x_6_);
return v___x_9_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Bundles_anA(void){
_start:
{
lean_object* v___x_10_; 
v___x_10_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__3, &lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Bundles_anA___closed__3);
return v___x_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_anr(lean_object* v_x_11_){
_start:
{
lean_object* v___x_12_; 
v___x_12_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_anr___boxed(lean_object* v_x_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine_TensorEngine_Rules_Bundles_anr(v_x_13_);
lean_dec_ref(v_x_13_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitAttnNet_0__TensorEngine_Rules_Exp_get_match__1_splitter___redArg(lean_object* v_x_15_, lean_object* v_h__1_16_, lean_object* v_h__2_17_){
_start:
{
if (lean_obj_tag(v_x_15_) == 0)
{
lean_object* v___x_18_; lean_object* v___x_19_; 
lean_dec(v_h__1_16_);
v___x_18_ = lean_box(0);
v___x_19_ = lean_apply_1(v_h__2_17_, v___x_18_);
return v___x_19_;
}
else
{
lean_object* v_val_20_; lean_object* v___x_21_; 
lean_dec(v_h__2_17_);
v_val_20_ = lean_ctor_get(v_x_15_, 0);
lean_inc(v_val_20_);
lean_dec_ref_known(v_x_15_, 1);
v___x_21_ = lean_apply_1(v_h__1_16_, v_val_20_);
return v___x_21_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitAttnNet_0__TensorEngine_Rules_Exp_get_match__1_splitter(lean_object* v_motive_22_, lean_object* v_x_23_, lean_object* v_h__1_24_, lean_object* v_h__2_25_){
_start:
{
if (lean_obj_tag(v_x_23_) == 0)
{
lean_object* v___x_26_; lean_object* v___x_27_; 
lean_dec(v_h__1_24_);
v___x_26_ = lean_box(0);
v___x_27_ = lean_apply_1(v_h__2_25_, v___x_26_);
return v___x_27_;
}
else
{
lean_object* v_val_28_; lean_object* v___x_29_; 
lean_dec(v_h__2_25_);
v_val_28_ = lean_ctor_get(v_x_23_, 0);
lean_inc(v_val_28_);
lean_dec_ref_known(v_x_23_, 1);
v___x_29_ = lean_apply_1(v_h__1_24_, v_val_28_);
return v___x_29_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_af0(lean_object* v_x_30_){
_start:
{
lean_object* v___x_31_; 
v___x_31_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_af0___boxed(lean_object* v_x_32_){
_start:
{
lean_object* v_res_33_; 
v_res_33_ = lp_TensorEngine_TensorEngine_Rules_Bundles_af0(v_x_32_);
lean_dec(v_x_32_);
return v_res_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_af2(lean_object* v_x_34_){
_start:
{
lean_object* v___x_35_; 
v___x_35_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_af2___boxed(lean_object* v_x_36_){
_start:
{
lean_object* v_res_37_; 
v_res_37_ = lp_TensorEngine_TensorEngine_Rules_Bundles_af2(v_x_36_);
lean_dec(v_x_36_);
return v_res_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_af12(lean_object* v_x_38_){
_start:
{
lean_object* v___x_39_; 
v___x_39_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_af12___boxed(lean_object* v_x_40_){
_start:
{
lean_object* v_res_41_; 
v_res_41_ = lp_TensorEngine_TensorEngine_Rules_Bundles_af12(v_x_40_);
lean_dec(v_x_40_);
return v_res_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitAttnNet_0__TensorEngine_Rules_Bundles_aq_match__1_splitter___redArg(lean_object* v_x_42_, lean_object* v_h__1_43_, lean_object* v_h__2_44_, lean_object* v_h__3_45_, lean_object* v_h__4_46_, lean_object* v_h__5_47_, lean_object* v_h__6_48_, lean_object* v_h__7_49_, lean_object* v_h__8_50_, lean_object* v_h__9_51_, lean_object* v_h__10_52_, lean_object* v_h__11_53_, lean_object* v_h__12_54_, lean_object* v_h__13_55_, lean_object* v_h__14_56_, lean_object* v_h__15_57_){
_start:
{
lean_object* v___x_58_; uint8_t v___x_59_; 
v___x_58_ = lean_unsigned_to_nat(0u);
v___x_59_ = lean_nat_dec_eq(v_x_42_, v___x_58_);
if (v___x_59_ == 0)
{
lean_object* v___x_60_; uint8_t v___x_61_; 
lean_dec(v_h__1_43_);
v___x_60_ = lean_unsigned_to_nat(1u);
v___x_61_ = lean_nat_dec_eq(v_x_42_, v___x_60_);
if (v___x_61_ == 0)
{
lean_object* v___x_62_; uint8_t v___x_63_; 
lean_dec(v_h__2_44_);
v___x_62_ = lean_unsigned_to_nat(2u);
v___x_63_ = lean_nat_dec_eq(v_x_42_, v___x_62_);
if (v___x_63_ == 0)
{
lean_object* v___x_64_; uint8_t v___x_65_; 
lean_dec(v_h__3_45_);
v___x_64_ = lean_unsigned_to_nat(3u);
v___x_65_ = lean_nat_dec_eq(v_x_42_, v___x_64_);
if (v___x_65_ == 0)
{
lean_object* v___x_66_; uint8_t v___x_67_; 
lean_dec(v_h__4_46_);
v___x_66_ = lean_unsigned_to_nat(4u);
v___x_67_ = lean_nat_dec_eq(v_x_42_, v___x_66_);
if (v___x_67_ == 0)
{
lean_object* v___x_68_; uint8_t v___x_69_; 
lean_dec(v_h__5_47_);
v___x_68_ = lean_unsigned_to_nat(5u);
v___x_69_ = lean_nat_dec_eq(v_x_42_, v___x_68_);
if (v___x_69_ == 0)
{
lean_object* v___x_70_; uint8_t v___x_71_; 
lean_dec(v_h__6_48_);
v___x_70_ = lean_unsigned_to_nat(6u);
v___x_71_ = lean_nat_dec_eq(v_x_42_, v___x_70_);
if (v___x_71_ == 0)
{
lean_object* v___x_72_; uint8_t v___x_73_; 
lean_dec(v_h__7_49_);
v___x_72_ = lean_unsigned_to_nat(7u);
v___x_73_ = lean_nat_dec_eq(v_x_42_, v___x_72_);
if (v___x_73_ == 0)
{
lean_object* v___x_74_; uint8_t v___x_75_; 
lean_dec(v_h__8_50_);
v___x_74_ = lean_unsigned_to_nat(8u);
v___x_75_ = lean_nat_dec_eq(v_x_42_, v___x_74_);
if (v___x_75_ == 0)
{
lean_object* v___x_76_; uint8_t v___x_77_; 
lean_dec(v_h__9_51_);
v___x_76_ = lean_unsigned_to_nat(9u);
v___x_77_ = lean_nat_dec_eq(v_x_42_, v___x_76_);
if (v___x_77_ == 0)
{
lean_object* v___x_78_; uint8_t v___x_79_; 
lean_dec(v_h__10_52_);
v___x_78_ = lean_unsigned_to_nat(10u);
v___x_79_ = lean_nat_dec_eq(v_x_42_, v___x_78_);
if (v___x_79_ == 0)
{
lean_object* v___x_80_; uint8_t v___x_81_; 
lean_dec(v_h__11_53_);
v___x_80_ = lean_unsigned_to_nat(11u);
v___x_81_ = lean_nat_dec_eq(v_x_42_, v___x_80_);
if (v___x_81_ == 0)
{
lean_object* v___x_82_; uint8_t v___x_83_; 
lean_dec(v_h__12_54_);
v___x_82_ = lean_unsigned_to_nat(12u);
v___x_83_ = lean_nat_dec_eq(v_x_42_, v___x_82_);
if (v___x_83_ == 0)
{
lean_object* v___x_84_; uint8_t v___x_85_; 
lean_dec(v_h__13_55_);
v___x_84_ = lean_unsigned_to_nat(13u);
v___x_85_ = lean_nat_dec_eq(v_x_42_, v___x_84_);
if (v___x_85_ == 0)
{
lean_object* v___x_86_; 
lean_dec(v_h__14_56_);
v___x_86_ = lean_apply_15(v_h__15_57_, v_x_42_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_86_;
}
else
{
lean_object* v___x_87_; lean_object* v___x_88_; 
lean_dec(v_h__15_57_);
lean_dec(v_x_42_);
v___x_87_ = lean_box(0);
v___x_88_ = lean_apply_1(v_h__14_56_, v___x_87_);
return v___x_88_;
}
}
else
{
lean_object* v___x_89_; lean_object* v___x_90_; 
lean_dec(v_h__15_57_);
lean_dec(v_h__14_56_);
lean_dec(v_x_42_);
v___x_89_ = lean_box(0);
v___x_90_ = lean_apply_1(v_h__13_55_, v___x_89_);
return v___x_90_;
}
}
else
{
lean_object* v___x_91_; lean_object* v___x_92_; 
lean_dec(v_h__15_57_);
lean_dec(v_h__14_56_);
lean_dec(v_h__13_55_);
lean_dec(v_x_42_);
v___x_91_ = lean_box(0);
v___x_92_ = lean_apply_1(v_h__12_54_, v___x_91_);
return v___x_92_;
}
}
else
{
lean_object* v___x_93_; lean_object* v___x_94_; 
lean_dec(v_h__15_57_);
lean_dec(v_h__14_56_);
lean_dec(v_h__13_55_);
lean_dec(v_h__12_54_);
lean_dec(v_x_42_);
v___x_93_ = lean_box(0);
v___x_94_ = lean_apply_1(v_h__11_53_, v___x_93_);
return v___x_94_;
}
}
else
{
lean_object* v___x_95_; lean_object* v___x_96_; 
lean_dec(v_h__15_57_);
lean_dec(v_h__14_56_);
lean_dec(v_h__13_55_);
lean_dec(v_h__12_54_);
lean_dec(v_h__11_53_);
lean_dec(v_x_42_);
v___x_95_ = lean_box(0);
v___x_96_ = lean_apply_1(v_h__10_52_, v___x_95_);
return v___x_96_;
}
}
else
{
lean_object* v___x_97_; lean_object* v___x_98_; 
lean_dec(v_h__15_57_);
lean_dec(v_h__14_56_);
lean_dec(v_h__13_55_);
lean_dec(v_h__12_54_);
lean_dec(v_h__11_53_);
lean_dec(v_h__10_52_);
lean_dec(v_x_42_);
v___x_97_ = lean_box(0);
v___x_98_ = lean_apply_1(v_h__9_51_, v___x_97_);
return v___x_98_;
}
}
else
{
lean_object* v___x_99_; lean_object* v___x_100_; 
lean_dec(v_h__15_57_);
lean_dec(v_h__14_56_);
lean_dec(v_h__13_55_);
lean_dec(v_h__12_54_);
lean_dec(v_h__11_53_);
lean_dec(v_h__10_52_);
lean_dec(v_h__9_51_);
lean_dec(v_x_42_);
v___x_99_ = lean_box(0);
v___x_100_ = lean_apply_1(v_h__8_50_, v___x_99_);
return v___x_100_;
}
}
else
{
lean_object* v___x_101_; lean_object* v___x_102_; 
lean_dec(v_h__15_57_);
lean_dec(v_h__14_56_);
lean_dec(v_h__13_55_);
lean_dec(v_h__12_54_);
lean_dec(v_h__11_53_);
lean_dec(v_h__10_52_);
lean_dec(v_h__9_51_);
lean_dec(v_h__8_50_);
lean_dec(v_x_42_);
v___x_101_ = lean_box(0);
v___x_102_ = lean_apply_1(v_h__7_49_, v___x_101_);
return v___x_102_;
}
}
else
{
lean_object* v___x_103_; lean_object* v___x_104_; 
lean_dec(v_h__15_57_);
lean_dec(v_h__14_56_);
lean_dec(v_h__13_55_);
lean_dec(v_h__12_54_);
lean_dec(v_h__11_53_);
lean_dec(v_h__10_52_);
lean_dec(v_h__9_51_);
lean_dec(v_h__8_50_);
lean_dec(v_h__7_49_);
lean_dec(v_x_42_);
v___x_103_ = lean_box(0);
v___x_104_ = lean_apply_1(v_h__6_48_, v___x_103_);
return v___x_104_;
}
}
else
{
lean_object* v___x_105_; lean_object* v___x_106_; 
lean_dec(v_h__15_57_);
lean_dec(v_h__14_56_);
lean_dec(v_h__13_55_);
lean_dec(v_h__12_54_);
lean_dec(v_h__11_53_);
lean_dec(v_h__10_52_);
lean_dec(v_h__9_51_);
lean_dec(v_h__8_50_);
lean_dec(v_h__7_49_);
lean_dec(v_h__6_48_);
lean_dec(v_x_42_);
v___x_105_ = lean_box(0);
v___x_106_ = lean_apply_1(v_h__5_47_, v___x_105_);
return v___x_106_;
}
}
else
{
lean_object* v___x_107_; lean_object* v___x_108_; 
lean_dec(v_h__15_57_);
lean_dec(v_h__14_56_);
lean_dec(v_h__13_55_);
lean_dec(v_h__12_54_);
lean_dec(v_h__11_53_);
lean_dec(v_h__10_52_);
lean_dec(v_h__9_51_);
lean_dec(v_h__8_50_);
lean_dec(v_h__7_49_);
lean_dec(v_h__6_48_);
lean_dec(v_h__5_47_);
lean_dec(v_x_42_);
v___x_107_ = lean_box(0);
v___x_108_ = lean_apply_1(v_h__4_46_, v___x_107_);
return v___x_108_;
}
}
else
{
lean_object* v___x_109_; lean_object* v___x_110_; 
lean_dec(v_h__15_57_);
lean_dec(v_h__14_56_);
lean_dec(v_h__13_55_);
lean_dec(v_h__12_54_);
lean_dec(v_h__11_53_);
lean_dec(v_h__10_52_);
lean_dec(v_h__9_51_);
lean_dec(v_h__8_50_);
lean_dec(v_h__7_49_);
lean_dec(v_h__6_48_);
lean_dec(v_h__5_47_);
lean_dec(v_h__4_46_);
lean_dec(v_x_42_);
v___x_109_ = lean_box(0);
v___x_110_ = lean_apply_1(v_h__3_45_, v___x_109_);
return v___x_110_;
}
}
else
{
lean_object* v___x_111_; lean_object* v___x_112_; 
lean_dec(v_h__15_57_);
lean_dec(v_h__14_56_);
lean_dec(v_h__13_55_);
lean_dec(v_h__12_54_);
lean_dec(v_h__11_53_);
lean_dec(v_h__10_52_);
lean_dec(v_h__9_51_);
lean_dec(v_h__8_50_);
lean_dec(v_h__7_49_);
lean_dec(v_h__6_48_);
lean_dec(v_h__5_47_);
lean_dec(v_h__4_46_);
lean_dec(v_h__3_45_);
lean_dec(v_x_42_);
v___x_111_ = lean_box(0);
v___x_112_ = lean_apply_1(v_h__2_44_, v___x_111_);
return v___x_112_;
}
}
else
{
lean_object* v___x_113_; lean_object* v___x_114_; 
lean_dec(v_h__15_57_);
lean_dec(v_h__14_56_);
lean_dec(v_h__13_55_);
lean_dec(v_h__12_54_);
lean_dec(v_h__11_53_);
lean_dec(v_h__10_52_);
lean_dec(v_h__9_51_);
lean_dec(v_h__8_50_);
lean_dec(v_h__7_49_);
lean_dec(v_h__6_48_);
lean_dec(v_h__5_47_);
lean_dec(v_h__4_46_);
lean_dec(v_h__3_45_);
lean_dec(v_h__2_44_);
lean_dec(v_x_42_);
v___x_113_ = lean_box(0);
v___x_114_ = lean_apply_1(v_h__1_43_, v___x_113_);
return v___x_114_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitAttnNet_0__TensorEngine_Rules_Bundles_aq_match__1_splitter(lean_object* v_motive_115_, lean_object* v_x_116_, lean_object* v_h__1_117_, lean_object* v_h__2_118_, lean_object* v_h__3_119_, lean_object* v_h__4_120_, lean_object* v_h__5_121_, lean_object* v_h__6_122_, lean_object* v_h__7_123_, lean_object* v_h__8_124_, lean_object* v_h__9_125_, lean_object* v_h__10_126_, lean_object* v_h__11_127_, lean_object* v_h__12_128_, lean_object* v_h__13_129_, lean_object* v_h__14_130_, lean_object* v_h__15_131_){
_start:
{
lean_object* v___x_132_; uint8_t v___x_133_; 
v___x_132_ = lean_unsigned_to_nat(0u);
v___x_133_ = lean_nat_dec_eq(v_x_116_, v___x_132_);
if (v___x_133_ == 0)
{
lean_object* v___x_134_; uint8_t v___x_135_; 
lean_dec(v_h__1_117_);
v___x_134_ = lean_unsigned_to_nat(1u);
v___x_135_ = lean_nat_dec_eq(v_x_116_, v___x_134_);
if (v___x_135_ == 0)
{
lean_object* v___x_136_; uint8_t v___x_137_; 
lean_dec(v_h__2_118_);
v___x_136_ = lean_unsigned_to_nat(2u);
v___x_137_ = lean_nat_dec_eq(v_x_116_, v___x_136_);
if (v___x_137_ == 0)
{
lean_object* v___x_138_; uint8_t v___x_139_; 
lean_dec(v_h__3_119_);
v___x_138_ = lean_unsigned_to_nat(3u);
v___x_139_ = lean_nat_dec_eq(v_x_116_, v___x_138_);
if (v___x_139_ == 0)
{
lean_object* v___x_140_; uint8_t v___x_141_; 
lean_dec(v_h__4_120_);
v___x_140_ = lean_unsigned_to_nat(4u);
v___x_141_ = lean_nat_dec_eq(v_x_116_, v___x_140_);
if (v___x_141_ == 0)
{
lean_object* v___x_142_; uint8_t v___x_143_; 
lean_dec(v_h__5_121_);
v___x_142_ = lean_unsigned_to_nat(5u);
v___x_143_ = lean_nat_dec_eq(v_x_116_, v___x_142_);
if (v___x_143_ == 0)
{
lean_object* v___x_144_; uint8_t v___x_145_; 
lean_dec(v_h__6_122_);
v___x_144_ = lean_unsigned_to_nat(6u);
v___x_145_ = lean_nat_dec_eq(v_x_116_, v___x_144_);
if (v___x_145_ == 0)
{
lean_object* v___x_146_; uint8_t v___x_147_; 
lean_dec(v_h__7_123_);
v___x_146_ = lean_unsigned_to_nat(7u);
v___x_147_ = lean_nat_dec_eq(v_x_116_, v___x_146_);
if (v___x_147_ == 0)
{
lean_object* v___x_148_; uint8_t v___x_149_; 
lean_dec(v_h__8_124_);
v___x_148_ = lean_unsigned_to_nat(8u);
v___x_149_ = lean_nat_dec_eq(v_x_116_, v___x_148_);
if (v___x_149_ == 0)
{
lean_object* v___x_150_; uint8_t v___x_151_; 
lean_dec(v_h__9_125_);
v___x_150_ = lean_unsigned_to_nat(9u);
v___x_151_ = lean_nat_dec_eq(v_x_116_, v___x_150_);
if (v___x_151_ == 0)
{
lean_object* v___x_152_; uint8_t v___x_153_; 
lean_dec(v_h__10_126_);
v___x_152_ = lean_unsigned_to_nat(10u);
v___x_153_ = lean_nat_dec_eq(v_x_116_, v___x_152_);
if (v___x_153_ == 0)
{
lean_object* v___x_154_; uint8_t v___x_155_; 
lean_dec(v_h__11_127_);
v___x_154_ = lean_unsigned_to_nat(11u);
v___x_155_ = lean_nat_dec_eq(v_x_116_, v___x_154_);
if (v___x_155_ == 0)
{
lean_object* v___x_156_; uint8_t v___x_157_; 
lean_dec(v_h__12_128_);
v___x_156_ = lean_unsigned_to_nat(12u);
v___x_157_ = lean_nat_dec_eq(v_x_116_, v___x_156_);
if (v___x_157_ == 0)
{
lean_object* v___x_158_; uint8_t v___x_159_; 
lean_dec(v_h__13_129_);
v___x_158_ = lean_unsigned_to_nat(13u);
v___x_159_ = lean_nat_dec_eq(v_x_116_, v___x_158_);
if (v___x_159_ == 0)
{
lean_object* v___x_160_; 
lean_dec(v_h__14_130_);
v___x_160_ = lean_apply_15(v_h__15_131_, v_x_116_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_160_;
}
else
{
lean_object* v___x_161_; lean_object* v___x_162_; 
lean_dec(v_h__15_131_);
lean_dec(v_x_116_);
v___x_161_ = lean_box(0);
v___x_162_ = lean_apply_1(v_h__14_130_, v___x_161_);
return v___x_162_;
}
}
else
{
lean_object* v___x_163_; lean_object* v___x_164_; 
lean_dec(v_h__15_131_);
lean_dec(v_h__14_130_);
lean_dec(v_x_116_);
v___x_163_ = lean_box(0);
v___x_164_ = lean_apply_1(v_h__13_129_, v___x_163_);
return v___x_164_;
}
}
else
{
lean_object* v___x_165_; lean_object* v___x_166_; 
lean_dec(v_h__15_131_);
lean_dec(v_h__14_130_);
lean_dec(v_h__13_129_);
lean_dec(v_x_116_);
v___x_165_ = lean_box(0);
v___x_166_ = lean_apply_1(v_h__12_128_, v___x_165_);
return v___x_166_;
}
}
else
{
lean_object* v___x_167_; lean_object* v___x_168_; 
lean_dec(v_h__15_131_);
lean_dec(v_h__14_130_);
lean_dec(v_h__13_129_);
lean_dec(v_h__12_128_);
lean_dec(v_x_116_);
v___x_167_ = lean_box(0);
v___x_168_ = lean_apply_1(v_h__11_127_, v___x_167_);
return v___x_168_;
}
}
else
{
lean_object* v___x_169_; lean_object* v___x_170_; 
lean_dec(v_h__15_131_);
lean_dec(v_h__14_130_);
lean_dec(v_h__13_129_);
lean_dec(v_h__12_128_);
lean_dec(v_h__11_127_);
lean_dec(v_x_116_);
v___x_169_ = lean_box(0);
v___x_170_ = lean_apply_1(v_h__10_126_, v___x_169_);
return v___x_170_;
}
}
else
{
lean_object* v___x_171_; lean_object* v___x_172_; 
lean_dec(v_h__15_131_);
lean_dec(v_h__14_130_);
lean_dec(v_h__13_129_);
lean_dec(v_h__12_128_);
lean_dec(v_h__11_127_);
lean_dec(v_h__10_126_);
lean_dec(v_x_116_);
v___x_171_ = lean_box(0);
v___x_172_ = lean_apply_1(v_h__9_125_, v___x_171_);
return v___x_172_;
}
}
else
{
lean_object* v___x_173_; lean_object* v___x_174_; 
lean_dec(v_h__15_131_);
lean_dec(v_h__14_130_);
lean_dec(v_h__13_129_);
lean_dec(v_h__12_128_);
lean_dec(v_h__11_127_);
lean_dec(v_h__10_126_);
lean_dec(v_h__9_125_);
lean_dec(v_x_116_);
v___x_173_ = lean_box(0);
v___x_174_ = lean_apply_1(v_h__8_124_, v___x_173_);
return v___x_174_;
}
}
else
{
lean_object* v___x_175_; lean_object* v___x_176_; 
lean_dec(v_h__15_131_);
lean_dec(v_h__14_130_);
lean_dec(v_h__13_129_);
lean_dec(v_h__12_128_);
lean_dec(v_h__11_127_);
lean_dec(v_h__10_126_);
lean_dec(v_h__9_125_);
lean_dec(v_h__8_124_);
lean_dec(v_x_116_);
v___x_175_ = lean_box(0);
v___x_176_ = lean_apply_1(v_h__7_123_, v___x_175_);
return v___x_176_;
}
}
else
{
lean_object* v___x_177_; lean_object* v___x_178_; 
lean_dec(v_h__15_131_);
lean_dec(v_h__14_130_);
lean_dec(v_h__13_129_);
lean_dec(v_h__12_128_);
lean_dec(v_h__11_127_);
lean_dec(v_h__10_126_);
lean_dec(v_h__9_125_);
lean_dec(v_h__8_124_);
lean_dec(v_h__7_123_);
lean_dec(v_x_116_);
v___x_177_ = lean_box(0);
v___x_178_ = lean_apply_1(v_h__6_122_, v___x_177_);
return v___x_178_;
}
}
else
{
lean_object* v___x_179_; lean_object* v___x_180_; 
lean_dec(v_h__15_131_);
lean_dec(v_h__14_130_);
lean_dec(v_h__13_129_);
lean_dec(v_h__12_128_);
lean_dec(v_h__11_127_);
lean_dec(v_h__10_126_);
lean_dec(v_h__9_125_);
lean_dec(v_h__8_124_);
lean_dec(v_h__7_123_);
lean_dec(v_h__6_122_);
lean_dec(v_x_116_);
v___x_179_ = lean_box(0);
v___x_180_ = lean_apply_1(v_h__5_121_, v___x_179_);
return v___x_180_;
}
}
else
{
lean_object* v___x_181_; lean_object* v___x_182_; 
lean_dec(v_h__15_131_);
lean_dec(v_h__14_130_);
lean_dec(v_h__13_129_);
lean_dec(v_h__12_128_);
lean_dec(v_h__11_127_);
lean_dec(v_h__10_126_);
lean_dec(v_h__9_125_);
lean_dec(v_h__8_124_);
lean_dec(v_h__7_123_);
lean_dec(v_h__6_122_);
lean_dec(v_h__5_121_);
lean_dec(v_x_116_);
v___x_181_ = lean_box(0);
v___x_182_ = lean_apply_1(v_h__4_120_, v___x_181_);
return v___x_182_;
}
}
else
{
lean_object* v___x_183_; lean_object* v___x_184_; 
lean_dec(v_h__15_131_);
lean_dec(v_h__14_130_);
lean_dec(v_h__13_129_);
lean_dec(v_h__12_128_);
lean_dec(v_h__11_127_);
lean_dec(v_h__10_126_);
lean_dec(v_h__9_125_);
lean_dec(v_h__8_124_);
lean_dec(v_h__7_123_);
lean_dec(v_h__6_122_);
lean_dec(v_h__5_121_);
lean_dec(v_h__4_120_);
lean_dec(v_x_116_);
v___x_183_ = lean_box(0);
v___x_184_ = lean_apply_1(v_h__3_119_, v___x_183_);
return v___x_184_;
}
}
else
{
lean_object* v___x_185_; lean_object* v___x_186_; 
lean_dec(v_h__15_131_);
lean_dec(v_h__14_130_);
lean_dec(v_h__13_129_);
lean_dec(v_h__12_128_);
lean_dec(v_h__11_127_);
lean_dec(v_h__10_126_);
lean_dec(v_h__9_125_);
lean_dec(v_h__8_124_);
lean_dec(v_h__7_123_);
lean_dec(v_h__6_122_);
lean_dec(v_h__5_121_);
lean_dec(v_h__4_120_);
lean_dec(v_h__3_119_);
lean_dec(v_x_116_);
v___x_185_ = lean_box(0);
v___x_186_ = lean_apply_1(v_h__2_118_, v___x_185_);
return v___x_186_;
}
}
else
{
lean_object* v___x_187_; lean_object* v___x_188_; 
lean_dec(v_h__15_131_);
lean_dec(v_h__14_130_);
lean_dec(v_h__13_129_);
lean_dec(v_h__12_128_);
lean_dec(v_h__11_127_);
lean_dec(v_h__10_126_);
lean_dec(v_h__9_125_);
lean_dec(v_h__8_124_);
lean_dec(v_h__7_123_);
lean_dec(v_h__6_122_);
lean_dec(v_h__5_121_);
lean_dec(v_h__4_120_);
lean_dec(v_h__3_119_);
lean_dec(v_h__2_118_);
lean_dec(v_x_116_);
v___x_187_ = lean_box(0);
v___x_188_ = lean_apply_1(v_h__1_117_, v___x_187_);
return v___x_188_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitAttnNet_0__TensorEngine_Rules_Bundles_aq_match__1_splitter___boxed(lean_object** _args){
lean_object* v_motive_189_ = _args[0];
lean_object* v_x_190_ = _args[1];
lean_object* v_h__1_191_ = _args[2];
lean_object* v_h__2_192_ = _args[3];
lean_object* v_h__3_193_ = _args[4];
lean_object* v_h__4_194_ = _args[5];
lean_object* v_h__5_195_ = _args[6];
lean_object* v_h__6_196_ = _args[7];
lean_object* v_h__7_197_ = _args[8];
lean_object* v_h__8_198_ = _args[9];
lean_object* v_h__9_199_ = _args[10];
lean_object* v_h__10_200_ = _args[11];
lean_object* v_h__11_201_ = _args[12];
lean_object* v_h__12_202_ = _args[13];
lean_object* v_h__13_203_ = _args[14];
lean_object* v_h__14_204_ = _args[15];
lean_object* v_h__15_205_ = _args[16];
_start:
{
lean_object* v_res_206_; 
v_res_206_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_WitAttnNet_0__TensorEngine_Rules_Bundles_aq_match__1_splitter(v_motive_189_, v_x_190_, v_h__1_191_, v_h__2_192_, v_h__3_193_, v_h__4_194_, v_h__5_195_, v_h__6_196_, v_h__7_197_, v_h__8_198_, v_h__9_199_, v_h__10_200_, v_h__11_201_, v_h__12_202_, v_h__13_203_, v_h__14_204_, v_h__15_205_);
return v_res_206_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_Restate(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitAttend(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitStatic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitAttnNet(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_Restate(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitAttend(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_WitStatic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_Bundles_anA = _init_lp_TensorEngine_TensorEngine_Rules_Bundles_anA();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Bundles_anA);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
