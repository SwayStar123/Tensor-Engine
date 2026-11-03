// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.TrainWit2
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Blocks.TrainWit public import TensorEngine.Proofs.Programs.OddGauss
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
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_batteries_List_pwFilter___redArg(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Multiset_map___redArg(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_uSet___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___redArg___lam__0___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___redArg___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_image___at___00TensorEngine_Blocks_uSet_spec__0___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_image___at___00TensorEngine_Blocks_uSet_spec__0___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_uSet(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_uSet___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_image___at___00TensorEngine_Blocks_uSet_spec__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_image___at___00TensorEngine_Blocks_uSet_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twVA___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twVA___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twVA(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twVA___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_uSet___lam__0(lean_object* v_dh_1_, lean_object* v___x_2_, lean_object* v_c_3_){
_start:
{
lean_object* v___x_4_; lean_object* v_toFun_5_; lean_object* v___x_7_; uint8_t v_isShared_8_; uint8_t v_isSharedCheck_13_; 
v___x_4_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_1_);
v_toFun_5_ = lean_ctor_get(v___x_4_, 0);
v_isSharedCheck_13_ = !lean_is_exclusive(v___x_4_);
if (v_isSharedCheck_13_ == 0)
{
lean_object* v_unused_14_; 
v_unused_14_ = lean_ctor_get(v___x_4_, 1);
lean_dec(v_unused_14_);
v___x_7_ = v___x_4_;
v_isShared_8_ = v_isSharedCheck_13_;
goto v_resetjp_6_;
}
else
{
lean_inc(v_toFun_5_);
lean_dec(v___x_4_);
v___x_7_ = lean_box(0);
v_isShared_8_ = v_isSharedCheck_13_;
goto v_resetjp_6_;
}
v_resetjp_6_:
{
lean_object* v___x_10_; 
if (v_isShared_8_ == 0)
{
lean_ctor_set(v___x_7_, 1, v_c_3_);
lean_ctor_set(v___x_7_, 0, v___x_2_);
v___x_10_ = v___x_7_;
goto v_reusejp_9_;
}
else
{
lean_object* v_reuseFailAlloc_12_; 
v_reuseFailAlloc_12_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_12_, 0, v___x_2_);
lean_ctor_set(v_reuseFailAlloc_12_, 1, v_c_3_);
v___x_10_ = v_reuseFailAlloc_12_;
goto v_reusejp_9_;
}
v_reusejp_9_:
{
lean_object* v___x_11_; 
v___x_11_ = lean_apply_1(v_toFun_5_, v___x_10_);
return v___x_11_;
}
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___redArg___lam__0(lean_object* v_a_15_, lean_object* v_b_16_){
_start:
{
uint8_t v___x_17_; 
v___x_17_ = lean_nat_dec_eq(v_a_15_, v_b_16_);
if (v___x_17_ == 0)
{
uint8_t v___x_18_; 
v___x_18_ = 1;
return v___x_18_;
}
else
{
uint8_t v___x_19_; 
v___x_19_ = 0;
return v___x_19_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___redArg___lam__0___boxed(lean_object* v_a_20_, lean_object* v_b_21_){
_start:
{
uint8_t v_res_22_; lean_object* v_r_23_; 
v_res_22_ = lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___redArg___lam__0(v_a_20_, v_b_21_);
lean_dec(v_b_21_);
lean_dec(v_a_20_);
v_r_23_ = lean_box(v_res_22_);
return v_r_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___redArg(lean_object* v_l_25_){
_start:
{
lean_object* v___f_26_; lean_object* v___x_27_; 
v___f_26_ = ((lean_object*)(lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___redArg___closed__0));
v___x_27_ = lp_batteries_List_pwFilter___redArg(v___f_26_, v_l_25_);
return v___x_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1(lean_object* v___x_28_, lean_object* v_s_29_){
_start:
{
lean_object* v___x_30_; 
v___x_30_ = lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___redArg(v_s_29_);
return v___x_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1___boxed(lean_object* v___x_31_, lean_object* v_s_32_){
_start:
{
lean_object* v_res_33_; 
v_res_33_ = lp_TensorEngine_Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1(v___x_31_, v_s_32_);
lean_dec(v___x_31_);
return v_res_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0(lean_object* v___x_34_, lean_object* v_s_35_){
_start:
{
lean_object* v___x_36_; 
v___x_36_ = lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___redArg(v_s_35_);
return v___x_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0___boxed(lean_object* v___x_37_, lean_object* v_s_38_){
_start:
{
lean_object* v_res_39_; 
v_res_39_ = lp_TensorEngine_Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0(v___x_37_, v_s_38_);
lean_dec(v___x_37_);
return v_res_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_image___at___00TensorEngine_Blocks_uSet_spec__0___redArg(lean_object* v___x_40_, lean_object* v_f_41_, lean_object* v_s_42_){
_start:
{
lean_object* v___x_43_; lean_object* v___x_44_; 
v___x_43_ = lp_mathlib_Multiset_map___redArg(v_f_41_, v_s_42_);
v___x_44_ = lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___redArg(v___x_43_);
return v___x_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_image___at___00TensorEngine_Blocks_uSet_spec__0___redArg___boxed(lean_object* v___x_45_, lean_object* v_f_46_, lean_object* v_s_47_){
_start:
{
lean_object* v_res_48_; 
v_res_48_ = lp_TensorEngine_Finset_image___at___00TensorEngine_Blocks_uSet_spec__0___redArg(v___x_45_, v_f_46_, v_s_47_);
lean_dec(v___x_45_);
return v_res_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_uSet(lean_object* v_S_49_, lean_object* v_dh_50_){
_start:
{
lean_object* v___x_51_; lean_object* v___x_52_; lean_object* v___f_53_; lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; 
v___x_51_ = lean_unsigned_to_nat(4u);
v___x_52_ = lean_nat_mul(v___x_51_, v_S_49_);
lean_inc(v___x_52_);
lean_inc(v_dh_50_);
v___f_53_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_uSet___lam__0), 3, 2);
lean_closure_set(v___f_53_, 0, v_dh_50_);
lean_closure_set(v___f_53_, 1, v___x_52_);
v___x_54_ = lean_unsigned_to_nat(1u);
v___x_55_ = lean_nat_add(v___x_52_, v___x_54_);
lean_dec(v___x_52_);
v___x_56_ = lean_nat_mul(v___x_55_, v_dh_50_);
lean_dec(v___x_55_);
v___x_57_ = l_List_finRange(v_dh_50_);
v___x_58_ = lp_TensorEngine_Finset_image___at___00TensorEngine_Blocks_uSet_spec__0___redArg(v___x_56_, v___f_53_, v___x_57_);
lean_dec(v___x_56_);
return v___x_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_uSet___boxed(lean_object* v_S_59_, lean_object* v_dh_60_){
_start:
{
lean_object* v_res_61_; 
v_res_61_ = lp_TensorEngine_TensorEngine_Blocks_uSet(v_S_59_, v_dh_60_);
lean_dec(v_S_59_);
return v_res_61_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_image___at___00TensorEngine_Blocks_uSet_spec__0(lean_object* v___x_62_, lean_object* v_00_u03b1_63_, lean_object* v_f_64_, lean_object* v_s_65_){
_start:
{
lean_object* v___x_66_; 
v___x_66_ = lp_TensorEngine_Finset_image___at___00TensorEngine_Blocks_uSet_spec__0___redArg(v___x_62_, v_f_64_, v_s_65_);
return v___x_66_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_image___at___00TensorEngine_Blocks_uSet_spec__0___boxed(lean_object* v___x_67_, lean_object* v_00_u03b1_68_, lean_object* v_f_69_, lean_object* v_s_70_){
_start:
{
lean_object* v_res_71_; 
v_res_71_ = lp_TensorEngine_Finset_image___at___00TensorEngine_Blocks_uSet_spec__0(v___x_67_, v_00_u03b1_68_, v_f_69_, v_s_70_);
lean_dec(v___x_67_);
return v_res_71_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2(lean_object* v___x_72_, lean_object* v_l_73_){
_start:
{
lean_object* v___x_74_; 
v___x_74_ = lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___redArg(v_l_73_);
return v___x_74_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2___boxed(lean_object* v___x_75_, lean_object* v_l_76_){
_start:
{
lean_object* v_res_77_; 
v_res_77_ = lp_TensorEngine_List_dedup___at___00Multiset_dedup___at___00Multiset_toFinset___at___00Finset_image___at___00TensorEngine_Blocks_uSet_spec__0_spec__0_spec__1_spec__2(v___x_75_, v_l_76_);
lean_dec(v___x_75_);
return v_res_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twVA___redArg(lean_object* v_S_78_, lean_object* v_dh_79_, lean_object* v_q_80_){
_start:
{
lean_object* v___x_81_; lean_object* v_toFun_82_; lean_object* v___x_84_; uint8_t v_isShared_85_; uint8_t v_isSharedCheck_108_; 
v___x_81_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_79_);
v_toFun_82_ = lean_ctor_get(v___x_81_, 0);
v_isSharedCheck_108_ = !lean_is_exclusive(v___x_81_);
if (v_isSharedCheck_108_ == 0)
{
lean_object* v_unused_109_; 
v_unused_109_ = lean_ctor_get(v___x_81_, 1);
lean_dec(v_unused_109_);
v___x_84_ = v___x_81_;
v_isShared_85_ = v_isSharedCheck_108_;
goto v_resetjp_83_;
}
else
{
lean_inc(v_toFun_82_);
lean_dec(v___x_81_);
v___x_84_ = lean_box(0);
v_isShared_85_ = v_isSharedCheck_108_;
goto v_resetjp_83_;
}
v_resetjp_83_:
{
lean_object* v___x_86_; lean_object* v___x_87_; lean_object* v___x_88_; lean_object* v___x_90_; 
v___x_86_ = lean_unsigned_to_nat(2u);
v___x_87_ = lean_nat_mul(v___x_86_, v_S_78_);
v___x_88_ = lean_unsigned_to_nat(0u);
if (v_isShared_85_ == 0)
{
lean_ctor_set(v___x_84_, 1, v___x_88_);
lean_ctor_set(v___x_84_, 0, v___x_87_);
v___x_90_ = v___x_84_;
goto v_reusejp_89_;
}
else
{
lean_object* v_reuseFailAlloc_107_; 
v_reuseFailAlloc_107_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_107_, 0, v___x_87_);
lean_ctor_set(v_reuseFailAlloc_107_, 1, v___x_88_);
v___x_90_ = v_reuseFailAlloc_107_;
goto v_reusejp_89_;
}
v_reusejp_89_:
{
lean_object* v___x_91_; uint8_t v___x_92_; 
lean_inc(v_toFun_82_);
v___x_91_ = lean_apply_1(v_toFun_82_, v___x_90_);
v___x_92_ = lean_nat_dec_eq(v_q_80_, v___x_91_);
lean_dec(v___x_91_);
if (v___x_92_ == 0)
{
lean_object* v___x_93_; lean_object* v___x_94_; lean_object* v___x_95_; lean_object* v___x_96_; uint8_t v___x_97_; 
v___x_93_ = lean_unsigned_to_nat(3u);
v___x_94_ = lean_nat_mul(v___x_93_, v_S_78_);
v___x_95_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_95_, 0, v___x_94_);
lean_ctor_set(v___x_95_, 1, v___x_88_);
lean_inc(v_toFun_82_);
v___x_96_ = lean_apply_1(v_toFun_82_, v___x_95_);
v___x_97_ = lean_nat_dec_eq(v_q_80_, v___x_96_);
lean_dec(v___x_96_);
if (v___x_97_ == 0)
{
lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; uint8_t v___x_102_; 
v___x_98_ = lean_unsigned_to_nat(4u);
v___x_99_ = lean_nat_mul(v___x_98_, v_S_78_);
v___x_100_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_100_, 0, v___x_99_);
lean_ctor_set(v___x_100_, 1, v___x_88_);
v___x_101_ = lean_apply_1(v_toFun_82_, v___x_100_);
v___x_102_ = lean_nat_dec_eq(v_q_80_, v___x_101_);
lean_dec(v___x_101_);
if (v___x_102_ == 0)
{
lean_object* v___x_103_; 
v___x_103_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_103_;
}
else
{
lean_object* v___x_104_; 
v___x_104_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_104_;
}
}
else
{
lean_object* v___x_105_; 
lean_dec(v_toFun_82_);
v___x_105_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_105_;
}
}
else
{
lean_object* v___x_106_; 
lean_dec(v_toFun_82_);
v___x_106_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_106_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twVA___redArg___boxed(lean_object* v_S_110_, lean_object* v_dh_111_, lean_object* v_q_112_){
_start:
{
lean_object* v_res_113_; 
v_res_113_ = lp_TensorEngine_TensorEngine_Blocks_twVA___redArg(v_S_110_, v_dh_111_, v_q_112_);
lean_dec(v_q_112_);
lean_dec(v_S_110_);
return v_res_113_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twVA(lean_object* v_S_114_, lean_object* v_dh_115_, lean_object* v_hdh_116_, lean_object* v_q_117_){
_start:
{
lean_object* v___x_118_; 
v___x_118_ = lp_TensorEngine_TensorEngine_Blocks_twVA___redArg(v_S_114_, v_dh_115_, v_q_117_);
return v___x_118_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twVA___boxed(lean_object* v_S_119_, lean_object* v_dh_120_, lean_object* v_hdh_121_, lean_object* v_q_122_){
_start:
{
lean_object* v_res_123_; 
v_res_123_ = lp_TensorEngine_TensorEngine_Blocks_twVA(v_S_119_, v_dh_120_, v_hdh_121_, v_q_122_);
lean_dec(v_q_122_);
lean_dec(v_S_119_);
return v_res_123_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainWit(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_OddGauss(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainWit2(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainWit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_OddGauss(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
