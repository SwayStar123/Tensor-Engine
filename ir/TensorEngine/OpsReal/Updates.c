// Lean compiler output
// Module: TensorEngine.OpsReal.Updates
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.LinearAlgebra.Matrix.BilinearForm public import TensorEngine.Ops.Updates public import TensorEngine.OpsReal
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_foldrTR___redArg(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_mathlib_Matrix_transpose___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Multiset_map___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0___lam__0(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0_spec__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0_spec__1___closed__0 = (const lean_object*)&lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0_spec__1___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0_spec__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__3(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__4(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__5(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__6(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__7(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__8(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_nsIter_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_nsIter_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_nsIter_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_nsIter_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_adamEma_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_adamEma_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_adamEma_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_adamEma_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__0(lean_object* v_X_1_, lean_object* v_a_2_, lean_object* v_j_3_){
_start:
{
lean_object* v___x_4_; 
v___x_4_ = lean_apply_2(v_X_1_, v_j_3_, v_a_2_);
return v___x_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__1(lean_object* v_X_5_, lean_object* v___y_6_, lean_object* v_j_7_){
_start:
{
lean_object* v___x_8_; 
v___x_8_ = lp_mathlib_Matrix_transpose___redArg(v_X_5_, v_j_7_, v___y_6_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__2(lean_object* v_X_9_, lean_object* v___y_10_, lean_object* v_j_11_){
_start:
{
lean_object* v___x_12_; 
v___x_12_ = lean_apply_2(v_X_9_, v___y_10_, v_j_11_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0___lam__0(lean_object* v_v_13_, lean_object* v_w_14_, lean_object* v_i_15_){
_start:
{
lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___f_18_; 
lean_inc(v_i_15_);
v___x_16_ = lean_apply_1(v_v_13_, v_i_15_);
v___x_17_ = lean_apply_1(v_w_14_, v_i_15_);
v___f_18_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_18_, 0, v___x_16_);
lean_closure_set(v___f_18_, 1, v___x_17_);
return v___f_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0_spec__1(lean_object* v_s_20_){
_start:
{
lean_object* v___f_21_; lean_object* v___x_22_; lean_object* v___x_23_; 
v___f_21_ = ((lean_object*)(lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0_spec__1___closed__0));
v___x_22_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_23_ = l_List_foldrTR___redArg(v___f_21_, v___x_22_, v_s_20_);
return v___x_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0___redArg(lean_object* v_s_24_, lean_object* v_f_25_){
_start:
{
lean_object* v___x_26_; lean_object* v___x_27_; 
v___x_26_ = lp_mathlib_Multiset_map___redArg(v_f_25_, v_s_24_);
v___x_27_ = lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0_spec__1(v___x_26_);
return v___x_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0(lean_object* v_q_28_, lean_object* v_v_29_, lean_object* v_w_30_){
_start:
{
lean_object* v___f_31_; lean_object* v___x_32_; lean_object* v___x_33_; 
v___f_31_ = lean_alloc_closure((void*)(lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0___lam__0), 3, 2);
lean_closure_set(v___f_31_, 0, v_v_29_);
lean_closure_set(v___f_31_, 1, v_w_30_);
v___x_32_ = l_List_finRange(v_q_28_);
v___x_33_ = lp_TensorEngine_Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0___redArg(v___x_32_, v___f_31_);
return v___x_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__3(lean_object* v_X_34_, lean_object* v_q_35_, lean_object* v___y_36_, lean_object* v___y_37_){
_start:
{
lean_object* v___f_38_; lean_object* v___f_39_; lean_object* v___x_40_; 
lean_inc(v_X_34_);
v___f_38_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__1), 3, 2);
lean_closure_set(v___f_38_, 0, v_X_34_);
lean_closure_set(v___f_38_, 1, v___y_37_);
v___f_39_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__2), 3, 2);
lean_closure_set(v___f_39_, 0, v_X_34_);
lean_closure_set(v___f_39_, 1, v___y_36_);
v___x_40_ = lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0(v_q_35_, v___f_39_, v___f_38_);
return v___x_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__4(lean_object* v___f_41_, lean_object* v_a_42_, lean_object* v_c_43_, lean_object* v_j_44_){
_start:
{
lean_object* v___x_45_; lean_object* v___f_46_; 
v___x_45_ = lean_apply_2(v___f_41_, v_a_42_, v_j_44_);
v___f_46_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_46_, 0, v_c_43_);
lean_closure_set(v___f_46_, 1, v___x_45_);
return v___f_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__5(lean_object* v_X_47_, lean_object* v_j_48_, lean_object* v_j_49_){
_start:
{
lean_object* v___x_50_; 
v___x_50_ = lp_mathlib_Matrix_transpose___redArg(v_X_47_, v_j_49_, v_j_48_);
return v___x_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__6(lean_object* v_X_51_, lean_object* v_j_52_, lean_object* v_j_53_){
_start:
{
lean_object* v___x_54_; 
v___x_54_ = lean_apply_2(v_X_51_, v_j_52_, v_j_53_);
return v___x_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__7(lean_object* v_X_55_, lean_object* v_q_56_, lean_object* v___f_57_, lean_object* v_j_58_){
_start:
{
lean_object* v___f_59_; lean_object* v___x_60_; 
v___f_59_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__6), 3, 2);
lean_closure_set(v___f_59_, 0, v_X_55_);
lean_closure_set(v___f_59_, 1, v_j_58_);
v___x_60_ = lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0(v_q_56_, v___f_59_, v___f_57_);
return v___x_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__8(lean_object* v_X_61_, lean_object* v_q_62_, lean_object* v___f_63_, lean_object* v_a_64_, lean_object* v_b_65_, lean_object* v_p_66_, lean_object* v___f_67_, lean_object* v_j_68_){
_start:
{
lean_object* v___f_69_; lean_object* v___f_70_; lean_object* v___x_71_; lean_object* v___f_72_; lean_object* v___x_73_; lean_object* v___f_74_; 
lean_inc(v_j_68_);
lean_inc(v_X_61_);
v___f_69_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__5), 3, 2);
lean_closure_set(v___f_69_, 0, v_X_61_);
lean_closure_set(v___f_69_, 1, v_j_68_);
v___f_70_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__7), 4, 3);
lean_closure_set(v___f_70_, 0, v_X_61_);
lean_closure_set(v___f_70_, 1, v_q_62_);
lean_closure_set(v___f_70_, 2, v___f_69_);
v___x_71_ = lean_apply_2(v___f_63_, v_a_64_, v_j_68_);
v___f_72_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_72_, 0, v_b_65_);
lean_closure_set(v___f_72_, 1, v___x_71_);
v___x_73_ = lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0(v_p_66_, v___f_67_, v___f_70_);
v___f_74_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_74_, 0, v___f_72_);
lean_closure_set(v___f_74_, 1, v___x_73_);
return v___f_74_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsStepMatrix(lean_object* v_p_75_, lean_object* v_q_76_, lean_object* v_a_77_, lean_object* v_b_78_, lean_object* v_c_79_, lean_object* v_X_80_, lean_object* v_a_81_, lean_object* v_a_82_){
_start:
{
lean_object* v___f_83_; lean_object* v___f_84_; lean_object* v___f_85_; lean_object* v___f_86_; lean_object* v___x_87_; lean_object* v___f_88_; lean_object* v___x_89_; lean_object* v___f_90_; 
lean_inc(v_a_82_);
lean_inc_n(v_X_80_, 3);
v___f_83_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__0), 3, 2);
lean_closure_set(v___f_83_, 0, v_X_80_);
lean_closure_set(v___f_83_, 1, v_a_82_);
lean_inc(v_q_76_);
v___f_84_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__3), 4, 2);
lean_closure_set(v___f_84_, 0, v_X_80_);
lean_closure_set(v___f_84_, 1, v_q_76_);
lean_inc_n(v_a_81_, 2);
lean_inc_ref(v___f_84_);
v___f_85_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__4), 4, 3);
lean_closure_set(v___f_85_, 0, v___f_84_);
lean_closure_set(v___f_85_, 1, v_a_81_);
lean_closure_set(v___f_85_, 2, v_c_79_);
lean_inc(v_p_75_);
v___f_86_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_nsStepMatrix___lam__8), 8, 7);
lean_closure_set(v___f_86_, 0, v_X_80_);
lean_closure_set(v___f_86_, 1, v_q_76_);
lean_closure_set(v___f_86_, 2, v___f_84_);
lean_closure_set(v___f_86_, 3, v_a_81_);
lean_closure_set(v___f_86_, 4, v_b_78_);
lean_closure_set(v___f_86_, 5, v_p_75_);
lean_closure_set(v___f_86_, 6, v___f_85_);
v___x_87_ = lean_apply_2(v_X_80_, v_a_81_, v_a_82_);
v___f_88_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_88_, 0, v_a_77_);
lean_closure_set(v___f_88_, 1, v___x_87_);
v___x_89_ = lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0(v_p_75_, v___f_86_, v___f_83_);
v___f_90_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_90_, 0, v___f_88_);
lean_closure_set(v___f_90_, 1, v___x_89_);
return v___f_90_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0(lean_object* v_00_u03b9_91_, lean_object* v_s_92_, lean_object* v_f_93_){
_start:
{
lean_object* v___x_94_; 
v___x_94_ = lp_TensorEngine_Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0___redArg(v_s_92_, v_f_93_);
return v___x_94_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_nsIter_match__1_splitter___redArg(lean_object* v_x_95_, lean_object* v_x_96_, lean_object* v_h__1_97_, lean_object* v_h__2_98_){
_start:
{
lean_object* v_zero_99_; uint8_t v_isZero_100_; 
v_zero_99_ = lean_unsigned_to_nat(0u);
v_isZero_100_ = lean_nat_dec_eq(v_x_95_, v_zero_99_);
if (v_isZero_100_ == 1)
{
lean_object* v___x_101_; 
lean_dec(v_h__2_98_);
v___x_101_ = lean_apply_1(v_h__1_97_, v_x_96_);
return v___x_101_;
}
else
{
lean_object* v_one_102_; lean_object* v_n_103_; lean_object* v___x_104_; 
lean_dec(v_h__1_97_);
v_one_102_ = lean_unsigned_to_nat(1u);
v_n_103_ = lean_nat_sub(v_x_95_, v_one_102_);
v___x_104_ = lean_apply_2(v_h__2_98_, v_n_103_, v_x_96_);
return v___x_104_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_nsIter_match__1_splitter___redArg___boxed(lean_object* v_x_105_, lean_object* v_x_106_, lean_object* v_h__1_107_, lean_object* v_h__2_108_){
_start:
{
lean_object* v_res_109_; 
v_res_109_ = lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_nsIter_match__1_splitter___redArg(v_x_105_, v_x_106_, v_h__1_107_, v_h__2_108_);
lean_dec(v_x_105_);
return v_res_109_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_nsIter_match__1_splitter(lean_object* v_00_u03b1_110_, lean_object* v_p_111_, lean_object* v_q_112_, lean_object* v_motive_113_, lean_object* v_x_114_, lean_object* v_x_115_, lean_object* v_h__1_116_, lean_object* v_h__2_117_){
_start:
{
lean_object* v_zero_118_; uint8_t v_isZero_119_; 
v_zero_118_ = lean_unsigned_to_nat(0u);
v_isZero_119_ = lean_nat_dec_eq(v_x_114_, v_zero_118_);
if (v_isZero_119_ == 1)
{
lean_object* v___x_120_; 
lean_dec(v_h__2_117_);
v___x_120_ = lean_apply_1(v_h__1_116_, v_x_115_);
return v___x_120_;
}
else
{
lean_object* v_one_121_; lean_object* v_n_122_; lean_object* v___x_123_; 
lean_dec(v_h__1_116_);
v_one_121_ = lean_unsigned_to_nat(1u);
v_n_122_ = lean_nat_sub(v_x_114_, v_one_121_);
v___x_123_ = lean_apply_2(v_h__2_117_, v_n_122_, v_x_115_);
return v___x_123_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_nsIter_match__1_splitter___boxed(lean_object* v_00_u03b1_124_, lean_object* v_p_125_, lean_object* v_q_126_, lean_object* v_motive_127_, lean_object* v_x_128_, lean_object* v_x_129_, lean_object* v_h__1_130_, lean_object* v_h__2_131_){
_start:
{
lean_object* v_res_132_; 
v_res_132_ = lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_nsIter_match__1_splitter(v_00_u03b1_124_, v_p_125_, v_q_126_, v_motive_127_, v_x_128_, v_x_129_, v_h__1_130_, v_h__2_131_);
lean_dec(v_x_128_);
lean_dec(v_q_126_);
lean_dec(v_p_125_);
return v_res_132_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_adamEma_match__1_splitter___redArg(lean_object* v_x_133_, lean_object* v_h__1_134_, lean_object* v_h__2_135_){
_start:
{
lean_object* v_zero_136_; uint8_t v_isZero_137_; 
v_zero_136_ = lean_unsigned_to_nat(0u);
v_isZero_137_ = lean_nat_dec_eq(v_x_133_, v_zero_136_);
if (v_isZero_137_ == 1)
{
lean_object* v___x_138_; lean_object* v___x_139_; 
lean_dec(v_h__2_135_);
v___x_138_ = lean_box(0);
v___x_139_ = lean_apply_1(v_h__1_134_, v___x_138_);
return v___x_139_;
}
else
{
lean_object* v_one_140_; lean_object* v_n_141_; lean_object* v___x_142_; 
lean_dec(v_h__1_134_);
v_one_140_ = lean_unsigned_to_nat(1u);
v_n_141_ = lean_nat_sub(v_x_133_, v_one_140_);
v___x_142_ = lean_apply_1(v_h__2_135_, v_n_141_);
return v___x_142_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_adamEma_match__1_splitter___redArg___boxed(lean_object* v_x_143_, lean_object* v_h__1_144_, lean_object* v_h__2_145_){
_start:
{
lean_object* v_res_146_; 
v_res_146_ = lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_adamEma_match__1_splitter___redArg(v_x_143_, v_h__1_144_, v_h__2_145_);
lean_dec(v_x_143_);
return v_res_146_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_adamEma_match__1_splitter(lean_object* v_motive_147_, lean_object* v_x_148_, lean_object* v_h__1_149_, lean_object* v_h__2_150_){
_start:
{
lean_object* v_zero_151_; uint8_t v_isZero_152_; 
v_zero_151_ = lean_unsigned_to_nat(0u);
v_isZero_152_ = lean_nat_dec_eq(v_x_148_, v_zero_151_);
if (v_isZero_152_ == 1)
{
lean_object* v___x_153_; lean_object* v___x_154_; 
lean_dec(v_h__2_150_);
v___x_153_ = lean_box(0);
v___x_154_ = lean_apply_1(v_h__1_149_, v___x_153_);
return v___x_154_;
}
else
{
lean_object* v_one_155_; lean_object* v_n_156_; lean_object* v___x_157_; 
lean_dec(v_h__1_149_);
v_one_155_ = lean_unsigned_to_nat(1u);
v_n_156_ = lean_nat_sub(v_x_148_, v_one_155_);
v___x_157_ = lean_apply_1(v_h__2_150_, v_n_156_);
return v___x_157_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_adamEma_match__1_splitter___boxed(lean_object* v_motive_158_, lean_object* v_x_159_, lean_object* v_h__1_160_, lean_object* v_h__2_161_){
_start:
{
lean_object* v_res_162_; 
v_res_162_ = lp_TensorEngine___private_TensorEngine_OpsReal_Updates_0__TensorEngine_Ops_adamEma_match__1_splitter(v_motive_158_, v_x_159_, v_h__1_160_, v_h__2_161_);
lean_dec(v_x_159_);
return v_res_162_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_LinearAlgebra_Matrix_BilinearForm(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Updates(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_OpsReal(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_OpsReal_Updates(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_LinearAlgebra_Matrix_BilinearForm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops_Updates(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_OpsReal(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
