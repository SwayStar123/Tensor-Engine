// Lean compiler output
// Module: TensorEngine.Proofs.RatesPair.Defs
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Limits.Defs public import TensorEngine.Proofs.Rates.PairDefs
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
lean_object* l_Fin_cases___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4_spec__5(lean_object*);
lean_object* lp_mathlib_Multiset_map___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_foldrTR___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_refl(lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_fro2___lam__0(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_fro2___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_fro2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_trK___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_trK(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_quad___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_quad___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_quad(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_RatesPair_varC0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_RatesPair_varC0___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_RatesPair_varC0___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_RatesPair_varC0___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_varC0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1_spec__3___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1_spec__3___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1_spec__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__1___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__2___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__3___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__4(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__6(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__6___boxed(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_RatesPair_covMat___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___closed__0;
static const lean_closure_object lp_TensorEngine_TensorEngine_RatesPair_covMat___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_RatesPair_covMat___closed__1_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_RatesPair_covMat___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__1___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_RatesPair_covMat___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_fro2___lam__0(lean_object* v_A_1_, lean_object* v_a_2_, lean_object* v_b_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_4_ = lean_apply_2(v_A_1_, v_a_2_, v_b_3_);
v___x_5_ = lean_unsigned_to_nat(2u);
v___x_6_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_5_, v___x_4_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0_spec__0(lean_object* v_s_8_){
_start:
{
lean_object* v___f_9_; lean_object* v___x_10_; lean_object* v___x_11_; 
v___f_9_ = ((lean_object*)(lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0_spec__0___closed__0));
v___x_10_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_11_ = l_List_foldrTR___redArg(v___f_9_, v___x_10_, v_s_8_);
return v___x_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(lean_object* v_s_12_, lean_object* v_f_13_){
_start:
{
lean_object* v___x_14_; lean_object* v___x_15_; 
v___x_14_ = lp_mathlib_Multiset_map___redArg(v_f_13_, v_s_12_);
v___x_15_ = lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0_spec__0(v___x_14_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_fro2___lam__1(lean_object* v_A_16_, lean_object* v___x_17_, lean_object* v_a_18_){
_start:
{
lean_object* v___f_19_; lean_object* v___x_20_; 
v___f_19_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_fro2___lam__0), 3, 2);
lean_closure_set(v___f_19_, 0, v_A_16_);
lean_closure_set(v___f_19_, 1, v_a_18_);
v___x_20_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(v___x_17_, v___f_19_);
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_fro2(lean_object* v_K_21_, lean_object* v_A_22_){
_start:
{
lean_object* v___x_23_; lean_object* v___f_24_; lean_object* v___x_25_; 
v___x_23_ = l_List_finRange(v_K_21_);
lean_inc(v___x_23_);
v___f_24_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_fro2___lam__1), 3, 2);
lean_closure_set(v___f_24_, 0, v_A_22_);
lean_closure_set(v___f_24_, 1, v___x_23_);
v___x_25_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(v___x_23_, v___f_24_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0(lean_object* v_00_u03b9_26_, lean_object* v_s_27_, lean_object* v_f_28_){
_start:
{
lean_object* v___x_29_; 
v___x_29_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(v_s_27_, v_f_28_);
return v___x_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_trK___lam__0(lean_object* v_A_30_, lean_object* v_a_31_){
_start:
{
lean_object* v___x_32_; 
lean_inc(v_a_31_);
v___x_32_ = lean_apply_2(v_A_30_, v_a_31_, v_a_31_);
return v___x_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_trK(lean_object* v_K_33_, lean_object* v_A_34_){
_start:
{
lean_object* v___f_35_; lean_object* v___x_36_; lean_object* v___x_37_; 
v___f_35_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_trK___lam__0), 2, 1);
lean_closure_set(v___f_35_, 0, v_A_34_);
v___x_36_ = l_List_finRange(v_K_33_);
v___x_37_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(v___x_36_, v___f_35_);
return v___x_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_quad___lam__0(lean_object* v_S_38_, lean_object* v_a_39_, lean_object* v_v_40_, lean_object* v_b_41_){
_start:
{
lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___f_44_; 
lean_inc(v_b_41_);
v___x_42_ = lean_apply_2(v_S_38_, v_a_39_, v_b_41_);
v___x_43_ = lean_apply_1(v_v_40_, v_b_41_);
v___f_44_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_44_, 0, v___x_42_);
lean_closure_set(v___f_44_, 1, v___x_43_);
return v___f_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_quad___lam__1(lean_object* v_S_45_, lean_object* v_v_46_, lean_object* v___x_47_, lean_object* v_a_48_){
_start:
{
lean_object* v___f_49_; lean_object* v___x_50_; lean_object* v___x_51_; lean_object* v___f_52_; 
lean_inc(v_v_46_);
lean_inc(v_a_48_);
v___f_49_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_quad___lam__0), 4, 3);
lean_closure_set(v___f_49_, 0, v_S_45_);
lean_closure_set(v___f_49_, 1, v_a_48_);
lean_closure_set(v___f_49_, 2, v_v_46_);
v___x_50_ = lean_apply_1(v_v_46_, v_a_48_);
v___x_51_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(v___x_47_, v___f_49_);
v___f_52_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_52_, 0, v___x_50_);
lean_closure_set(v___f_52_, 1, v___x_51_);
return v___f_52_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_quad(lean_object* v_K_53_, lean_object* v_S_54_, lean_object* v_v_55_){
_start:
{
lean_object* v___x_56_; lean_object* v___f_57_; lean_object* v___x_58_; 
v___x_56_ = l_List_finRange(v_K_53_);
lean_inc(v___x_56_);
v___f_57_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_quad___lam__1), 4, 3);
lean_closure_set(v___f_57_, 0, v_S_54_);
lean_closure_set(v___f_57_, 1, v_v_55_);
lean_closure_set(v___f_57_, 2, v___x_56_);
v___x_58_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(v___x_56_, v___f_57_);
return v___x_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1___lam__0(lean_object* v___x_59_, lean_object* v_x_60_){
_start:
{
lean_inc_ref(v___x_59_);
return v___x_59_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1___lam__0___boxed(lean_object* v___x_61_, lean_object* v_x_62_){
_start:
{
lean_object* v_res_63_; 
v_res_63_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1___lam__0(v___x_61_, v_x_62_);
lean_dec(v_x_62_);
lean_dec_ref(v___x_61_);
return v_res_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1(lean_object* v_a_64_){
_start:
{
lean_object* v___x_65_; lean_object* v___f_66_; 
v___x_65_ = lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4_spec__5(v_a_64_);
v___f_66_ = lean_alloc_closure((void*)(lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1___lam__0___boxed), 2, 1);
lean_closure_set(v___f_66_, 0, v___x_65_);
return v___f_66_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0(lean_object* v_a_67_){
_start:
{
lean_object* v___x_68_; 
v___x_68_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1(v_a_67_);
return v___x_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0(lean_object* v_a_69_){
_start:
{
lean_object* v___x_70_; 
v___x_70_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1(v_a_69_);
return v___x_70_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_RatesPair_varC0___closed__0(void){
_start:
{
lean_object* v___x_71_; lean_object* v___x_72_; 
v___x_71_ = lean_unsigned_to_nat(3u);
v___x_72_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1(v___x_71_);
return v___x_72_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_RatesPair_varC0___closed__1(void){
_start:
{
lean_object* v___x_73_; lean_object* v___x_74_; 
v___x_73_ = lean_unsigned_to_nat(12u);
v___x_74_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1(v___x_73_);
return v___x_74_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_varC0(lean_object* v_A_75_, lean_object* v_B_76_, lean_object* v_K_77_, lean_object* v_tS_78_){
_start:
{
lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___f_82_; lean_object* v___x_83_; lean_object* v___x_84_; lean_object* v___f_85_; lean_object* v___f_86_; lean_object* v___x_87_; lean_object* v___x_88_; lean_object* v___f_89_; lean_object* v___x_90_; lean_object* v___x_91_; lean_object* v___f_92_; lean_object* v___x_93_; lean_object* v___f_94_; lean_object* v___f_95_; 
v___x_79_ = lean_obj_once(&lp_TensorEngine_TensorEngine_RatesPair_varC0___closed__0, &lp_TensorEngine_TensorEngine_RatesPair_varC0___closed__0_once, _init_lp_TensorEngine_TensorEngine_RatesPair_varC0___closed__0);
v___x_80_ = lean_unsigned_to_nat(2u);
v___x_81_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_80_, v_A_75_);
v___f_82_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_82_, 0, v___x_79_);
lean_closure_set(v___f_82_, 1, v___x_81_);
v___x_83_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1(v_K_77_);
lean_inc_ref(v___x_83_);
v___x_84_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_80_, v___x_83_);
v___f_85_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_85_, 0, v___f_82_);
lean_closure_set(v___f_85_, 1, v___x_84_);
lean_inc(v_tS_78_);
v___f_86_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_86_, 0, v___f_85_);
lean_closure_set(v___f_86_, 1, v_tS_78_);
v___x_87_ = lean_obj_once(&lp_TensorEngine_TensorEngine_RatesPair_varC0___closed__1, &lp_TensorEngine_TensorEngine_RatesPair_varC0___closed__1_once, _init_lp_TensorEngine_TensorEngine_RatesPair_varC0___closed__1);
v___x_88_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_80_, v_B_76_);
v___f_89_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_89_, 0, v___x_87_);
lean_closure_set(v___f_89_, 1, v___x_88_);
v___x_90_ = lean_unsigned_to_nat(4u);
v___x_91_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_90_, v___x_83_);
v___f_92_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_92_, 0, v___f_89_);
lean_closure_set(v___f_92_, 1, v___x_91_);
v___x_93_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_80_, v_tS_78_);
v___f_94_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_94_, 0, v___f_92_);
lean_closure_set(v___f_94_, 1, v___x_93_);
v___f_95_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_95_, 0, v___f_86_);
lean_closure_set(v___f_95_, 1, v___f_94_);
return v___f_95_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1_spec__3___redArg___lam__0(lean_object* v_x_96_, lean_object* v_x_97_){
_start:
{
lean_inc_ref(v_x_96_);
return v_x_96_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed(lean_object* v_x_98_, lean_object* v_x_99_){
_start:
{
lean_object* v_res_100_; 
v_res_100_ = lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1_spec__3___redArg___lam__0(v_x_98_, v_x_99_);
lean_dec(v_x_99_);
lean_dec_ref(v_x_98_);
return v_res_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1_spec__3___redArg(lean_object* v_x_101_){
_start:
{
lean_object* v___f_102_; 
v___f_102_ = lean_alloc_closure((void*)(lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_102_, 0, v_x_101_);
return v___f_102_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1_spec__3(lean_object* v_inst_103_, lean_object* v_inst_104_, lean_object* v_x_105_){
_start:
{
lean_object* v___f_106_; 
v___f_106_ = lean_alloc_closure((void*)(lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_RatesPair_varC0_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_106_, 0, v_x_105_);
return v___f_106_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__0(lean_object* v___y_107_, lean_object* v___y_108_){
_start:
{
lean_internal_panic_unreachable();
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__0___boxed(lean_object* v___y_109_, lean_object* v___y_110_){
_start:
{
lean_object* v_res_111_; 
v_res_111_ = lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__0(v___y_109_, v___y_110_);
lean_dec(v___y_110_);
lean_dec(v___y_109_);
return v_res_111_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__1(lean_object* v___y_112_){
_start:
{
lean_internal_panic_unreachable();
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__1___boxed(lean_object* v___y_113_){
_start:
{
lean_object* v_res_114_; 
v_res_114_ = lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__1(v___y_113_);
lean_dec(v___y_113_);
return v_res_114_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__2(lean_object* v_b_115_, lean_object* v___f_116_, lean_object* v___y_117_){
_start:
{
lean_object* v___x_118_; 
v___x_118_ = l_Fin_cases___redArg(v_b_115_, v___f_116_, v___y_117_);
return v___x_118_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__2___boxed(lean_object* v_b_119_, lean_object* v___f_120_, lean_object* v___y_121_){
_start:
{
lean_object* v_res_122_; 
v_res_122_ = lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__2(v_b_119_, v___f_120_, v___y_121_);
lean_dec(v___y_121_);
lean_dec(v_b_119_);
return v_res_122_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__3(lean_object* v_c_123_, lean_object* v___f_124_, lean_object* v___y_125_){
_start:
{
lean_object* v___x_126_; 
v___x_126_ = l_Fin_cases___redArg(v_c_123_, v___f_124_, v___y_125_);
return v___x_126_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__3___boxed(lean_object* v_c_127_, lean_object* v___f_128_, lean_object* v___y_129_){
_start:
{
lean_object* v_res_130_; 
v_res_130_ = lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__3(v_c_127_, v___f_128_, v___y_129_);
lean_dec(v___y_129_);
lean_dec(v_c_127_);
return v_res_130_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__4(lean_object* v___f_131_, lean_object* v___f_132_, lean_object* v___y_133_, lean_object* v___y_134_){
_start:
{
lean_object* v___x_86__overap_135_; lean_object* v___x_136_; 
v___x_86__overap_135_ = l_Fin_cases___redArg(v___f_131_, v___f_132_, v___y_133_);
v___x_136_ = lean_apply_1(v___x_86__overap_135_, v___y_134_);
return v___x_136_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__4___boxed(lean_object* v___f_137_, lean_object* v___f_138_, lean_object* v___y_139_, lean_object* v___y_140_){
_start:
{
lean_object* v_res_141_; 
v_res_141_ = lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__4(v___f_137_, v___f_138_, v___y_139_, v___y_140_);
lean_dec(v___y_139_);
lean_dec(v___f_137_);
return v_res_141_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__6(lean_object* v_a_142_, lean_object* v___f_143_, lean_object* v___y_144_){
_start:
{
lean_object* v___x_145_; 
v___x_145_ = l_Fin_cases___redArg(v_a_142_, v___f_143_, v___y_144_);
return v___x_145_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__6___boxed(lean_object* v_a_146_, lean_object* v___f_147_, lean_object* v___y_148_){
_start:
{
lean_object* v_res_149_; 
v_res_149_ = lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__6(v_a_146_, v___f_147_, v___y_148_);
lean_dec(v___y_148_);
lean_dec(v_a_146_);
return v_res_149_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_RatesPair_covMat___closed__0(void){
_start:
{
lean_object* v___x_150_; 
v___x_150_ = lp_mathlib_Equiv_refl(lean_box(0));
return v___x_150_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_covMat(lean_object* v_S_153_, lean_object* v_a_154_, lean_object* v_a_155_){
_start:
{
lean_object* v_a_156_; lean_object* v_c_157_; lean_object* v_b_158_; lean_object* v___x_159_; lean_object* v_toFun_160_; lean_object* v___f_161_; lean_object* v___f_162_; lean_object* v___f_163_; lean_object* v___f_164_; lean_object* v___f_165_; lean_object* v___f_166_; lean_object* v___f_167_; lean_object* v___f_168_; lean_object* v___x_169_; 
v_a_156_ = lean_ctor_get(v_S_153_, 0);
lean_inc(v_a_156_);
v_c_157_ = lean_ctor_get(v_S_153_, 1);
lean_inc_n(v_c_157_, 2);
v_b_158_ = lean_ctor_get(v_S_153_, 2);
lean_inc(v_b_158_);
lean_dec_ref(v_S_153_);
v___x_159_ = lean_obj_once(&lp_TensorEngine_TensorEngine_RatesPair_covMat___closed__0, &lp_TensorEngine_TensorEngine_RatesPair_covMat___closed__0_once, _init_lp_TensorEngine_TensorEngine_RatesPair_covMat___closed__0);
v_toFun_160_ = lean_ctor_get(v___x_159_, 0);
v___f_161_ = ((lean_object*)(lp_TensorEngine_TensorEngine_RatesPair_covMat___closed__1));
v___f_162_ = ((lean_object*)(lp_TensorEngine_TensorEngine_RatesPair_covMat___closed__2));
v___f_163_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__2___boxed), 3, 2);
lean_closure_set(v___f_163_, 0, v_b_158_);
lean_closure_set(v___f_163_, 1, v___f_162_);
v___f_164_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__3___boxed), 3, 2);
lean_closure_set(v___f_164_, 0, v_c_157_);
lean_closure_set(v___f_164_, 1, v___f_163_);
v___f_165_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__4___boxed), 4, 2);
lean_closure_set(v___f_165_, 0, v___f_164_);
lean_closure_set(v___f_165_, 1, v___f_161_);
v___f_166_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__3___boxed), 3, 2);
lean_closure_set(v___f_166_, 0, v_c_157_);
lean_closure_set(v___f_166_, 1, v___f_162_);
v___f_167_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__6___boxed), 3, 2);
lean_closure_set(v___f_167_, 0, v_a_156_);
lean_closure_set(v___f_167_, 1, v___f_166_);
v___f_168_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_covMat___lam__4___boxed), 4, 2);
lean_closure_set(v___f_168_, 0, v___f_167_);
lean_closure_set(v___f_168_, 1, v___f_165_);
lean_inc(v_toFun_160_);
v___x_169_ = lean_apply_3(v_toFun_160_, v___f_168_, v_a_154_, v_a_155_);
return v___x_169_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Limits_Defs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Rates_PairDefs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RatesPair_Defs(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Limits_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Rates_PairDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
