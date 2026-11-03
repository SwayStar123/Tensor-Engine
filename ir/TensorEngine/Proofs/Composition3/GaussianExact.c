// Lean compiler output
// Module: TensorEngine.Proofs.Composition3.GaussianExact
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Independence.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import Mathlib.Data.Finset.Basic public import Mathlib.MeasureTheory.Measure.MeasureSpaceDef public import Mathlib.Probability.Distributions.Gaussian.Real public import Mathlib.Basic.Real.Basic public import Mathlib.Tactic.Ring public import Mathlib.Tactic.Linarith public import Mathlib.Tactic.Positivity public import Mathlib.Tactic.FunProp public import Mathlib.Tactic.NormNum public import TensorEngine.Proofs.Composition3.Claims public import TensorEngine.Proofs.Composition3.Gaussian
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Comp3_gU___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Comp3_gU(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Comp3_gU___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Comp3_gV___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Comp3_gV(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Comp3_gV___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Composition3_GaussianExact_0__TensorEngine_Comp3_deepGaussianMlp_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Composition3_GaussianExact_0__TensorEngine_Comp3_deepGaussianMlp_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Composition3_GaussianExact_0__TensorEngine_Comp3_deepGaussianMlp_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Composition3_GaussianExact_0__TensorEngine_Comp3_deepGaussianMlp_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Comp3_gU___redArg(lean_object* v_l_1_, lean_object* v_00_u03c9_2_, lean_object* v_j_3_, lean_object* v_p_4_){
_start:
{
lean_object* v___x_5_; lean_object* v_fst_6_; lean_object* v___x_8_; uint8_t v_isShared_9_; uint8_t v_isSharedCheck_14_; 
v___x_5_ = lean_apply_1(v_00_u03c9_2_, v_l_1_);
v_fst_6_ = lean_ctor_get(v___x_5_, 0);
v_isSharedCheck_14_ = !lean_is_exclusive(v___x_5_);
if (v_isSharedCheck_14_ == 0)
{
lean_object* v_unused_15_; 
v_unused_15_ = lean_ctor_get(v___x_5_, 1);
lean_dec(v_unused_15_);
v___x_8_ = v___x_5_;
v_isShared_9_ = v_isSharedCheck_14_;
goto v_resetjp_7_;
}
else
{
lean_inc(v_fst_6_);
lean_dec(v___x_5_);
v___x_8_ = lean_box(0);
v_isShared_9_ = v_isSharedCheck_14_;
goto v_resetjp_7_;
}
v_resetjp_7_:
{
lean_object* v___x_11_; 
if (v_isShared_9_ == 0)
{
lean_ctor_set(v___x_8_, 1, v_p_4_);
lean_ctor_set(v___x_8_, 0, v_j_3_);
v___x_11_ = v___x_8_;
goto v_reusejp_10_;
}
else
{
lean_object* v_reuseFailAlloc_13_; 
v_reuseFailAlloc_13_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_13_, 0, v_j_3_);
lean_ctor_set(v_reuseFailAlloc_13_, 1, v_p_4_);
v___x_11_ = v_reuseFailAlloc_13_;
goto v_reusejp_10_;
}
v_reusejp_10_:
{
lean_object* v___x_12_; 
v___x_12_ = lean_apply_1(v_fst_6_, v___x_11_);
return v___x_12_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Comp3_gU(lean_object* v_n_16_, lean_object* v_m_17_, lean_object* v_l_18_, lean_object* v_00_u03c9_19_, lean_object* v_j_20_, lean_object* v_p_21_){
_start:
{
lean_object* v___x_22_; 
v___x_22_ = lp_TensorEngine_TensorEngine_Comp3_gU___redArg(v_l_18_, v_00_u03c9_19_, v_j_20_, v_p_21_);
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Comp3_gU___boxed(lean_object* v_n_23_, lean_object* v_m_24_, lean_object* v_l_25_, lean_object* v_00_u03c9_26_, lean_object* v_j_27_, lean_object* v_p_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine_TensorEngine_Comp3_gU(v_n_23_, v_m_24_, v_l_25_, v_00_u03c9_26_, v_j_27_, v_p_28_);
lean_dec(v_m_24_);
lean_dec(v_n_23_);
return v_res_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Comp3_gV___redArg(lean_object* v_l_30_, lean_object* v_00_u03c9_31_, lean_object* v_i_32_, lean_object* v_j_33_){
_start:
{
lean_object* v___x_34_; lean_object* v_snd_35_; lean_object* v___x_37_; uint8_t v_isShared_38_; uint8_t v_isSharedCheck_43_; 
v___x_34_ = lean_apply_1(v_00_u03c9_31_, v_l_30_);
v_snd_35_ = lean_ctor_get(v___x_34_, 1);
v_isSharedCheck_43_ = !lean_is_exclusive(v___x_34_);
if (v_isSharedCheck_43_ == 0)
{
lean_object* v_unused_44_; 
v_unused_44_ = lean_ctor_get(v___x_34_, 0);
lean_dec(v_unused_44_);
v___x_37_ = v___x_34_;
v_isShared_38_ = v_isSharedCheck_43_;
goto v_resetjp_36_;
}
else
{
lean_inc(v_snd_35_);
lean_dec(v___x_34_);
v___x_37_ = lean_box(0);
v_isShared_38_ = v_isSharedCheck_43_;
goto v_resetjp_36_;
}
v_resetjp_36_:
{
lean_object* v___x_40_; 
if (v_isShared_38_ == 0)
{
lean_ctor_set(v___x_37_, 1, v_j_33_);
lean_ctor_set(v___x_37_, 0, v_i_32_);
v___x_40_ = v___x_37_;
goto v_reusejp_39_;
}
else
{
lean_object* v_reuseFailAlloc_42_; 
v_reuseFailAlloc_42_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_42_, 0, v_i_32_);
lean_ctor_set(v_reuseFailAlloc_42_, 1, v_j_33_);
v___x_40_ = v_reuseFailAlloc_42_;
goto v_reusejp_39_;
}
v_reusejp_39_:
{
lean_object* v___x_41_; 
v___x_41_ = lean_apply_1(v_snd_35_, v___x_40_);
return v___x_41_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Comp3_gV(lean_object* v_n_45_, lean_object* v_m_46_, lean_object* v_l_47_, lean_object* v_00_u03c9_48_, lean_object* v_i_49_, lean_object* v_j_50_){
_start:
{
lean_object* v___x_51_; 
v___x_51_ = lp_TensorEngine_TensorEngine_Comp3_gV___redArg(v_l_47_, v_00_u03c9_48_, v_i_49_, v_j_50_);
return v___x_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Comp3_gV___boxed(lean_object* v_n_52_, lean_object* v_m_53_, lean_object* v_l_54_, lean_object* v_00_u03c9_55_, lean_object* v_i_56_, lean_object* v_j_57_){
_start:
{
lean_object* v_res_58_; 
v_res_58_ = lp_TensorEngine_TensorEngine_Comp3_gV(v_n_52_, v_m_53_, v_l_54_, v_00_u03c9_55_, v_i_56_, v_j_57_);
lean_dec(v_m_53_);
lean_dec(v_n_52_);
return v_res_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Composition3_GaussianExact_0__TensorEngine_Comp3_deepGaussianMlp_match__1_splitter___redArg(lean_object* v_x_59_, lean_object* v_h__1_60_, lean_object* v_h__2_61_){
_start:
{
lean_object* v_zero_62_; uint8_t v_isZero_63_; 
v_zero_62_ = lean_unsigned_to_nat(0u);
v_isZero_63_ = lean_nat_dec_eq(v_x_59_, v_zero_62_);
if (v_isZero_63_ == 1)
{
lean_object* v___x_64_; lean_object* v___x_65_; 
lean_dec(v_h__2_61_);
v___x_64_ = lean_box(0);
v___x_65_ = lean_apply_1(v_h__1_60_, v___x_64_);
return v___x_65_;
}
else
{
lean_object* v_one_66_; lean_object* v_n_67_; lean_object* v___x_68_; 
lean_dec(v_h__1_60_);
v_one_66_ = lean_unsigned_to_nat(1u);
v_n_67_ = lean_nat_sub(v_x_59_, v_one_66_);
v___x_68_ = lean_apply_1(v_h__2_61_, v_n_67_);
return v___x_68_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Composition3_GaussianExact_0__TensorEngine_Comp3_deepGaussianMlp_match__1_splitter___redArg___boxed(lean_object* v_x_69_, lean_object* v_h__1_70_, lean_object* v_h__2_71_){
_start:
{
lean_object* v_res_72_; 
v_res_72_ = lp_TensorEngine___private_TensorEngine_Proofs_Composition3_GaussianExact_0__TensorEngine_Comp3_deepGaussianMlp_match__1_splitter___redArg(v_x_69_, v_h__1_70_, v_h__2_71_);
lean_dec(v_x_69_);
return v_res_72_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Composition3_GaussianExact_0__TensorEngine_Comp3_deepGaussianMlp_match__1_splitter(lean_object* v_motive_73_, lean_object* v_x_74_, lean_object* v_h__1_75_, lean_object* v_h__2_76_){
_start:
{
lean_object* v_zero_77_; uint8_t v_isZero_78_; 
v_zero_77_ = lean_unsigned_to_nat(0u);
v_isZero_78_ = lean_nat_dec_eq(v_x_74_, v_zero_77_);
if (v_isZero_78_ == 1)
{
lean_object* v___x_79_; lean_object* v___x_80_; 
lean_dec(v_h__2_76_);
v___x_79_ = lean_box(0);
v___x_80_ = lean_apply_1(v_h__1_75_, v___x_79_);
return v___x_80_;
}
else
{
lean_object* v_one_81_; lean_object* v_n_82_; lean_object* v___x_83_; 
lean_dec(v_h__1_75_);
v_one_81_ = lean_unsigned_to_nat(1u);
v_n_82_ = lean_nat_sub(v_x_74_, v_one_81_);
v___x_83_ = lean_apply_1(v_h__2_76_, v_n_82_);
return v___x_83_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Composition3_GaussianExact_0__TensorEngine_Comp3_deepGaussianMlp_match__1_splitter___boxed(lean_object* v_motive_84_, lean_object* v_x_85_, lean_object* v_h__1_86_, lean_object* v_h__2_87_){
_start:
{
lean_object* v_res_88_; 
v_res_88_ = lp_TensorEngine___private_TensorEngine_Proofs_Composition3_GaussianExact_0__TensorEngine_Comp3_deepGaussianMlp_match__1_splitter(v_motive_84_, v_x_85_, v_h__1_86_, v_h__2_87_);
lean_dec(v_x_85_);
return v_res_88_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Data_Finset_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Measure_MeasureSpaceDef(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Basic_Real_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_Ring(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_Linarith(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_Positivity(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_FunProp(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_NormNum(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Composition3_Claims(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Composition3_Gaussian(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Composition3_GaussianExact(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Independence_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Data_Finset_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_MeasureTheory_Measure_MeasureSpaceDef(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Basic_Real_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_Ring(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_Linarith(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_Positivity(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_FunProp(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_NormNum(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Composition3_Claims(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Composition3_Gaussian(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
