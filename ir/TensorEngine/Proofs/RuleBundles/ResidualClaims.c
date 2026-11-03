// Lean compiler output
// Module: TensorEngine.Proofs.RuleBundles.ResidualClaims
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.RuleBundles.ResidualBundle public import TensorEngine.Proofs.RuleCheck.Link4Basic public import TensorEngine.Proofs.RuleCheck.Sizes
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
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_ResidualClaims_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_ResidualClaims_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_ResidualClaims_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_ResidualClaims_0__TensorEngine_Rules_streamChg_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_ResidualClaims_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(3u);
v___x_2_ = lean_unsigned_to_nat(2u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_ResidualClaims_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg(lean_object* v_x_4_, lean_object* v_h__1_5_, lean_object* v_h__2_6_){
_start:
{
lean_object* v___x_7_; uint8_t v___x_8_; 
v___x_7_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_ResidualClaims_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0, &lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_ResidualClaims_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_ResidualClaims_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0);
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_ResidualClaims_0__TensorEngine_Rules_streamChg_match__1_splitter(lean_object* v_motive_12_, lean_object* v_x_13_, lean_object* v_h__1_14_, lean_object* v_h__2_15_){
_start:
{
lean_object* v___x_16_; uint8_t v___x_17_; 
v___x_16_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_ResidualClaims_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0, &lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_ResidualClaims_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_RuleBundles_ResidualClaims_0__TensorEngine_Rules_streamChg_match__1_splitter___redArg___closed__0);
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
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_ResidualBundle(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link4Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Sizes(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_ResidualClaims(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_ResidualBundle(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link4Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Sizes(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
