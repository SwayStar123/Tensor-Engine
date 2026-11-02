// Lean compiler output
// Module: TensorEngine.Proofs.RuleBundles.ResidualBundle
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.OpsReal.Elementwise public import TensorEngine.Proofs.RuleBundles.Residual public import TensorEngine.Proofs.RuleCheck.LinkBundlesBasic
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_Fin_cases___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_stackTerms___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_stackTerms___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_stackTerms___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_stackTerms(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_stackTerms___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_stackTerms___redArg___lam__0(lean_object* v_b_1_, lean_object* v_i_2_, lean_object* v_00_u03c9_3_, lean_object* v_kf_4_, lean_object* v_l_5_){
_start:
{
lean_object* v___x_6_; lean_object* v___f_7_; 
v___x_6_ = lean_apply_3(v_b_1_, v_l_5_, v_i_2_, v_00_u03c9_3_);
v___f_7_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_7_, 0, v___x_6_);
lean_closure_set(v___f_7_, 1, v_kf_4_);
return v___f_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_stackTerms___redArg(lean_object* v_kf_8_, lean_object* v_x_9_, lean_object* v_b_10_, lean_object* v_t_11_, lean_object* v_i_12_, lean_object* v_00_u03c9_13_){
_start:
{
lean_object* v___f_14_; lean_object* v___x_15_; lean_object* v___x_16_; 
lean_inc(v_00_u03c9_13_);
lean_inc(v_i_12_);
v___f_14_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_Bundles_stackTerms___redArg___lam__0), 5, 4);
lean_closure_set(v___f_14_, 0, v_b_10_);
lean_closure_set(v___f_14_, 1, v_i_12_);
lean_closure_set(v___f_14_, 2, v_00_u03c9_13_);
lean_closure_set(v___f_14_, 3, v_kf_8_);
v___x_15_ = lean_apply_2(v_x_9_, v_i_12_, v_00_u03c9_13_);
v___x_16_ = l_Fin_cases___redArg(v___x_15_, v___f_14_, v_t_11_);
lean_dec(v___x_15_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_stackTerms___redArg___boxed(lean_object* v_kf_17_, lean_object* v_x_18_, lean_object* v_b_19_, lean_object* v_t_20_, lean_object* v_i_21_, lean_object* v_00_u03c9_22_){
_start:
{
lean_object* v_res_23_; 
v_res_23_ = lp_TensorEngine_TensorEngine_Rules_Bundles_stackTerms___redArg(v_kf_17_, v_x_18_, v_b_19_, v_t_20_, v_i_21_, v_00_u03c9_22_);
lean_dec(v_t_20_);
return v_res_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_stackTerms(lean_object* v_m_24_, lean_object* v_00_u03a9_25_, lean_object* v_L_26_, lean_object* v_kf_27_, lean_object* v_x_28_, lean_object* v_b_29_, lean_object* v_t_30_, lean_object* v_i_31_, lean_object* v_00_u03c9_32_){
_start:
{
lean_object* v___x_33_; 
v___x_33_ = lp_TensorEngine_TensorEngine_Rules_Bundles_stackTerms___redArg(v_kf_27_, v_x_28_, v_b_29_, v_t_30_, v_i_31_, v_00_u03c9_32_);
return v___x_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Bundles_stackTerms___boxed(lean_object* v_m_34_, lean_object* v_00_u03a9_35_, lean_object* v_L_36_, lean_object* v_kf_37_, lean_object* v_x_38_, lean_object* v_b_39_, lean_object* v_t_40_, lean_object* v_i_41_, lean_object* v_00_u03c9_42_){
_start:
{
lean_object* v_res_43_; 
v_res_43_ = lp_TensorEngine_TensorEngine_Rules_Bundles_stackTerms(v_m_34_, v_00_u03a9_35_, v_L_36_, v_kf_37_, v_x_38_, v_b_39_, v_t_40_, v_i_41_, v_00_u03c9_42_);
lean_dec(v_t_40_);
lean_dec(v_L_36_);
lean_dec(v_m_34_);
return v_res_43_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_OpsReal_Elementwise(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_Residual(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkBundlesBasic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_ResidualBundle(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_OpsReal_Elementwise(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleBundles_Residual(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkBundlesBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
