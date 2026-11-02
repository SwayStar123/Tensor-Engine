// Lean compiler output
// Module: TensorEngine.Proofs.RatesPair.Sqrt
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.RatesPair.Row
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
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_ip___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_ip___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_ip(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_ip___lam__0(lean_object* v_A_1_, lean_object* v_a_2_, lean_object* v_B_3_, lean_object* v_b_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___f_7_; 
lean_inc(v_b_4_);
lean_inc(v_a_2_);
v___x_5_ = lean_apply_2(v_A_1_, v_a_2_, v_b_4_);
v___x_6_ = lean_apply_2(v_B_3_, v_a_2_, v_b_4_);
v___f_7_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_7_, 0, v___x_5_);
lean_closure_set(v___f_7_, 1, v___x_6_);
return v___f_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_ip___lam__1(lean_object* v_A_8_, lean_object* v_B_9_, lean_object* v___x_10_, lean_object* v_a_11_){
_start:
{
lean_object* v___f_12_; lean_object* v___x_13_; 
v___f_12_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_ip___lam__0), 4, 3);
lean_closure_set(v___f_12_, 0, v_A_8_);
lean_closure_set(v___f_12_, 1, v_a_11_);
lean_closure_set(v___f_12_, 2, v_B_9_);
v___x_13_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(v___x_10_, v___f_12_);
return v___x_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_ip(lean_object* v_K_14_, lean_object* v_A_15_, lean_object* v_B_16_){
_start:
{
lean_object* v___x_17_; lean_object* v___f_18_; lean_object* v___x_19_; 
v___x_17_ = l_List_finRange(v_K_14_);
lean_inc(v___x_17_);
v___f_18_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_ip___lam__1), 4, 3);
lean_closure_set(v___f_18_, 0, v_A_15_);
lean_closure_set(v___f_18_, 1, v_B_16_);
lean_closure_set(v___f_18_, 2, v___x_17_);
v___x_19_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(v___x_17_, v___f_18_);
return v___x_19_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RatesPair_Row(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RatesPair_Sqrt(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RatesPair_Row(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
