// Lean compiler output
// Module: TensorEngine.Proofs.RatesPair.Moments
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Rates.Gaussian public import TensorEngine.Proofs.RatesPair.Row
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
lean_object* lp_mathlib_abs___at___00EReal_abs_spec__0(lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_l1___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_l1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_tz___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_tz(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_colsum___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_colsum(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_l1sum___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_l1sum___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_l1sum(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_l1___lam__0(lean_object* v_y_1_, lean_object* v_a_2_){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; 
v___x_3_ = lean_apply_1(v_y_1_, v_a_2_);
v___x_4_ = lp_mathlib_abs___at___00EReal_abs_spec__0(v___x_3_);
return v___x_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_l1(lean_object* v_K_5_, lean_object* v_y_6_){
_start:
{
lean_object* v___f_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
v___f_7_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_l1___lam__0), 2, 1);
lean_closure_set(v___f_7_, 0, v_y_6_);
v___x_8_ = l_List_finRange(v_K_5_);
v___x_9_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(v___x_8_, v___f_7_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_tz___lam__0(lean_object* v_00_u03b1_10_, lean_object* v_z_11_, lean_object* v_c_12_){
_start:
{
lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___f_16_; 
lean_inc(v_c_12_);
v___x_13_ = lean_apply_1(v_00_u03b1_10_, v_c_12_);
v___x_14_ = lean_apply_1(v_z_11_, v_c_12_);
v___x_15_ = lp_mathlib_abs___at___00EReal_abs_spec__0(v___x_14_);
v___f_16_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_16_, 0, v___x_13_);
lean_closure_set(v___f_16_, 1, v___x_15_);
return v___f_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_tz(lean_object* v_K_17_, lean_object* v_00_u03b1_18_, lean_object* v_z_19_){
_start:
{
lean_object* v___f_20_; lean_object* v___x_21_; lean_object* v___x_22_; 
v___f_20_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_tz___lam__0), 3, 2);
lean_closure_set(v___f_20_, 0, v_00_u03b1_18_);
lean_closure_set(v___f_20_, 1, v_z_19_);
v___x_21_ = l_List_finRange(v_K_17_);
v___x_22_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(v___x_21_, v___f_20_);
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_colsum___lam__0(lean_object* v_M_23_, lean_object* v_c_24_, lean_object* v_a_25_){
_start:
{
lean_object* v___x_26_; lean_object* v___x_27_; 
v___x_26_ = lean_apply_2(v_M_23_, v_a_25_, v_c_24_);
v___x_27_ = lp_mathlib_abs___at___00EReal_abs_spec__0(v___x_26_);
return v___x_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_colsum(lean_object* v_K_28_, lean_object* v_M_29_, lean_object* v_c_30_){
_start:
{
lean_object* v___f_31_; lean_object* v___x_32_; lean_object* v___x_33_; 
v___f_31_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_colsum___lam__0), 3, 2);
lean_closure_set(v___f_31_, 0, v_M_29_);
lean_closure_set(v___f_31_, 1, v_c_30_);
v___x_32_ = l_List_finRange(v_K_28_);
v___x_33_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(v___x_32_, v___f_31_);
return v___x_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_l1sum___lam__0(lean_object* v_M_34_, lean_object* v_a_35_, lean_object* v_c_36_){
_start:
{
lean_object* v___x_37_; lean_object* v___x_38_; 
v___x_37_ = lean_apply_2(v_M_34_, v_a_35_, v_c_36_);
v___x_38_ = lp_mathlib_abs___at___00EReal_abs_spec__0(v___x_37_);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_l1sum___lam__1(lean_object* v_M_39_, lean_object* v___x_40_, lean_object* v_a_41_){
_start:
{
lean_object* v___f_42_; lean_object* v___x_43_; 
v___f_42_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_l1sum___lam__0), 3, 2);
lean_closure_set(v___f_42_, 0, v_M_39_);
lean_closure_set(v___f_42_, 1, v_a_41_);
v___x_43_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(v___x_40_, v___f_42_);
return v___x_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesPair_l1sum(lean_object* v_K_44_, lean_object* v_M_45_){
_start:
{
lean_object* v___x_46_; lean_object* v___f_47_; lean_object* v___x_48_; 
v___x_46_ = l_List_finRange(v_K_44_);
lean_inc(v___x_46_);
v___f_47_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesPair_l1sum___lam__1), 3, 2);
lean_closure_set(v___f_47_, 0, v_M_45_);
lean_closure_set(v___f_47_, 1, v___x_46_);
v___x_48_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_RatesPair_fro2_spec__0___redArg(v___x_46_, v___f_47_);
return v___x_48_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Rates_Gaussian(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RatesPair_Row(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RatesPair_Moments(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Rates_Gaussian(builtin);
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
