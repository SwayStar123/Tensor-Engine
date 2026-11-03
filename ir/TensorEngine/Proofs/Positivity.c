// Lean compiler output
// Module: TensorEngine.Proofs.Positivity
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Independence.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Generated.Positivity public import TensorEngine.Proofs.Composition.Gaussian public import TensorEngine.Proofs.Positivity.Attention public import TensorEngine.Proofs.Positivity.Conditioning public import TensorEngine.Proofs.Positivity.Elementwise public import TensorEngine.Proofs.Positivity.Norm public import TensorEngine.Proofs.Positivity.NormalizedResidual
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
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* l_Fin_cases___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_quarterTurn___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_quarterTurn___lam__0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_quarterTurn___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_quarterTurn___lam__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_quarterTurn___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_quarterTurn___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_quarterTurn___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_quarterTurn___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_quarterTurn___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_quarterTurn___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_quarterTurn___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_quarterTurn___closed__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_quarterTurn(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_quarterTurn___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Positivity_0__TensorEngine_rotationStack_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Positivity_0__TensorEngine_rotationStack_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Positivity_0__TensorEngine_rotationStack_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Positivity_0__TensorEngine_rotationStack_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_quarterTurn___lam__0(lean_object* v___y_1_){
_start:
{
lean_internal_panic_unreachable();
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_quarterTurn___lam__0___boxed(lean_object* v___y_2_){
_start:
{
lean_object* v_res_3_; 
v_res_3_ = lp_TensorEngine_TensorEngine_quarterTurn___lam__0(v___y_2_);
lean_dec(v___y_2_);
return v_res_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_quarterTurn___lam__1(lean_object* v___x_4_, lean_object* v___f_5_, lean_object* v___y_6_){
_start:
{
lean_object* v___x_7_; 
v___x_7_ = l_Fin_cases___redArg(v___x_4_, v___f_5_, v___y_6_);
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_quarterTurn___lam__1___boxed(lean_object* v___x_8_, lean_object* v___f_9_, lean_object* v___y_10_){
_start:
{
lean_object* v_res_11_; 
v_res_11_ = lp_TensorEngine_TensorEngine_quarterTurn___lam__1(v___x_8_, v___f_9_, v___y_10_);
lean_dec(v___y_10_);
lean_dec(v___x_8_);
return v_res_11_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_quarterTurn___closed__1(void){
_start:
{
lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; 
v___x_13_ = lean_unsigned_to_nat(2u);
v___x_14_ = lean_unsigned_to_nat(1u);
v___x_15_ = lean_nat_mod(v___x_14_, v___x_13_);
return v___x_15_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_quarterTurn___closed__2(void){
_start:
{
lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; 
v___x_16_ = lean_unsigned_to_nat(2u);
v___x_17_ = lean_unsigned_to_nat(0u);
v___x_18_ = lean_nat_mod(v___x_17_, v___x_16_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_quarterTurn(lean_object* v_v_19_, lean_object* v_a_20_){
_start:
{
lean_object* v___f_21_; lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___f_24_; lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___f_27_; lean_object* v___x_28_; 
v___f_21_ = ((lean_object*)(lp_TensorEngine_TensorEngine_quarterTurn___closed__0));
v___x_22_ = lean_obj_once(&lp_TensorEngine_TensorEngine_quarterTurn___closed__1, &lp_TensorEngine_TensorEngine_quarterTurn___closed__1_once, _init_lp_TensorEngine_TensorEngine_quarterTurn___closed__1);
lean_inc(v_v_19_);
v___x_23_ = lean_apply_1(v_v_19_, v___x_22_);
v___f_24_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_24_, 0, v___x_23_);
v___x_25_ = lean_obj_once(&lp_TensorEngine_TensorEngine_quarterTurn___closed__2, &lp_TensorEngine_TensorEngine_quarterTurn___closed__2_once, _init_lp_TensorEngine_TensorEngine_quarterTurn___closed__2);
v___x_26_ = lean_apply_1(v_v_19_, v___x_25_);
v___f_27_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_quarterTurn___lam__1___boxed), 3, 2);
lean_closure_set(v___f_27_, 0, v___x_26_);
lean_closure_set(v___f_27_, 1, v___f_21_);
v___x_28_ = l_Fin_cases___redArg(v___f_24_, v___f_27_, v_a_20_);
lean_dec_ref(v___f_24_);
return v___x_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_quarterTurn___boxed(lean_object* v_v_29_, lean_object* v_a_30_){
_start:
{
lean_object* v_res_31_; 
v_res_31_ = lp_TensorEngine_TensorEngine_quarterTurn(v_v_29_, v_a_30_);
lean_dec(v_a_30_);
return v_res_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Positivity_0__TensorEngine_rotationStack_match__1_splitter___redArg(lean_object* v_x_32_, lean_object* v_h__1_33_, lean_object* v_h__2_34_){
_start:
{
lean_object* v_zero_35_; uint8_t v_isZero_36_; 
v_zero_35_ = lean_unsigned_to_nat(0u);
v_isZero_36_ = lean_nat_dec_eq(v_x_32_, v_zero_35_);
if (v_isZero_36_ == 1)
{
lean_object* v___x_37_; lean_object* v___x_38_; 
lean_dec(v_h__2_34_);
v___x_37_ = lean_box(0);
v___x_38_ = lean_apply_1(v_h__1_33_, v___x_37_);
return v___x_38_;
}
else
{
lean_object* v_one_39_; lean_object* v_n_40_; lean_object* v___x_41_; 
lean_dec(v_h__1_33_);
v_one_39_ = lean_unsigned_to_nat(1u);
v_n_40_ = lean_nat_sub(v_x_32_, v_one_39_);
v___x_41_ = lean_apply_1(v_h__2_34_, v_n_40_);
return v___x_41_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Positivity_0__TensorEngine_rotationStack_match__1_splitter___redArg___boxed(lean_object* v_x_42_, lean_object* v_h__1_43_, lean_object* v_h__2_44_){
_start:
{
lean_object* v_res_45_; 
v_res_45_ = lp_TensorEngine___private_TensorEngine_Proofs_Positivity_0__TensorEngine_rotationStack_match__1_splitter___redArg(v_x_42_, v_h__1_43_, v_h__2_44_);
lean_dec(v_x_42_);
return v_res_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Positivity_0__TensorEngine_rotationStack_match__1_splitter(lean_object* v_motive_46_, lean_object* v_x_47_, lean_object* v_h__1_48_, lean_object* v_h__2_49_){
_start:
{
lean_object* v_zero_50_; uint8_t v_isZero_51_; 
v_zero_50_ = lean_unsigned_to_nat(0u);
v_isZero_51_ = lean_nat_dec_eq(v_x_47_, v_zero_50_);
if (v_isZero_51_ == 1)
{
lean_object* v___x_52_; lean_object* v___x_53_; 
lean_dec(v_h__2_49_);
v___x_52_ = lean_box(0);
v___x_53_ = lean_apply_1(v_h__1_48_, v___x_52_);
return v___x_53_;
}
else
{
lean_object* v_one_54_; lean_object* v_n_55_; lean_object* v___x_56_; 
lean_dec(v_h__1_48_);
v_one_54_ = lean_unsigned_to_nat(1u);
v_n_55_ = lean_nat_sub(v_x_47_, v_one_54_);
v___x_56_ = lean_apply_1(v_h__2_49_, v_n_55_);
return v___x_56_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Positivity_0__TensorEngine_rotationStack_match__1_splitter___boxed(lean_object* v_motive_57_, lean_object* v_x_58_, lean_object* v_h__1_59_, lean_object* v_h__2_60_){
_start:
{
lean_object* v_res_61_; 
v_res_61_ = lp_TensorEngine___private_TensorEngine_Proofs_Positivity_0__TensorEngine_rotationStack_match__1_splitter(v_motive_57_, v_x_58_, v_h__1_59_, v_h__2_60_);
lean_dec(v_x_58_);
return v_res_61_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Generated_Positivity(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Composition_Gaussian(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Positivity_Attention(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Positivity_Conditioning(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Positivity_Elementwise(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Positivity_Norm(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Positivity_NormalizedResidual(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Positivity(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Generated_Positivity(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Composition_Gaussian(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Positivity_Attention(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Positivity_Conditioning(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Positivity_Elementwise(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Positivity_Norm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Positivity_NormalizedResidual(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
