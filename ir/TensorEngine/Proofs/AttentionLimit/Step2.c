// Lean compiler output
// Module: TensorEngine.Proofs.AttentionLimit.Step2
// Imports: public import Init public meta import Init public import Mathlib.Algebra.BigOperators.Fin public import Mathlib.Basic.Real.Basic public import Mathlib.Tactic.Ring public import Mathlib.Tactic.Positivity public import Mathlib.Tactic.NormNum public import Mathlib.Tactic.FinCases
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2_c0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Step2_0__TensorEngine_Programs_AttnNet_Step2_P_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Step2_0__TensorEngine_Programs_AttnNet_Step2_P_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Step2_0__TensorEngine_Programs_AttnNet_Step2_P_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Step2_0__TensorEngine_Programs_AttnNet_Step2_P_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Step2_c0(lean_object* v_y_1_, lean_object* v_p_2_){
_start:
{
lean_object* v___x_3_; lean_object* v___f_4_; 
v___x_3_ = lean_apply_1(v_y_1_, v_p_2_);
v___f_4_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_4_, 0, v___x_3_);
return v___f_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Step2_0__TensorEngine_Programs_AttnNet_Step2_P_match__1_splitter___redArg(lean_object* v_x_5_, lean_object* v_x_6_, lean_object* v_h__1_7_, lean_object* v_h__2_8_, lean_object* v_h__3_9_){
_start:
{
lean_object* v_zero_10_; uint8_t v_isZero_11_; 
v_zero_10_ = lean_unsigned_to_nat(0u);
v_isZero_11_ = lean_nat_dec_eq(v_x_5_, v_zero_10_);
if (v_isZero_11_ == 1)
{
uint8_t v_isZero_12_; 
lean_dec(v_h__3_9_);
v_isZero_12_ = lean_nat_dec_eq(v_x_6_, v_zero_10_);
if (v_isZero_12_ == 1)
{
lean_object* v___x_13_; lean_object* v___x_14_; 
lean_dec(v_h__2_8_);
lean_dec(v_x_6_);
v___x_13_ = lean_box(0);
v___x_14_ = lean_apply_1(v_h__1_7_, v___x_13_);
return v___x_14_;
}
else
{
lean_object* v_one_15_; lean_object* v_n_16_; uint8_t v_isZero_17_; lean_object* v___x_18_; lean_object* v___x_19_; 
lean_dec(v_h__1_7_);
v_one_15_ = lean_unsigned_to_nat(1u);
v_n_16_ = lean_nat_sub(v_x_6_, v_one_15_);
lean_dec(v_x_6_);
v_isZero_17_ = lean_nat_dec_eq(v_n_16_, v_zero_10_);
lean_dec(v_n_16_);
v___x_18_ = lean_box(0);
v___x_19_ = lean_apply_1(v_h__2_8_, v___x_18_);
return v___x_19_;
}
}
else
{
lean_object* v_one_20_; lean_object* v_n_21_; uint8_t v_isZero_22_; lean_object* v___x_23_; 
lean_dec(v_h__2_8_);
lean_dec(v_h__1_7_);
v_one_20_ = lean_unsigned_to_nat(1u);
v_n_21_ = lean_nat_sub(v_x_5_, v_one_20_);
v_isZero_22_ = lean_nat_dec_eq(v_n_21_, v_zero_10_);
lean_dec(v_n_21_);
v___x_23_ = lean_apply_1(v_h__3_9_, v_x_6_);
return v___x_23_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Step2_0__TensorEngine_Programs_AttnNet_Step2_P_match__1_splitter___redArg___boxed(lean_object* v_x_24_, lean_object* v_x_25_, lean_object* v_h__1_26_, lean_object* v_h__2_27_, lean_object* v_h__3_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Step2_0__TensorEngine_Programs_AttnNet_Step2_P_match__1_splitter___redArg(v_x_24_, v_x_25_, v_h__1_26_, v_h__2_27_, v_h__3_28_);
lean_dec(v_x_24_);
return v_res_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Step2_0__TensorEngine_Programs_AttnNet_Step2_P_match__1_splitter(lean_object* v_motive_30_, lean_object* v_x_31_, lean_object* v_x_32_, lean_object* v_h__1_33_, lean_object* v_h__2_34_, lean_object* v_h__3_35_){
_start:
{
lean_object* v_zero_36_; uint8_t v_isZero_37_; 
v_zero_36_ = lean_unsigned_to_nat(0u);
v_isZero_37_ = lean_nat_dec_eq(v_x_31_, v_zero_36_);
if (v_isZero_37_ == 1)
{
uint8_t v_isZero_38_; 
lean_dec(v_h__3_35_);
v_isZero_38_ = lean_nat_dec_eq(v_x_32_, v_zero_36_);
if (v_isZero_38_ == 1)
{
lean_object* v___x_39_; lean_object* v___x_40_; 
lean_dec(v_h__2_34_);
lean_dec(v_x_32_);
v___x_39_ = lean_box(0);
v___x_40_ = lean_apply_1(v_h__1_33_, v___x_39_);
return v___x_40_;
}
else
{
lean_object* v_one_41_; lean_object* v_n_42_; uint8_t v_isZero_43_; lean_object* v___x_44_; lean_object* v___x_45_; 
lean_dec(v_h__1_33_);
v_one_41_ = lean_unsigned_to_nat(1u);
v_n_42_ = lean_nat_sub(v_x_32_, v_one_41_);
lean_dec(v_x_32_);
v_isZero_43_ = lean_nat_dec_eq(v_n_42_, v_zero_36_);
lean_dec(v_n_42_);
v___x_44_ = lean_box(0);
v___x_45_ = lean_apply_1(v_h__2_34_, v___x_44_);
return v___x_45_;
}
}
else
{
lean_object* v_one_46_; lean_object* v_n_47_; uint8_t v_isZero_48_; lean_object* v___x_49_; 
lean_dec(v_h__2_34_);
lean_dec(v_h__1_33_);
v_one_46_ = lean_unsigned_to_nat(1u);
v_n_47_ = lean_nat_sub(v_x_31_, v_one_46_);
v_isZero_48_ = lean_nat_dec_eq(v_n_47_, v_zero_36_);
lean_dec(v_n_47_);
v___x_49_ = lean_apply_1(v_h__3_35_, v_x_32_);
return v___x_49_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Step2_0__TensorEngine_Programs_AttnNet_Step2_P_match__1_splitter___boxed(lean_object* v_motive_50_, lean_object* v_x_51_, lean_object* v_x_52_, lean_object* v_h__1_53_, lean_object* v_h__2_54_, lean_object* v_h__3_55_){
_start:
{
lean_object* v_res_56_; 
v_res_56_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Step2_0__TensorEngine_Programs_AttnNet_Step2_P_match__1_splitter(v_motive_50_, v_x_51_, v_x_52_, v_h__1_53_, v_h__2_54_, v_h__3_55_);
lean_dec(v_x_51_);
return v_res_56_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Fin(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Basic_Real_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_Ring(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_Positivity(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_NormNum(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_FinCases(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Step2(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Fin(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Basic_Real_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_Ring(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_Positivity(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_NormNum(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_FinCases(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
