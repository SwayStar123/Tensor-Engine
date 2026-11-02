// Lean compiler output
// Module: TensorEngine.Proofs.ResidualLimit.Init
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Ops.Elementwise public import TensorEngine.Proofs.ResidualLimit.Depth public import TensorEngine.Proofs.ResidualLimit.Gauss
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
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_strmL(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_init_u03c3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_init_u03c3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_init_u03c6(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_init_u03c6___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_Init_0__TensorEngine_Programs_ResNet_qrec_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_Init_0__TensorEngine_Programs_ResNet_qrec_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_Init_0__TensorEngine_Programs_ResNet_qrec_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_Init_0__TensorEngine_Programs_ResNet_qrec_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_init_u03c3(lean_object* v_s0_1_, lean_object* v_00_u03c3w_2_, lean_object* v_00_u03c3v_3_, lean_object* v_L_4_, lean_object* v_k_5_){
_start:
{
lean_object* v___x_6_; uint8_t v___x_7_; 
v___x_6_ = lean_unsigned_to_nat(0u);
v___x_7_ = lean_nat_dec_eq(v_k_5_, v___x_6_);
if (v___x_7_ == 0)
{
uint8_t v___x_8_; 
v___x_8_ = lean_nat_dec_le(v_k_5_, v_L_4_);
if (v___x_8_ == 0)
{
lean_inc(v_00_u03c3v_3_);
return v_00_u03c3v_3_;
}
else
{
lean_inc(v_00_u03c3w_2_);
return v_00_u03c3w_2_;
}
}
else
{
lean_inc(v_s0_1_);
return v_s0_1_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_init_u03c3___boxed(lean_object* v_s0_9_, lean_object* v_00_u03c3w_10_, lean_object* v_00_u03c3v_11_, lean_object* v_L_12_, lean_object* v_k_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine_TensorEngine_Programs_ResNet_init_u03c3(v_s0_9_, v_00_u03c3w_10_, v_00_u03c3v_11_, v_L_12_, v_k_13_);
lean_dec(v_k_13_);
lean_dec(v_L_12_);
lean_dec(v_00_u03c3v_11_);
lean_dec(v_00_u03c3w_10_);
lean_dec(v_s0_9_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_init_u03c6(lean_object* v_act_15_, lean_object* v_c_16_, lean_object* v_L_17_, lean_object* v_k_18_, lean_object* v_u_19_){
_start:
{
lean_object* v___x_20_; uint8_t v___x_21_; 
v___x_20_ = lean_unsigned_to_nat(1u);
v___x_21_ = lean_nat_dec_le(v___x_20_, v_k_18_);
if (v___x_21_ == 0)
{
lean_object* v___x_22_; 
lean_dec(v_u_19_);
lean_dec(v_k_18_);
lean_dec(v_c_16_);
lean_dec(v_act_15_);
v___x_22_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_22_;
}
else
{
uint8_t v___x_23_; 
v___x_23_ = lean_nat_dec_le(v_k_18_, v_L_17_);
if (v___x_23_ == 0)
{
lean_object* v___x_24_; 
lean_dec(v_u_19_);
lean_dec(v_k_18_);
lean_dec(v_c_16_);
lean_dec(v_act_15_);
v___x_24_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_24_;
}
else
{
lean_object* v___x_25_; lean_object* v___x_26_; 
v___x_25_ = lp_TensorEngine_TensorEngine_Programs_ResNet_strmL(v_c_16_, v_k_18_, v_u_19_);
v___x_26_ = lean_apply_1(v_act_15_, v___x_25_);
return v___x_26_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_init_u03c6___boxed(lean_object* v_act_27_, lean_object* v_c_28_, lean_object* v_L_29_, lean_object* v_k_30_, lean_object* v_u_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine_TensorEngine_Programs_ResNet_init_u03c6(v_act_27_, v_c_28_, v_L_29_, v_k_30_, v_u_31_);
lean_dec(v_L_29_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_Init_0__TensorEngine_Programs_ResNet_qrec_match__1_splitter___redArg(lean_object* v_x_33_, lean_object* v_h__1_34_, lean_object* v_h__2_35_){
_start:
{
lean_object* v_zero_36_; uint8_t v_isZero_37_; 
v_zero_36_ = lean_unsigned_to_nat(0u);
v_isZero_37_ = lean_nat_dec_eq(v_x_33_, v_zero_36_);
if (v_isZero_37_ == 1)
{
lean_object* v___x_38_; lean_object* v___x_39_; 
lean_dec(v_h__2_35_);
v___x_38_ = lean_box(0);
v___x_39_ = lean_apply_1(v_h__1_34_, v___x_38_);
return v___x_39_;
}
else
{
lean_object* v_one_40_; lean_object* v_n_41_; lean_object* v___x_42_; 
lean_dec(v_h__1_34_);
v_one_40_ = lean_unsigned_to_nat(1u);
v_n_41_ = lean_nat_sub(v_x_33_, v_one_40_);
v___x_42_ = lean_apply_1(v_h__2_35_, v_n_41_);
return v___x_42_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_Init_0__TensorEngine_Programs_ResNet_qrec_match__1_splitter___redArg___boxed(lean_object* v_x_43_, lean_object* v_h__1_44_, lean_object* v_h__2_45_){
_start:
{
lean_object* v_res_46_; 
v_res_46_ = lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_Init_0__TensorEngine_Programs_ResNet_qrec_match__1_splitter___redArg(v_x_43_, v_h__1_44_, v_h__2_45_);
lean_dec(v_x_43_);
return v_res_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_Init_0__TensorEngine_Programs_ResNet_qrec_match__1_splitter(lean_object* v_motive_47_, lean_object* v_x_48_, lean_object* v_h__1_49_, lean_object* v_h__2_50_){
_start:
{
lean_object* v_zero_51_; uint8_t v_isZero_52_; 
v_zero_51_ = lean_unsigned_to_nat(0u);
v_isZero_52_ = lean_nat_dec_eq(v_x_48_, v_zero_51_);
if (v_isZero_52_ == 1)
{
lean_object* v___x_53_; lean_object* v___x_54_; 
lean_dec(v_h__2_50_);
v___x_53_ = lean_box(0);
v___x_54_ = lean_apply_1(v_h__1_49_, v___x_53_);
return v___x_54_;
}
else
{
lean_object* v_one_55_; lean_object* v_n_56_; lean_object* v___x_57_; 
lean_dec(v_h__1_49_);
v_one_55_ = lean_unsigned_to_nat(1u);
v_n_56_ = lean_nat_sub(v_x_48_, v_one_55_);
v___x_57_ = lean_apply_1(v_h__2_50_, v_n_56_);
return v___x_57_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_Init_0__TensorEngine_Programs_ResNet_qrec_match__1_splitter___boxed(lean_object* v_motive_58_, lean_object* v_x_59_, lean_object* v_h__1_60_, lean_object* v_h__2_61_){
_start:
{
lean_object* v_res_62_; 
v_res_62_ = lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_Init_0__TensorEngine_Programs_ResNet_qrec_match__1_splitter(v_motive_58_, v_x_59_, v_h__1_60_, v_h__2_61_);
lean_dec(v_x_59_);
return v_res_62_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Elementwise(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Depth(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Gauss(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Init(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Ops_Elementwise(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Depth(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Gauss(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
