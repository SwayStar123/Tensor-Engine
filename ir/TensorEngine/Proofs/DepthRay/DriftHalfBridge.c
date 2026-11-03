// Lean compiler output
// Module: TensorEngine.Proofs.DepthRay.DriftHalfBridge
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Calculus.Deriv.Prod public import TensorEngine.Proofs.DepthRay.DriftHalf public import TensorEngine.Proofs.ResidualLimit.Net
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
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalfBridge_0__TensorEngine_Programs_ResNet_netX_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalfBridge_0__TensorEngine_Programs_ResNet_netX_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalfBridge_0__TensorEngine_Programs_ResNet_netX_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalfBridge_0__TensorEngine_Programs_ResNet_netX_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Zof___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Zof___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Zof(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Zof___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalfBridge_0__TensorEngine_Programs_ResNet_netX_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
lean_object* v_zero_4_; uint8_t v_isZero_5_; 
v_zero_4_ = lean_unsigned_to_nat(0u);
v_isZero_5_ = lean_nat_dec_eq(v_x_1_, v_zero_4_);
if (v_isZero_5_ == 1)
{
lean_object* v___x_6_; lean_object* v___x_7_; 
lean_dec(v_h__2_3_);
v___x_6_ = lean_box(0);
v___x_7_ = lean_apply_1(v_h__1_2_, v___x_6_);
return v___x_7_;
}
else
{
lean_object* v_one_8_; lean_object* v_n_9_; lean_object* v___x_10_; 
lean_dec(v_h__1_2_);
v_one_8_ = lean_unsigned_to_nat(1u);
v_n_9_ = lean_nat_sub(v_x_1_, v_one_8_);
v___x_10_ = lean_apply_1(v_h__2_3_, v_n_9_);
return v___x_10_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalfBridge_0__TensorEngine_Programs_ResNet_netX_match__1_splitter___redArg___boxed(lean_object* v_x_11_, lean_object* v_h__1_12_, lean_object* v_h__2_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalfBridge_0__TensorEngine_Programs_ResNet_netX_match__1_splitter___redArg(v_x_11_, v_h__1_12_, v_h__2_13_);
lean_dec(v_x_11_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalfBridge_0__TensorEngine_Programs_ResNet_netX_match__1_splitter(lean_object* v_motive_15_, lean_object* v_x_16_, lean_object* v_h__1_17_, lean_object* v_h__2_18_){
_start:
{
lean_object* v_zero_19_; uint8_t v_isZero_20_; 
v_zero_19_ = lean_unsigned_to_nat(0u);
v_isZero_20_ = lean_nat_dec_eq(v_x_16_, v_zero_19_);
if (v_isZero_20_ == 1)
{
lean_object* v___x_21_; lean_object* v___x_22_; 
lean_dec(v_h__2_18_);
v___x_21_ = lean_box(0);
v___x_22_ = lean_apply_1(v_h__1_17_, v___x_21_);
return v___x_22_;
}
else
{
lean_object* v_one_23_; lean_object* v_n_24_; lean_object* v___x_25_; 
lean_dec(v_h__1_17_);
v_one_23_ = lean_unsigned_to_nat(1u);
v_n_24_ = lean_nat_sub(v_x_16_, v_one_23_);
v___x_25_ = lean_apply_1(v_h__2_18_, v_n_24_);
return v___x_25_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalfBridge_0__TensorEngine_Programs_ResNet_netX_match__1_splitter___boxed(lean_object* v_motive_26_, lean_object* v_x_27_, lean_object* v_h__1_28_, lean_object* v_h__2_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalfBridge_0__TensorEngine_Programs_ResNet_netX_match__1_splitter(v_motive_26_, v_x_27_, v_h__1_28_, v_h__2_29_);
lean_dec(v_x_27_);
return v_res_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Zof___redArg(lean_object* v_L_31_, lean_object* v_00_u03c9_32_, lean_object* v_m_33_, lean_object* v_i_34_, lean_object* v_j_35_){
_start:
{
uint8_t v___x_36_; 
v___x_36_ = lean_nat_dec_lt(v_m_33_, v_L_31_);
if (v___x_36_ == 0)
{
lean_object* v___x_37_; 
lean_dec(v_j_35_);
lean_dec(v_i_34_);
lean_dec(v_m_33_);
lean_dec(v_00_u03c9_32_);
v___x_37_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_37_;
}
else
{
lean_object* v___x_38_; lean_object* v___x_39_; lean_object* v___x_40_; lean_object* v___x_41_; 
v___x_38_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_38_, 0, v_i_34_);
lean_ctor_set(v___x_38_, 1, v_j_35_);
v___x_39_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_39_, 0, v_m_33_);
lean_ctor_set(v___x_39_, 1, v___x_38_);
v___x_40_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_40_, 0, v___x_39_);
v___x_41_ = lean_apply_1(v_00_u03c9_32_, v___x_40_);
return v___x_41_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Zof___redArg___boxed(lean_object* v_L_42_, lean_object* v_00_u03c9_43_, lean_object* v_m_44_, lean_object* v_i_45_, lean_object* v_j_46_){
_start:
{
lean_object* v_res_47_; 
v_res_47_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Zof___redArg(v_L_42_, v_00_u03c9_43_, v_m_44_, v_i_45_, v_j_46_);
lean_dec(v_L_42_);
return v_res_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Zof(lean_object* v_n_48_, lean_object* v_L_49_, lean_object* v_00_u03c9_50_, lean_object* v_m_51_, lean_object* v_i_52_, lean_object* v_j_53_){
_start:
{
lean_object* v___x_54_; 
v___x_54_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Zof___redArg(v_L_49_, v_00_u03c9_50_, v_m_51_, v_i_52_, v_j_53_);
return v___x_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Zof___boxed(lean_object* v_n_55_, lean_object* v_L_56_, lean_object* v_00_u03c9_57_, lean_object* v_m_58_, lean_object* v_i_59_, lean_object* v_j_60_){
_start:
{
lean_object* v_res_61_; 
v_res_61_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Zof(v_n_55_, v_L_56_, v_00_u03c9_57_, v_m_58_, v_i_59_, v_j_60_);
lean_dec(v_L_56_);
lean_dec(v_n_55_);
return v_res_61_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Calculus_Deriv_Prod(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_DriftHalf(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Net(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_DriftHalfBridge(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_Calculus_Deriv_Prod(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_DriftHalf(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Net(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
