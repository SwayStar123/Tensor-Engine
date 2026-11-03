// Lean compiler output
// Module: TensorEngine.Proofs.Programs.General.X.MlpTExec
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.General.X.MlpT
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
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_bsz(lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_bS(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_bS___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTExec_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTExec_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTExec_0__TensorEngine_Programs_GenX_h1F_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTExec_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_bS(lean_object* v_T_1_, lean_object* v_t_2_){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_3_ = lean_unsigned_to_nat(2u);
v___x_4_ = lp_TensorEngine_TensorEngine_Programs_GenX_bsz(v_T_1_);
v___x_5_ = lean_nat_mul(v___x_4_, v_t_2_);
lean_dec(v___x_4_);
v___x_6_ = lean_nat_add(v___x_3_, v___x_5_);
lean_dec(v___x_5_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_bS___boxed(lean_object* v_T_7_, lean_object* v_t_8_){
_start:
{
lean_object* v_res_9_; 
v_res_9_ = lp_TensorEngine_TensorEngine_Programs_GenX_bS(v_T_7_, v_t_8_);
lean_dec(v_t_8_);
lean_dec(v_T_7_);
return v_res_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTExec_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___redArg(lean_object* v_x_10_, lean_object* v_h__1_11_, lean_object* v_h__2_12_){
_start:
{
lean_object* v_zero_13_; uint8_t v_isZero_14_; 
v_zero_13_ = lean_unsigned_to_nat(0u);
v_isZero_14_ = lean_nat_dec_eq(v_x_10_, v_zero_13_);
if (v_isZero_14_ == 1)
{
lean_object* v___x_15_; lean_object* v___x_16_; 
lean_dec(v_h__2_12_);
v___x_15_ = lean_box(0);
v___x_16_ = lean_apply_1(v_h__1_11_, v___x_15_);
return v___x_16_;
}
else
{
lean_object* v_one_17_; lean_object* v_n_18_; lean_object* v___x_19_; 
lean_dec(v_h__1_11_);
v_one_17_ = lean_unsigned_to_nat(1u);
v_n_18_ = lean_nat_sub(v_x_10_, v_one_17_);
v___x_19_ = lean_apply_1(v_h__2_12_, v_n_18_);
return v___x_19_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTExec_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___redArg___boxed(lean_object* v_x_20_, lean_object* v_h__1_21_, lean_object* v_h__2_22_){
_start:
{
lean_object* v_res_23_; 
v_res_23_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTExec_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___redArg(v_x_20_, v_h__1_21_, v_h__2_22_);
lean_dec(v_x_20_);
return v_res_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTExec_0__TensorEngine_Programs_GenX_h1F_match__1_splitter(lean_object* v_motive_24_, lean_object* v_x_25_, lean_object* v_h__1_26_, lean_object* v_h__2_27_){
_start:
{
lean_object* v_zero_28_; uint8_t v_isZero_29_; 
v_zero_28_ = lean_unsigned_to_nat(0u);
v_isZero_29_ = lean_nat_dec_eq(v_x_25_, v_zero_28_);
if (v_isZero_29_ == 1)
{
lean_object* v___x_30_; lean_object* v___x_31_; 
lean_dec(v_h__2_27_);
v___x_30_ = lean_box(0);
v___x_31_ = lean_apply_1(v_h__1_26_, v___x_30_);
return v___x_31_;
}
else
{
lean_object* v_one_32_; lean_object* v_n_33_; lean_object* v___x_34_; 
lean_dec(v_h__1_26_);
v_one_32_ = lean_unsigned_to_nat(1u);
v_n_33_ = lean_nat_sub(v_x_25_, v_one_32_);
v___x_34_ = lean_apply_1(v_h__2_27_, v_n_33_);
return v___x_34_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTExec_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___boxed(lean_object* v_motive_35_, lean_object* v_x_36_, lean_object* v_h__1_37_, lean_object* v_h__2_38_){
_start:
{
lean_object* v_res_39_; 
v_res_39_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTExec_0__TensorEngine_Programs_GenX_h1F_match__1_splitter(v_motive_35_, v_x_36_, v_h__1_37_, v_h__2_38_);
lean_dec(v_x_36_);
return v_res_39_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpT(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpTExec(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpT(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
