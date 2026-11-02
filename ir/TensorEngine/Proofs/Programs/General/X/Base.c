// Lean compiler output
// Module: TensorEngine.Proofs.Programs.General.X.Base
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.ResampleLaw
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
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_xin___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_xin(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_xin___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_xin___lam__0(lean_object* v_G_1_, lean_object* v_i_2_, lean_object* v_b_3_){
_start:
{
lean_object* v___x_4_; 
v___x_4_ = lean_apply_2(v_G_1_, v_i_2_, v_b_3_);
return v___x_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_xin(lean_object* v_n_5_, lean_object* v_X_6_, lean_object* v_k_7_, lean_object* v_G_8_, lean_object* v_a_9_, lean_object* v_a_10_){
_start:
{
uint8_t v___x_11_; 
v___x_11_ = lean_nat_dec_le(v_a_9_, v_k_7_);
if (v___x_11_ == 0)
{
lean_object* v___x_12_; 
lean_dec(v_a_10_);
lean_dec(v_a_9_);
lean_dec(v_G_8_);
lean_dec(v_X_6_);
lean_dec(v_n_5_);
v___x_12_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_12_;
}
else
{
lean_object* v___f_13_; lean_object* v___x_14_; 
v___f_13_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_xin___lam__0), 3, 1);
lean_closure_set(v___f_13_, 0, v_G_8_);
v___x_14_ = lean_apply_4(v_X_6_, v_n_5_, v_a_9_, v___f_13_, v_a_10_);
return v___x_14_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_xin___boxed(lean_object* v_n_15_, lean_object* v_X_16_, lean_object* v_k_17_, lean_object* v_G_18_, lean_object* v_a_19_, lean_object* v_a_20_){
_start:
{
lean_object* v_res_21_; 
v_res_21_ = lp_TensorEngine_TensorEngine_Programs_GenX_xin(v_n_15_, v_X_16_, v_k_17_, v_G_18_, v_a_19_, v_a_20_);
lean_dec(v_k_17_);
return v_res_21_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_ResampleLaw(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_Base(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_ResampleLaw(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
