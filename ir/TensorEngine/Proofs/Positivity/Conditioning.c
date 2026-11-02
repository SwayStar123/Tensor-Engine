// Lean compiler output
// Module: TensorEngine.Proofs.Positivity.Conditioning
// Imports: public import Init public meta import Init public import Mathlib.Probability.Distributions.Gaussian.Real public import TensorEngine.Proofs.ElementwiseBasic public import TensorEngine.Proofs.Limits.Gaussian public import TensorEngine.Proofs.Positivity.NonCancel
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Positivity_weightsFlip___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Positivity_weightsFlip___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Positivity_weightsFlip___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Positivity_weightsFlip(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Positivity_weightsFlip___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Positivity_weightsFlip___redArg___lam__0(lean_object* v_i_1_, lean_object* v_W_2_, lean_object* v_j_3_, lean_object* v___y_4_, lean_object* v___y_5_){
_start:
{
uint8_t v___x_6_; 
v___x_6_ = lean_nat_dec_eq(v_j_3_, v_i_1_);
if (v___x_6_ == 0)
{
lean_object* v___x_7_; 
v___x_7_ = lean_apply_3(v_W_2_, v_j_3_, v___y_4_, v___y_5_);
return v___x_7_;
}
else
{
lean_object* v___x_8_; lean_object* v___f_9_; 
v___x_8_ = lean_apply_3(v_W_2_, v_j_3_, v___y_4_, v___y_5_);
v___f_9_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_9_, 0, v___x_8_);
return v___f_9_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Positivity_weightsFlip___redArg___lam__0___boxed(lean_object* v_i_10_, lean_object* v_W_11_, lean_object* v_j_12_, lean_object* v___y_13_, lean_object* v___y_14_){
_start:
{
lean_object* v_res_15_; 
v_res_15_ = lp_TensorEngine_TensorEngine_Positivity_weightsFlip___redArg___lam__0(v_i_10_, v_W_11_, v_j_12_, v___y_13_, v___y_14_);
lean_dec(v_i_10_);
return v_res_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Positivity_weightsFlip___redArg(lean_object* v_i_16_){
_start:
{
lean_object* v___f_17_; lean_object* v___x_18_; 
v___f_17_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Positivity_weightsFlip___redArg___lam__0___boxed), 5, 1);
lean_closure_set(v___f_17_, 0, v_i_16_);
lean_inc_ref(v___f_17_);
v___x_18_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_18_, 0, v___f_17_);
lean_ctor_set(v___x_18_, 1, v___f_17_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Positivity_weightsFlip(lean_object* v_K_19_, lean_object* v_m_20_, lean_object* v_n_21_, lean_object* v_i_22_){
_start:
{
lean_object* v___x_23_; 
v___x_23_ = lp_TensorEngine_TensorEngine_Positivity_weightsFlip___redArg(v_i_22_);
return v___x_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Positivity_weightsFlip___boxed(lean_object* v_K_24_, lean_object* v_m_25_, lean_object* v_n_26_, lean_object* v_i_27_){
_start:
{
lean_object* v_res_28_; 
v_res_28_ = lp_TensorEngine_TensorEngine_Positivity_weightsFlip(v_K_24_, v_m_25_, v_n_26_, v_i_27_);
lean_dec_ref(v_n_26_);
lean_dec_ref(v_m_25_);
lean_dec(v_K_24_);
return v_res_28_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ElementwiseBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Limits_Gaussian(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Positivity_NonCancel(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Positivity_Conditioning(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ElementwiseBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Limits_Gaussian(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Positivity_NonCancel(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
