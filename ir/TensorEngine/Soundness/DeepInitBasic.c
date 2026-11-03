// Lean compiler output
// Module: TensorEngine.Soundness.DeepInitBasic
// Imports: public import Init public meta import Init public import Mathlib.Probability.Distributions.Gaussian.Real public import TensorEngine.Proofs.Limits.Netsor public import TensorEngine.Proofs.Programs.Plumbing public import TensorEngine.Soundness.Act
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
lean_object* lean_nat_add(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_c_u03c3___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_c_u03c3___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_c_u03c3(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_c_u03c3___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_c_u03c3___redArg(lean_object* v_k_1_, lean_object* v_S_2_, lean_object* v_l_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; uint8_t v___x_6_; 
v___x_4_ = lean_unsigned_to_nat(1u);
v___x_5_ = lean_nat_add(v_k_1_, v___x_4_);
v___x_6_ = lean_nat_dec_lt(v_l_3_, v___x_5_);
lean_dec(v___x_5_);
if (v___x_6_ == 0)
{
lean_object* v___x_7_; 
lean_dec(v_l_3_);
lean_dec_ref(v_S_2_);
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_7_;
}
else
{
lean_object* v_c_8_; uint8_t v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___x_12_; 
v_c_8_ = lean_ctor_get(v_S_2_, 3);
lean_inc(v_c_8_);
lean_dec_ref(v_S_2_);
v___x_9_ = 0;
v___x_10_ = lean_box(v___x_9_);
v___x_11_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_11_, 0, v_l_3_);
lean_ctor_set(v___x_11_, 1, v___x_10_);
v___x_12_ = lean_apply_1(v_c_8_, v___x_11_);
return v___x_12_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_c_u03c3___redArg___boxed(lean_object* v_k_13_, lean_object* v_S_14_, lean_object* v_l_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Soundness_Setup_c_u03c3___redArg(v_k_13_, v_S_14_, v_l_15_);
lean_dec(v_k_13_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_c_u03c3(lean_object* v_k_17_, lean_object* v_d_18_, lean_object* v_S_19_, lean_object* v_l_20_){
_start:
{
lean_object* v___x_21_; 
v___x_21_ = lp_TensorEngine_TensorEngine_Soundness_Setup_c_u03c3___redArg(v_k_17_, v_S_19_, v_l_20_);
return v___x_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_c_u03c3___boxed(lean_object* v_k_22_, lean_object* v_d_23_, lean_object* v_S_24_, lean_object* v_l_25_){
_start:
{
lean_object* v_res_26_; 
v_res_26_ = lp_TensorEngine_TensorEngine_Soundness_Setup_c_u03c3(v_k_22_, v_d_23_, v_S_24_, v_l_25_);
lean_dec(v_d_23_);
lean_dec(v_k_22_);
return v_res_26_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Limits_Netsor(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Plumbing(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_Act(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_DeepInitBasic(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Limits_Netsor(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Plumbing(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_Act(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
