// Lean compiler output
// Module: TensorEngine.Proofs.TrainedStack.WitnessGain
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.TrainedStack.GainThm public import TensorEngine.Proofs.TrainedStack.Witness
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_Witness_constGain___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_Witness_constGain___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_Witness_constGain___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_Witness_constGain___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_Witness_constGain(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_Witness_constGain___lam__0(lean_object* v_g_1_, lean_object* v_N_2_, lean_object* v_x_3_, lean_object* v_x_4_){
_start:
{
lean_object* v___x_5_; 
v___x_5_ = lean_apply_1(v_g_1_, v_N_2_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_Witness_constGain___lam__0___boxed(lean_object* v_g_6_, lean_object* v_N_7_, lean_object* v_x_8_, lean_object* v_x_9_){
_start:
{
lean_object* v_res_10_; 
v_res_10_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_Witness_constGain___lam__0(v_g_6_, v_N_7_, v_x_8_, v_x_9_);
lean_dec(v_x_9_);
lean_dec(v_x_8_);
return v_res_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_Witness_constGain___lam__1(lean_object* v_s_11_, lean_object* v_N_12_, lean_object* v_x_13_, lean_object* v_x_14_){
_start:
{
lean_object* v___x_15_; 
v___x_15_ = lean_apply_1(v_s_11_, v_N_12_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_Witness_constGain___lam__1___boxed(lean_object* v_s_16_, lean_object* v_N_17_, lean_object* v_x_18_, lean_object* v_x_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_Rules_TrainedDeep_Witness_constGain___lam__1(v_s_16_, v_N_17_, v_x_18_, v_x_19_);
lean_dec(v_x_19_);
lean_dec(v_x_18_);
return v_res_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedDeep_Witness_constGain(lean_object* v_g_21_, lean_object* v_s_22_){
_start:
{
lean_object* v___f_23_; lean_object* v___f_24_; lean_object* v___x_25_; 
v___f_23_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_Witness_constGain___lam__0___boxed), 4, 1);
lean_closure_set(v___f_23_, 0, v_g_21_);
v___f_24_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_TrainedDeep_Witness_constGain___lam__1___boxed), 4, 1);
lean_closure_set(v___f_24_, 0, v_s_22_);
v___x_25_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_25_, 0, v___f_23_);
lean_ctor_set(v___x_25_, 1, v___f_24_);
return v___x_25_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_GainThm(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_Witness(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_WitnessGain(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_GainThm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_Witness(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
