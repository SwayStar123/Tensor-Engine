// Lean compiler output
// Module: TensorEngine.Proofs.Programs.NoRank.JointStab
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.Degenerate.FrozenStab public import TensorEngine.Proofs.Programs.InProb.Vec public import TensorEngine.Proofs.StableDegree.Transfer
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_stacked___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_stacked___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_stacked___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_stacked(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_stacked___lam__0(lean_object* v_v_1_, lean_object* v_b_2_){
_start:
{
lean_object* v___x_3_; 
v___x_3_ = lean_apply_1(v_v_1_, v_b_2_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_stacked___lam__1(lean_object* v_a_4_, lean_object* v_v_5_, lean_object* v_c_6_){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; 
v___x_7_ = lean_nat_add(v_a_4_, v_c_6_);
v___x_8_ = lean_apply_1(v_v_5_, v___x_7_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_stacked___lam__1___boxed(lean_object* v_a_9_, lean_object* v_v_10_, lean_object* v_c_11_){
_start:
{
lean_object* v_res_12_; 
v_res_12_ = lp_TensorEngine_TensorEngine_Programs_NoRank_stacked___lam__1(v_a_9_, v_v_10_, v_c_11_);
lean_dec(v_c_11_);
lean_dec(v_a_9_);
return v_res_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_stacked(lean_object* v_a_13_, lean_object* v_h_14_, lean_object* v_v_15_){
_start:
{
lean_object* v___f_16_; lean_object* v___f_17_; lean_object* v___x_18_; 
lean_inc(v_v_15_);
v___f_16_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_NoRank_stacked___lam__0), 2, 1);
lean_closure_set(v___f_16_, 0, v_v_15_);
v___f_17_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_NoRank_stacked___lam__1___boxed), 3, 2);
lean_closure_set(v___f_17_, 0, v_a_13_);
lean_closure_set(v___f_17_, 1, v_v_15_);
v___x_18_ = lean_apply_2(v_h_14_, v___f_16_, v___f_17_);
return v___x_18_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenStab(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_InProb_Vec(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_StableDegree_Transfer(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NoRank_JointStab(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenStab(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_InProb_Vec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_StableDegree_Transfer(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
