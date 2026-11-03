// Lean compiler output
// Module: TensorEngine.Soundness.BackpropStep
// Imports: public import Init public meta import Init public import TensorEngine.Soundness.BackpropBasic public import TensorEngine.Soundness.GaussLayer public import TensorEngine.Soundness.GradBasic public import TensorEngine.Soundness.Split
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rk1___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rk1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rk1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rk1___redArg(lean_object* v_u_1_, lean_object* v_G_2_, lean_object* v_ij_3_){
_start:
{
lean_object* v_fst_4_; lean_object* v_snd_5_; lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___f_8_; 
v_fst_4_ = lean_ctor_get(v_ij_3_, 0);
lean_inc(v_fst_4_);
v_snd_5_ = lean_ctor_get(v_ij_3_, 1);
lean_inc(v_snd_5_);
lean_dec_ref(v_ij_3_);
v___x_6_ = lean_apply_1(v_G_2_, v_fst_4_);
v___x_7_ = lean_apply_1(v_u_1_, v_snd_5_);
v___f_8_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_8_, 0, v___x_6_);
lean_closure_set(v___f_8_, 1, v___x_7_);
return v___f_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rk1(lean_object* v_n_9_, lean_object* v_u_10_, lean_object* v_G_11_, lean_object* v_ij_12_){
_start:
{
lean_object* v___x_13_; 
v___x_13_ = lp_TensorEngine_TensorEngine_Soundness_rk1___redArg(v_u_10_, v_G_11_, v_ij_12_);
return v___x_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rk1___boxed(lean_object* v_n_14_, lean_object* v_u_15_, lean_object* v_G_16_, lean_object* v_ij_17_){
_start:
{
lean_object* v_res_18_; 
v_res_18_ = lp_TensorEngine_TensorEngine_Soundness_rk1(v_n_14_, v_u_15_, v_G_16_, v_ij_17_);
lean_dec(v_n_14_);
return v_res_18_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_BackpropBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_GaussLayer(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_GradBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_Split(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_BackpropStep(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Soundness_BackpropBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_GaussLayer(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_GradBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_Split(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
