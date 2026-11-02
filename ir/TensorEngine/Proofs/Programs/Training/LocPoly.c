// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Training.LocPoly
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.Training.ParamLLN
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_abs___at___00EReal_abs_spec__0(lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1259013419____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_mathlib_Finset_fold___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_Finset_sup___at___00TensorEngine_Programs_Training_pd_spec__0___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1259013419____hygCtx___hyg_2_, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Finset_sup___at___00TensorEngine_Programs_Training_pd_spec__0___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_Finset_sup___at___00TensorEngine_Programs_Training_pd_spec__0___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sup___at___00TensorEngine_Programs_Training_pd_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sup___at___00TensorEngine_Programs_Training_pd_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_pd___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_pd(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sup___at___00TensorEngine_Programs_Training_pd_spec__0___redArg(lean_object* v_s_2_, lean_object* v_f_3_){
_start:
{
lean_object* v___f_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___f_4_ = ((lean_object*)(lp_TensorEngine_Finset_sup___at___00TensorEngine_Programs_Training_pd_spec__0___redArg___closed__0));
v___x_5_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_6_ = lp_mathlib_Finset_fold___redArg(v___f_4_, v___x_5_, v_f_3_, v_s_2_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sup___at___00TensorEngine_Programs_Training_pd_spec__0(lean_object* v_00_u03b2_7_, lean_object* v_s_8_, lean_object* v_f_9_){
_start:
{
lean_object* v___x_10_; 
v___x_10_ = lp_TensorEngine_Finset_sup___at___00TensorEngine_Programs_Training_pd_spec__0___redArg(v_s_8_, v_f_9_);
return v___x_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_pd___lam__0(lean_object* v_00_u03b8_11_, lean_object* v_00_u03b8_x27_12_, lean_object* v_b_13_){
_start:
{
lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___f_16_; lean_object* v___f_17_; lean_object* v___x_18_; 
lean_inc(v_b_13_);
v___x_14_ = lean_apply_1(v_00_u03b8_11_, v_b_13_);
v___x_15_ = lean_apply_1(v_00_u03b8_x27_12_, v_b_13_);
v___f_16_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_16_, 0, v___x_15_);
v___f_17_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_17_, 0, v___x_14_);
lean_closure_set(v___f_17_, 1, v___f_16_);
v___x_18_ = lp_mathlib_abs___at___00EReal_abs_spec__0(v___f_17_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Training_pd(lean_object* v_T_19_, lean_object* v_00_u03b8_20_, lean_object* v_00_u03b8_x27_21_){
_start:
{
lean_object* v___f_22_; lean_object* v___x_23_; lean_object* v___x_24_; 
v___f_22_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Training_pd___lam__0), 3, 2);
lean_closure_set(v___f_22_, 0, v_00_u03b8_20_);
lean_closure_set(v___f_22_, 1, v_00_u03b8_x27_21_);
v___x_23_ = l_List_finRange(v_T_19_);
v___x_24_ = lp_TensorEngine_Finset_sup___at___00TensorEngine_Programs_Training_pd_spec__0___redArg(v___x_23_, v___f_22_);
return v___x_24_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_ParamLLN(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_LocPoly(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_ParamLLN(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
