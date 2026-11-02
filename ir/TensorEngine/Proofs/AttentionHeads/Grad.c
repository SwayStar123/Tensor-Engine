// Lean compiler output
// Module: TensorEngine.Proofs.AttentionHeads.Grad
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import TensorEngine.Proofs.AttentionHeads.Net public import TensorEngine.Proofs.AttentionLimit.Grad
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
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Multiset_map___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_foldrTR___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_tH___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_tH_spec__0_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_tH_spec__0_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_tH_spec__0_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_tH_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_tH_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_tH___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_tH(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_tH___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_tH_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_tH___redArg___lam__0(lean_object* v_D_1_, lean_object* v_i_2_, lean_object* v_x_3_, lean_object* v_p_4_, lean_object* v_c_5_){
_start:
{
lean_object* v_E_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___f_9_; 
v_E_6_ = lean_ctor_get(v_D_1_, 0);
lean_inc(v_E_6_);
lean_dec_ref(v_D_1_);
lean_inc(v_c_5_);
v___x_7_ = lean_apply_2(v_E_6_, v_i_2_, v_c_5_);
v___x_8_ = lean_apply_2(v_x_3_, v_p_4_, v_c_5_);
v___f_9_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_9_, 0, v___x_7_);
lean_closure_set(v___f_9_, 1, v___x_8_);
return v___f_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_tH_spec__0_spec__0(lean_object* v_s_11_){
_start:
{
lean_object* v___f_12_; lean_object* v___x_13_; lean_object* v___x_14_; 
v___f_12_ = ((lean_object*)(lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_tH_spec__0_spec__0___closed__0));
v___x_13_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_14_ = l_List_foldrTR___redArg(v___f_12_, v___x_13_, v_s_11_);
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_tH_spec__0___redArg(lean_object* v_s_15_, lean_object* v_f_16_){
_start:
{
lean_object* v___x_17_; lean_object* v___x_18_; 
v___x_17_ = lp_mathlib_Multiset_map___redArg(v_f_16_, v_s_15_);
v___x_18_ = lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_Heads_tH_spec__0_spec__0(v___x_17_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_tH___redArg(lean_object* v_d_19_, lean_object* v_D_20_, lean_object* v_x_21_, lean_object* v_p_22_, lean_object* v_i_23_){
_start:
{
lean_object* v___f_24_; lean_object* v___x_25_; lean_object* v___x_26_; 
v___f_24_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_tH___redArg___lam__0), 5, 4);
lean_closure_set(v___f_24_, 0, v_D_20_);
lean_closure_set(v___f_24_, 1, v_i_23_);
lean_closure_set(v___f_24_, 2, v_x_21_);
lean_closure_set(v___f_24_, 3, v_p_22_);
v___x_25_ = l_List_finRange(v_d_19_);
v___x_26_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_tH_spec__0___redArg(v___x_25_, v___f_24_);
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_tH(lean_object* v_H_27_, lean_object* v_S_28_, lean_object* v_d_29_, lean_object* v_n_30_, lean_object* v_D_31_, lean_object* v_x_32_, lean_object* v_p_33_, lean_object* v_i_34_){
_start:
{
lean_object* v___x_35_; 
v___x_35_ = lp_TensorEngine_TensorEngine_Programs_Heads_tH___redArg(v_d_29_, v_D_31_, v_x_32_, v_p_33_, v_i_34_);
return v___x_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_tH___boxed(lean_object* v_H_36_, lean_object* v_S_37_, lean_object* v_d_38_, lean_object* v_n_39_, lean_object* v_D_40_, lean_object* v_x_41_, lean_object* v_p_42_, lean_object* v_i_43_){
_start:
{
lean_object* v_res_44_; 
v_res_44_ = lp_TensorEngine_TensorEngine_Programs_Heads_tH(v_H_36_, v_S_37_, v_d_38_, v_n_39_, v_D_40_, v_x_41_, v_p_42_, v_i_43_);
lean_dec(v_n_39_);
lean_dec(v_S_37_);
lean_dec(v_H_36_);
return v_res_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_tH_spec__0(lean_object* v_00_u03b9_45_, lean_object* v_s_46_, lean_object* v_f_47_){
_start:
{
lean_object* v___x_48_; 
v___x_48_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_Heads_tH_spec__0___redArg(v_s_46_, v_f_47_);
return v___x_48_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Net(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Grad(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Grad(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Net(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Grad(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
