// Lean compiler output
// Module: TensorEngine.Proofs.AttentionAdam.OuterExec
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Adam.Defs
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
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_gradHist___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_gradHist___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_gradHist(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_gradHist___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_gradHist___redArg___lam__0(lean_object* v_left_1_, lean_object* v_r_2_, lean_object* v_i_3_, lean_object* v_right_4_, lean_object* v_j_5_, lean_object* v_p_6_){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___f_9_; 
lean_inc(v_p_6_);
lean_inc(v_r_2_);
v___x_7_ = lean_apply_3(v_left_1_, v_r_2_, v_p_6_, v_i_3_);
v___x_8_ = lean_apply_3(v_right_4_, v_r_2_, v_p_6_, v_j_5_);
v___f_9_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_9_, 0, v___x_7_);
lean_closure_set(v___f_9_, 1, v___x_8_);
return v___f_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_gradHist___redArg(lean_object* v_S_10_, lean_object* v_left_11_, lean_object* v_right_12_, lean_object* v_i_13_, lean_object* v_j_14_, lean_object* v_r_15_){
_start:
{
lean_object* v___f_16_; lean_object* v___x_17_; lean_object* v___x_18_; 
v___f_16_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttentionAdam_gradHist___redArg___lam__0), 6, 5);
lean_closure_set(v___f_16_, 0, v_left_11_);
lean_closure_set(v___f_16_, 1, v_r_15_);
lean_closure_set(v___f_16_, 2, v_i_13_);
lean_closure_set(v___f_16_, 3, v_right_12_);
lean_closure_set(v___f_16_, 4, v_j_14_);
v___x_17_ = l_List_finRange(v_S_10_);
v___x_18_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_17_, v___f_16_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_gradHist(lean_object* v_S_19_, lean_object* v_t_20_, lean_object* v_m_21_, lean_object* v_n_22_, lean_object* v_left_23_, lean_object* v_right_24_, lean_object* v_i_25_, lean_object* v_j_26_, lean_object* v_r_27_){
_start:
{
lean_object* v___x_28_; 
v___x_28_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_gradHist___redArg(v_S_19_, v_left_23_, v_right_24_, v_i_25_, v_j_26_, v_r_27_);
return v___x_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_gradHist___boxed(lean_object* v_S_29_, lean_object* v_t_30_, lean_object* v_m_31_, lean_object* v_n_32_, lean_object* v_left_33_, lean_object* v_right_34_, lean_object* v_i_35_, lean_object* v_j_36_, lean_object* v_r_37_){
_start:
{
lean_object* v_res_38_; 
v_res_38_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_gradHist(v_S_29_, v_t_30_, v_m_31_, v_n_32_, v_left_33_, v_right_34_, v_i_35_, v_j_36_, v_r_37_);
lean_dec(v_n_32_);
lean_dec(v_m_31_);
lean_dec(v_t_30_);
return v_res_38_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_OuterExec(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
