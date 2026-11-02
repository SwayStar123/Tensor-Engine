// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.HeadGrad
// Imports: public import Init public meta import Init public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.AttentionLimit.Grad public import TensorEngine.Proofs.Blocks.Backward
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hScore___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hScore___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hScore(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hScore___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hScoreT___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hScoreT___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hScoreT(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hScoreT___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hScore___redArg___lam__0(lean_object* v_q_1_, lean_object* v_p_2_, lean_object* v_kk_3_, lean_object* v_j_4_, lean_object* v_c_5_){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___f_8_; 
lean_inc(v_c_5_);
v___x_6_ = lean_apply_2(v_q_1_, v_p_2_, v_c_5_);
v___x_7_ = lean_apply_2(v_kk_3_, v_j_4_, v_c_5_);
v___f_8_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_8_, 0, v___x_6_);
lean_closure_set(v___f_8_, 1, v___x_7_);
return v___f_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hScore___redArg(lean_object* v_dh_9_, lean_object* v_00_u03c4_10_, lean_object* v_q_11_, lean_object* v_kk_12_, lean_object* v_p_13_, lean_object* v_j_14_){
_start:
{
lean_object* v___f_15_; lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___f_18_; 
v___f_15_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_hScore___redArg___lam__0), 5, 4);
lean_closure_set(v___f_15_, 0, v_q_11_);
lean_closure_set(v___f_15_, 1, v_p_13_);
lean_closure_set(v___f_15_, 2, v_kk_12_);
lean_closure_set(v___f_15_, 3, v_j_14_);
v___x_16_ = l_List_finRange(v_dh_9_);
v___x_17_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_16_, v___f_15_);
v___f_18_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_18_, 0, v___x_17_);
lean_closure_set(v___f_18_, 1, v_00_u03c4_10_);
return v___f_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hScore(lean_object* v_S_19_, lean_object* v_dh_20_, lean_object* v_00_u03c4_21_, lean_object* v_q_22_, lean_object* v_kk_23_, lean_object* v_p_24_, lean_object* v_j_25_){
_start:
{
lean_object* v___x_26_; 
v___x_26_ = lp_TensorEngine_TensorEngine_Blocks_hScore___redArg(v_dh_20_, v_00_u03c4_21_, v_q_22_, v_kk_23_, v_p_24_, v_j_25_);
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hScore___boxed(lean_object* v_S_27_, lean_object* v_dh_28_, lean_object* v_00_u03c4_29_, lean_object* v_q_30_, lean_object* v_kk_31_, lean_object* v_p_32_, lean_object* v_j_33_){
_start:
{
lean_object* v_res_34_; 
v_res_34_ = lp_TensorEngine_TensorEngine_Blocks_hScore(v_S_27_, v_dh_28_, v_00_u03c4_29_, v_q_30_, v_kk_31_, v_p_32_, v_j_33_);
lean_dec(v_S_27_);
return v_res_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hScoreT___redArg___lam__0(lean_object* v_tq_35_, lean_object* v_p_36_, lean_object* v_kk_37_, lean_object* v_j_38_, lean_object* v_q_39_, lean_object* v_tk_40_, lean_object* v_c_41_){
_start:
{
lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___f_44_; lean_object* v___x_45_; lean_object* v___x_46_; lean_object* v___f_47_; lean_object* v___f_48_; 
lean_inc_n(v_c_41_, 3);
lean_inc(v_p_36_);
v___x_42_ = lean_apply_2(v_tq_35_, v_p_36_, v_c_41_);
lean_inc(v_j_38_);
v___x_43_ = lean_apply_2(v_kk_37_, v_j_38_, v_c_41_);
v___f_44_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_44_, 0, v___x_42_);
lean_closure_set(v___f_44_, 1, v___x_43_);
v___x_45_ = lean_apply_2(v_q_39_, v_p_36_, v_c_41_);
v___x_46_ = lean_apply_2(v_tk_40_, v_j_38_, v_c_41_);
v___f_47_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_47_, 0, v___x_45_);
lean_closure_set(v___f_47_, 1, v___x_46_);
v___f_48_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_48_, 0, v___f_44_);
lean_closure_set(v___f_48_, 1, v___f_47_);
return v___f_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hScoreT___redArg(lean_object* v_dh_49_, lean_object* v_00_u03c4_50_, lean_object* v_q_51_, lean_object* v_kk_52_, lean_object* v_tq_53_, lean_object* v_tk_54_, lean_object* v_p_55_, lean_object* v_j_56_){
_start:
{
lean_object* v___f_57_; lean_object* v___x_58_; lean_object* v___x_59_; lean_object* v___f_60_; 
v___f_57_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_hScoreT___redArg___lam__0), 7, 6);
lean_closure_set(v___f_57_, 0, v_tq_53_);
lean_closure_set(v___f_57_, 1, v_p_55_);
lean_closure_set(v___f_57_, 2, v_kk_52_);
lean_closure_set(v___f_57_, 3, v_j_56_);
lean_closure_set(v___f_57_, 4, v_q_51_);
lean_closure_set(v___f_57_, 5, v_tk_54_);
v___x_58_ = l_List_finRange(v_dh_49_);
v___x_59_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_58_, v___f_57_);
v___f_60_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_60_, 0, v___x_59_);
lean_closure_set(v___f_60_, 1, v_00_u03c4_50_);
return v___f_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hScoreT(lean_object* v_S_61_, lean_object* v_dh_62_, lean_object* v_00_u03c4_63_, lean_object* v_q_64_, lean_object* v_kk_65_, lean_object* v_tq_66_, lean_object* v_tk_67_, lean_object* v_p_68_, lean_object* v_j_69_){
_start:
{
lean_object* v___x_70_; 
v___x_70_ = lp_TensorEngine_TensorEngine_Blocks_hScoreT___redArg(v_dh_62_, v_00_u03c4_63_, v_q_64_, v_kk_65_, v_tq_66_, v_tk_67_, v_p_68_, v_j_69_);
return v___x_70_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hScoreT___boxed(lean_object* v_S_71_, lean_object* v_dh_72_, lean_object* v_00_u03c4_73_, lean_object* v_q_74_, lean_object* v_kk_75_, lean_object* v_tq_76_, lean_object* v_tk_77_, lean_object* v_p_78_, lean_object* v_j_79_){
_start:
{
lean_object* v_res_80_; 
v_res_80_ = lp_TensorEngine_TensorEngine_Blocks_hScoreT(v_S_71_, v_dh_72_, v_00_u03c4_73_, v_q_74_, v_kk_75_, v_tq_76_, v_tk_77_, v_p_78_, v_j_79_);
lean_dec(v_S_71_);
return v_res_80_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Grad(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Backward(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_HeadGrad(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Grad(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Backward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
