// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.RectZdot.ClassSpan
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Blocks.RectZdot.ClassGauss public import Mathlib.LinearAlgebra.Dual.Lemmas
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
lean_object* lp_TensorEngine_TensorEngine_Programs_cls___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_oppClass___redArg(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_TensorEngine_TensorEngine_Blocks_eIdx(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_outD___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_deltaOf___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_deltaOf___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_deltaOf___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_deltaOf___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_deltaOf(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_deltaOf___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_deltaOf___redArg___lam__0(lean_object* v_S_1_, lean_object* v_k_2_, lean_object* v_D_3_, lean_object* v_c_4_, lean_object* v_a_5_, lean_object* v_i_6_, lean_object* v_d_7_, lean_object* v_t_8_){
_start:
{
lean_object* v_mat_9_; lean_object* v_tr_10_; lean_object* v___x_11_; lean_object* v___x_12_; uint8_t v___x_13_; 
v_mat_9_ = lean_ctor_get(v_S_1_, 3);
lean_inc_ref_n(v_mat_9_, 2);
v_tr_10_ = lean_ctor_get(v_S_1_, 4);
lean_inc_ref_n(v_tr_10_, 2);
lean_dec_ref(v_S_1_);
lean_inc(v_t_8_);
v___x_11_ = lp_TensorEngine_TensorEngine_Programs_cls___redArg(v_mat_9_, v_tr_10_, v_t_8_);
v___x_12_ = lp_TensorEngine_TensorEngine_Programs_oppClass___redArg(v_mat_9_, v_tr_10_, v_k_2_);
v___x_13_ = lean_nat_dec_eq(v___x_11_, v___x_12_);
lean_dec(v___x_12_);
lean_dec(v___x_11_);
if (v___x_13_ == 0)
{
lean_object* v___x_14_; 
lean_dec(v_t_8_);
lean_dec(v_d_7_);
lean_dec(v_a_5_);
v___x_14_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_14_;
}
else
{
lean_object* v___x_15_; uint8_t v___x_16_; 
v___x_15_ = lp_TensorEngine_TensorEngine_Blocks_eIdx(v_D_3_, v_t_8_, v_c_4_, v_a_5_);
v___x_16_ = lean_nat_dec_eq(v_i_6_, v___x_15_);
lean_dec(v___x_15_);
if (v___x_16_ == 0)
{
lean_object* v___x_17_; 
lean_dec(v_t_8_);
lean_dec(v_d_7_);
lean_dec(v_a_5_);
v___x_17_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_17_;
}
else
{
lean_object* v___x_18_; 
v___x_18_ = lean_apply_2(v_d_7_, v_a_5_, v_t_8_);
return v___x_18_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_deltaOf___redArg___lam__0___boxed(lean_object* v_S_19_, lean_object* v_k_20_, lean_object* v_D_21_, lean_object* v_c_22_, lean_object* v_a_23_, lean_object* v_i_24_, lean_object* v_d_25_, lean_object* v_t_26_){
_start:
{
lean_object* v_res_27_; 
v_res_27_ = lp_TensorEngine_TensorEngine_Blocks_deltaOf___redArg___lam__0(v_S_19_, v_k_20_, v_D_21_, v_c_22_, v_a_23_, v_i_24_, v_d_25_, v_t_26_);
lean_dec(v_i_24_);
lean_dec(v_c_22_);
lean_dec(v_D_21_);
return v_res_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_deltaOf___redArg___lam__1(lean_object* v_S_28_, lean_object* v_k_29_, lean_object* v_D_30_, lean_object* v_c_31_, lean_object* v_i_32_, lean_object* v_d_33_, lean_object* v_a_34_){
_start:
{
lean_object* v___f_35_; lean_object* v___x_36_; lean_object* v___x_37_; 
lean_inc(v_k_29_);
v___f_35_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_deltaOf___redArg___lam__0___boxed), 8, 7);
lean_closure_set(v___f_35_, 0, v_S_28_);
lean_closure_set(v___f_35_, 1, v_k_29_);
lean_closure_set(v___f_35_, 2, v_D_30_);
lean_closure_set(v___f_35_, 3, v_c_31_);
lean_closure_set(v___f_35_, 4, v_a_34_);
lean_closure_set(v___f_35_, 5, v_i_32_);
lean_closure_set(v___f_35_, 6, v_d_33_);
v___x_36_ = l_List_finRange(v_k_29_);
v___x_37_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_36_, v___f_35_);
return v___x_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_deltaOf___redArg(lean_object* v_D_38_, lean_object* v_S_39_, lean_object* v_k_40_, lean_object* v_c_41_, lean_object* v_d_42_, lean_object* v_i_43_){
_start:
{
lean_object* v___f_44_; lean_object* v___x_45_; lean_object* v___x_46_; lean_object* v___x_47_; 
lean_inc(v_k_40_);
lean_inc_ref(v_S_39_);
v___f_44_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_deltaOf___redArg___lam__1), 7, 6);
lean_closure_set(v___f_44_, 0, v_S_39_);
lean_closure_set(v___f_44_, 1, v_k_40_);
lean_closure_set(v___f_44_, 2, v_D_38_);
lean_closure_set(v___f_44_, 3, v_c_41_);
lean_closure_set(v___f_44_, 4, v_i_43_);
lean_closure_set(v___f_44_, 5, v_d_42_);
v___x_45_ = lp_TensorEngine_TensorEngine_Blocks_Spec_outD___redArg(v_S_39_, v_k_40_);
v___x_46_ = l_List_finRange(v___x_45_);
v___x_47_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_46_, v___f_44_);
return v___x_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_deltaOf(lean_object* v_D_48_, lean_object* v_S_49_, lean_object* v_K_50_, lean_object* v_k_51_, lean_object* v_c_52_, lean_object* v_d_53_, lean_object* v_i_54_){
_start:
{
lean_object* v___x_55_; 
v___x_55_ = lp_TensorEngine_TensorEngine_Blocks_deltaOf___redArg(v_D_48_, v_S_49_, v_k_51_, v_c_52_, v_d_53_, v_i_54_);
return v___x_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_deltaOf___boxed(lean_object* v_D_56_, lean_object* v_S_57_, lean_object* v_K_58_, lean_object* v_k_59_, lean_object* v_c_60_, lean_object* v_d_61_, lean_object* v_i_62_){
_start:
{
lean_object* v_res_63_; 
v_res_63_ = lp_TensorEngine_TensorEngine_Blocks_deltaOf(v_D_56_, v_S_57_, v_K_58_, v_k_59_, v_c_60_, v_d_61_, v_i_62_);
lean_dec(v_K_58_);
return v_res_63_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_ClassGauss(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_LinearAlgebra_Dual_Lemmas(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_ClassSpan(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_ClassGauss(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_LinearAlgebra_Dual_Lemmas(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
