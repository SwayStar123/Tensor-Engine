// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Univ.Layered.Interp
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Stein public import TensorEngine.Proofs.Programs.Univ.Layered.Rows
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
lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_rowS___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_gram___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_gram___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_gram(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_gram___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_mixY___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_mixY(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_mixY___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_gram___redArg___lam__0(lean_object* v_X_1_, lean_object* v_a_2_, lean_object* v_c_3_, lean_object* v_j_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___f_7_; 
lean_inc(v_X_1_);
lean_inc(v_j_4_);
v___x_5_ = lean_apply_2(v_X_1_, v_j_4_, v_a_2_);
v___x_6_ = lean_apply_2(v_X_1_, v_j_4_, v_c_3_);
v___f_7_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_7_, 0, v___x_5_);
lean_closure_set(v___f_7_, 1, v___x_6_);
return v___f_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_gram___redArg(lean_object* v_n_8_, lean_object* v_X_9_, lean_object* v_a_10_, lean_object* v_c_11_){
_start:
{
lean_object* v___f_12_; lean_object* v___x_13_; lean_object* v___x_14_; 
v___f_12_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Univ_gram___redArg___lam__0), 4, 3);
lean_closure_set(v___f_12_, 0, v_X_9_);
lean_closure_set(v___f_12_, 1, v_a_10_);
lean_closure_set(v___f_12_, 2, v_c_11_);
v___x_13_ = l_List_finRange(v_n_8_);
v___x_14_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_13_, v___f_12_);
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_gram(lean_object* v_B_15_, lean_object* v_n_16_, lean_object* v_X_17_, lean_object* v_a_18_, lean_object* v_c_19_){
_start:
{
lean_object* v___x_20_; 
v___x_20_ = lp_TensorEngine_TensorEngine_Programs_Univ_gram___redArg(v_n_16_, v_X_17_, v_a_18_, v_c_19_);
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_gram___boxed(lean_object* v_B_21_, lean_object* v_n_22_, lean_object* v_X_23_, lean_object* v_a_24_, lean_object* v_c_25_){
_start:
{
lean_object* v_res_26_; 
v_res_26_ = lp_TensorEngine_TensorEngine_Programs_Univ_gram(v_B_21_, v_n_22_, v_X_23_, v_a_24_, v_c_25_);
lean_dec(v_B_21_);
return v_res_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_mixY___redArg(lean_object* v_n_27_, lean_object* v_n_x27_28_, lean_object* v_X_29_, lean_object* v_X_x27_30_, lean_object* v_c_31_, lean_object* v_s_32_, lean_object* v_p_33_, lean_object* v_a_34_){
_start:
{
lean_object* v_fst_35_; lean_object* v_snd_36_; lean_object* v___x_37_; lean_object* v___f_38_; lean_object* v___x_39_; lean_object* v___f_40_; lean_object* v___f_41_; 
v_fst_35_ = lean_ctor_get(v_p_33_, 0);
lean_inc(v_fst_35_);
v_snd_36_ = lean_ctor_get(v_p_33_, 1);
lean_inc(v_snd_36_);
lean_dec_ref(v_p_33_);
lean_inc(v_a_34_);
v___x_37_ = lp_TensorEngine_TensorEngine_Programs_Univ_rowS___redArg(v_n_27_, v_X_29_, v_fst_35_, v_a_34_);
v___f_38_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_38_, 0, v_c_31_);
lean_closure_set(v___f_38_, 1, v___x_37_);
v___x_39_ = lp_TensorEngine_TensorEngine_Programs_Univ_rowS___redArg(v_n_x27_28_, v_X_x27_30_, v_snd_36_, v_a_34_);
v___f_40_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_40_, 0, v_s_32_);
lean_closure_set(v___f_40_, 1, v___x_39_);
v___f_41_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_41_, 0, v___f_38_);
lean_closure_set(v___f_41_, 1, v___f_40_);
return v___f_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_mixY(lean_object* v_B_42_, lean_object* v_n_43_, lean_object* v_n_x27_44_, lean_object* v_X_45_, lean_object* v_X_x27_46_, lean_object* v_c_47_, lean_object* v_s_48_, lean_object* v_p_49_, lean_object* v_a_50_){
_start:
{
lean_object* v___x_51_; 
v___x_51_ = lp_TensorEngine_TensorEngine_Programs_Univ_mixY___redArg(v_n_43_, v_n_x27_44_, v_X_45_, v_X_x27_46_, v_c_47_, v_s_48_, v_p_49_, v_a_50_);
return v___x_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_mixY___boxed(lean_object* v_B_52_, lean_object* v_n_53_, lean_object* v_n_x27_54_, lean_object* v_X_55_, lean_object* v_X_x27_56_, lean_object* v_c_57_, lean_object* v_s_58_, lean_object* v_p_59_, lean_object* v_a_60_){
_start:
{
lean_object* v_res_61_; 
v_res_61_ = lp_TensorEngine_TensorEngine_Programs_Univ_mixY(v_B_52_, v_n_53_, v_n_x27_54_, v_X_55_, v_X_x27_56_, v_c_57_, v_s_58_, v_p_59_, v_a_60_);
lean_dec(v_B_52_);
return v_res_61_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stein(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Layered_Rows(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Layered_Interp(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stein(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Layered_Rows(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
