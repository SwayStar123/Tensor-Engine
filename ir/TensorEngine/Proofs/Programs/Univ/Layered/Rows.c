// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Univ.Layered.Rows
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Univ.Layered.Split public import TensorEngine.Proofs.Programs.Univ.SubGaussian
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_rowS___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_rowS___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_rowS(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_rowS___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_rowS___redArg___lam__0(lean_object* v_w_1_, lean_object* v_X_2_, lean_object* v_b_3_, lean_object* v_j_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___f_7_; 
lean_inc(v_j_4_);
v___x_5_ = lean_apply_1(v_w_1_, v_j_4_);
v___x_6_ = lean_apply_2(v_X_2_, v_j_4_, v_b_3_);
v___f_7_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_7_, 0, v___x_5_);
lean_closure_set(v___f_7_, 1, v___x_6_);
return v___f_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_rowS___redArg(lean_object* v_n_8_, lean_object* v_X_9_, lean_object* v_w_10_, lean_object* v_b_11_){
_start:
{
lean_object* v___f_12_; lean_object* v___x_13_; lean_object* v___x_14_; 
v___f_12_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Univ_rowS___redArg___lam__0), 4, 3);
lean_closure_set(v___f_12_, 0, v_w_10_);
lean_closure_set(v___f_12_, 1, v_X_9_);
lean_closure_set(v___f_12_, 2, v_b_11_);
v___x_13_ = l_List_finRange(v_n_8_);
v___x_14_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_13_, v___f_12_);
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_rowS(lean_object* v_n_15_, lean_object* v_B_16_, lean_object* v_X_17_, lean_object* v_w_18_, lean_object* v_b_19_){
_start:
{
lean_object* v___x_20_; 
v___x_20_ = lp_TensorEngine_TensorEngine_Programs_Univ_rowS___redArg(v_n_15_, v_X_17_, v_w_18_, v_b_19_);
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_rowS___boxed(lean_object* v_n_21_, lean_object* v_B_22_, lean_object* v_X_23_, lean_object* v_w_24_, lean_object* v_b_25_){
_start:
{
lean_object* v_res_26_; 
v_res_26_ = lp_TensorEngine_TensorEngine_Programs_Univ_rowS(v_n_21_, v_B_22_, v_X_23_, v_w_24_, v_b_25_);
lean_dec(v_B_22_);
return v_res_26_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Layered_Split(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_SubGaussian(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Layered_Rows(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Layered_Split(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_SubGaussian(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
