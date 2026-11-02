// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Transpose.ResampleT
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.ResampleLaw public import TensorEngine.Proofs.Programs.Transpose.Defs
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
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colMap___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colMap___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colMap___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colMap(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colMap___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_killMap___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_killMap___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_killMap___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_killMap(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_killMap___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colMap___redArg___lam__0(lean_object* v_j_1_, lean_object* v_w0_2_, lean_object* v_W_3_, lean_object* v_u_4_, lean_object* v_i_5_){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___f_10_; 
lean_inc(v_i_5_);
v___x_6_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_6_, 0, v_i_5_);
lean_ctor_set(v___x_6_, 1, v_j_1_);
v___x_7_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_7_, 0, v_w0_2_);
lean_ctor_set(v___x_7_, 1, v___x_6_);
v___x_8_ = lean_apply_1(v_W_3_, v___x_7_);
v___x_9_ = lean_apply_1(v_u_4_, v_i_5_);
v___f_10_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_10_, 0, v___x_8_);
lean_closure_set(v___f_10_, 1, v___x_9_);
return v___f_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colMap___redArg___lam__1(lean_object* v_w0_11_, lean_object* v_u_12_, lean_object* v_n_13_, lean_object* v_W_14_, lean_object* v_j_15_){
_start:
{
lean_object* v___f_16_; lean_object* v___x_17_; lean_object* v___x_18_; 
v___f_16_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_colMap___redArg___lam__0), 5, 4);
lean_closure_set(v___f_16_, 0, v_j_15_);
lean_closure_set(v___f_16_, 1, v_w0_11_);
lean_closure_set(v___f_16_, 2, v_W_14_);
lean_closure_set(v___f_16_, 3, v_u_12_);
v___x_17_ = l_List_finRange(v_n_13_);
v___x_18_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_17_, v___f_16_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colMap___redArg(lean_object* v_n_19_, lean_object* v_w0_20_, lean_object* v_u_21_){
_start:
{
lean_object* v___f_22_; 
v___f_22_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_colMap___redArg___lam__1), 5, 3);
lean_closure_set(v___f_22_, 0, v_w0_20_);
lean_closure_set(v___f_22_, 1, v_u_21_);
lean_closure_set(v___f_22_, 2, v_n_19_);
return v___f_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colMap(lean_object* v_M_23_, lean_object* v_n_24_, lean_object* v_w0_25_, lean_object* v_u_26_){
_start:
{
lean_object* v___f_27_; 
v___f_27_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_colMap___redArg___lam__1), 5, 3);
lean_closure_set(v___f_27_, 0, v_w0_25_);
lean_closure_set(v___f_27_, 1, v_u_26_);
lean_closure_set(v___f_27_, 2, v_n_24_);
return v___f_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_colMap___boxed(lean_object* v_M_28_, lean_object* v_n_29_, lean_object* v_w0_30_, lean_object* v_u_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine_TensorEngine_Programs_colMap(v_M_28_, v_n_29_, v_w0_30_, v_u_31_);
lean_dec(v_M_28_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_killMap___redArg___lam__0(lean_object* v_w0_33_, lean_object* v_W_34_, lean_object* v_c_35_){
_start:
{
lean_object* v_fst_36_; uint8_t v___x_37_; 
v_fst_36_ = lean_ctor_get(v_c_35_, 0);
v___x_37_ = lean_nat_dec_eq(v_fst_36_, v_w0_33_);
if (v___x_37_ == 0)
{
lean_object* v___x_38_; 
v___x_38_ = lean_apply_1(v_W_34_, v_c_35_);
return v___x_38_;
}
else
{
lean_object* v___x_39_; 
lean_dec_ref(v_c_35_);
lean_dec(v_W_34_);
v___x_39_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_39_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_killMap___redArg___lam__0___boxed(lean_object* v_w0_40_, lean_object* v_W_41_, lean_object* v_c_42_){
_start:
{
lean_object* v_res_43_; 
v_res_43_ = lp_TensorEngine_TensorEngine_Programs_killMap___redArg___lam__0(v_w0_40_, v_W_41_, v_c_42_);
lean_dec(v_w0_40_);
return v_res_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_killMap___redArg(lean_object* v_w0_44_){
_start:
{
lean_object* v___f_45_; 
v___f_45_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_killMap___redArg___lam__0___boxed), 3, 1);
lean_closure_set(v___f_45_, 0, v_w0_44_);
return v___f_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_killMap(lean_object* v_M_46_, lean_object* v_n_47_, lean_object* v_w0_48_){
_start:
{
lean_object* v___f_49_; 
v___f_49_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_killMap___redArg___lam__0___boxed), 3, 1);
lean_closure_set(v___f_49_, 0, v_w0_48_);
return v___f_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_killMap___boxed(lean_object* v_M_50_, lean_object* v_n_51_, lean_object* v_w0_52_){
_start:
{
lean_object* v_res_53_; 
v_res_53_ = lp_TensorEngine_TensorEngine_Programs_killMap(v_M_50_, v_n_51_, v_w0_52_);
lean_dec(v_n_51_);
lean_dec(v_M_50_);
return v_res_53_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_ResampleLaw(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_ResampleT(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_ResampleLaw(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
