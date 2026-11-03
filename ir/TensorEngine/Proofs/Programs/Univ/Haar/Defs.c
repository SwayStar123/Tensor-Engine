// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Univ.Haar.Defs
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Function.SpecialFunctions.Inner public import Mathlib.Probability.Distributions.Gaussian.Multivariate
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
lean_object* lp_mathlib_Nat_cast___at___00ENNReal_instAddCommMonoidWithOne_spec__0(lean_object*);
lean_object* lp_mathlib_Equiv_refl(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols___redArg___lam__0(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00TensorEngine_Programs_Univ_Haar_cols_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_cols___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_cols___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_cols(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_cols___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols___redArg___lam__0(lean_object* v_C_1_, lean_object* v_i_2_, lean_object* v_j_3_){
_start:
{
lean_object* v___x_4_; 
v___x_4_ = lean_apply_2(v_C_1_, v_j_3_, v_i_2_);
return v___x_4_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols___redArg___closed__0(void){
_start:
{
lean_object* v___x_5_; 
v___x_5_ = lp_mathlib_Equiv_refl(lean_box(0));
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols___redArg(lean_object* v_C_6_, lean_object* v_a_7_, lean_object* v_a_8_){
_start:
{
lean_object* v___x_9_; lean_object* v_toFun_10_; lean_object* v___f_11_; lean_object* v___x_12_; 
v___x_9_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols___redArg___closed__0);
v_toFun_10_ = lean_ctor_get(v___x_9_, 0);
v___f_11_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols___redArg___lam__0), 3, 1);
lean_closure_set(v___f_11_, 0, v_C_6_);
lean_inc(v_toFun_10_);
v___x_12_ = lean_apply_3(v_toFun_10_, v___f_11_, v_a_7_, v_a_8_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols(lean_object* v_n_13_, lean_object* v_C_14_, lean_object* v_a_15_, lean_object* v_a_16_){
_start:
{
lean_object* v___x_17_; 
v___x_17_ = lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols___redArg(v_C_14_, v_a_15_, v_a_16_);
return v___x_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols___boxed(lean_object* v_n_18_, lean_object* v_C_19_, lean_object* v_a_20_, lean_object* v_a_21_){
_start:
{
lean_object* v_res_22_; 
v_res_22_ = lp_TensorEngine_TensorEngine_Programs_Univ_Haar_ofCols(v_n_18_, v_C_19_, v_a_20_, v_a_21_);
lean_dec(v_n_18_);
return v_res_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00TensorEngine_Programs_Univ_Haar_cols_spec__0(lean_object* v_a_23_){
_start:
{
lean_object* v___x_24_; lean_object* v___x_25_; 
v___x_24_ = lp_mathlib_Nat_cast___at___00ENNReal_instAddCommMonoidWithOne_spec__0(v_a_23_);
v___x_25_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_25_, 0, v___x_24_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_cols___redArg___lam__0(lean_object* v_G_26_, lean_object* v_j_27_, lean_object* v_i_28_){
_start:
{
lean_object* v___x_29_; 
v___x_29_ = lean_apply_2(v_G_26_, v_i_28_, v_j_27_);
return v___x_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_cols___redArg(lean_object* v_G_30_, lean_object* v_j_31_){
_start:
{
lean_object* v___f_32_; 
v___f_32_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Univ_Haar_cols___redArg___lam__0), 3, 2);
lean_closure_set(v___f_32_, 0, v_G_30_);
lean_closure_set(v___f_32_, 1, v_j_31_);
return v___f_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_cols(lean_object* v_n_33_, lean_object* v_G_34_, lean_object* v_j_35_){
_start:
{
lean_object* v___f_36_; 
v___f_36_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Univ_Haar_cols___redArg___lam__0), 3, 2);
lean_closure_set(v___f_36_, 0, v_G_34_);
lean_closure_set(v___f_36_, 1, v_j_35_);
return v___f_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_cols___boxed(lean_object* v_n_37_, lean_object* v_G_38_, lean_object* v_j_39_){
_start:
{
lean_object* v_res_40_; 
v_res_40_ = lp_TensorEngine_TensorEngine_Programs_Univ_Haar_cols(v_n_37_, v_G_38_, v_j_39_);
lean_dec(v_n_37_);
return v_res_40_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Function_SpecialFunctions_Inner(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Multivariate(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Haar_Defs(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_MeasureTheory_Function_SpecialFunctions_Inner(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Multivariate(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
