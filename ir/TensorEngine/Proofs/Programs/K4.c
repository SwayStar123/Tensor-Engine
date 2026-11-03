// Lean compiler output
// Module: TensorEngine.Proofs.Programs.K4
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Independence.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Programs.MasterThm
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
lean_object* lp_TensorEngine_TensorEngine_Programs_blk___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_blk___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_blkLin___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_blkLin___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_blkLin(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_blkLin___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_toPS(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_toPS___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_usedOnceMat(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_usedOnceMat___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_blkLin___redArg___lam__0(lean_object* v_w_1_, lean_object* v_Ws_2_, lean_object* v___y_3_, lean_object* v___y_4_){
_start:
{
lean_object* v___x_5_; 
v___x_5_ = lp_TensorEngine_TensorEngine_Programs_blk___redArg(v_Ws_2_, v_w_1_, v___y_3_, v___y_4_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_blkLin___redArg(lean_object* v_w_6_){
_start:
{
lean_object* v___f_7_; 
v___f_7_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_blkLin___redArg___lam__0), 4, 1);
lean_closure_set(v___f_7_, 0, v_w_6_);
return v___f_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_blkLin(lean_object* v_M_8_, lean_object* v_n_9_, lean_object* v_w_10_){
_start:
{
lean_object* v___f_11_; 
v___f_11_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_blkLin___redArg___lam__0), 4, 1);
lean_closure_set(v___f_11_, 0, v_w_10_);
return v___f_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_blkLin___boxed(lean_object* v_M_12_, lean_object* v_n_13_, lean_object* v_w_14_){
_start:
{
lean_object* v_res_15_; 
v_res_15_ = lp_TensorEngine_TensorEngine_Programs_blkLin(v_M_12_, v_n_13_, v_w_14_);
lean_dec(v_n_13_);
lean_dec(v_M_12_);
return v_res_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_toPS(lean_object* v_M_16_, lean_object* v_mat_17_, lean_object* v_n_18_, lean_object* v_x_19_, lean_object* v_a_20_){
_start:
{
lean_object* v_zero_21_; uint8_t v_isZero_22_; 
v_zero_21_ = lean_unsigned_to_nat(0u);
v_isZero_22_ = lean_nat_dec_eq(v_x_19_, v_zero_21_);
if (v_isZero_22_ == 1)
{
lean_object* v___x_23_; 
lean_dec(v_a_20_);
lean_dec(v_n_18_);
lean_dec_ref(v_mat_17_);
lean_dec(v_M_16_);
v___x_23_ = lean_box(0);
return v___x_23_;
}
else
{
lean_object* v_one_24_; lean_object* v_n_25_; lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___x_29_; 
v_one_24_ = lean_unsigned_to_nat(1u);
v_n_25_ = lean_nat_sub(v_x_19_, v_one_24_);
lean_inc(v_a_20_);
lean_inc(v_n_18_);
lean_inc_ref(v_mat_17_);
lean_inc(v_M_16_);
v___x_26_ = lp_TensorEngine_TensorEngine_Programs_toPS(v_M_16_, v_mat_17_, v_n_18_, v_n_25_, v_a_20_);
v___x_27_ = lean_apply_1(v_mat_17_, v_n_25_);
v___x_28_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_blk___boxed), 6, 4);
lean_closure_set(v___x_28_, 0, v_M_16_);
lean_closure_set(v___x_28_, 1, v_n_18_);
lean_closure_set(v___x_28_, 2, v_a_20_);
lean_closure_set(v___x_28_, 3, v___x_27_);
v___x_29_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_29_, 0, v___x_26_);
lean_ctor_set(v___x_29_, 1, v___x_28_);
return v___x_29_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_toPS___boxed(lean_object* v_M_30_, lean_object* v_mat_31_, lean_object* v_n_32_, lean_object* v_x_33_, lean_object* v_a_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_Programs_toPS(v_M_30_, v_mat_31_, v_n_32_, v_x_33_, v_a_34_);
lean_dec(v_x_33_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_usedOnceMat(lean_object* v_k_36_, lean_object* v_t_37_){
_start:
{
uint8_t v___x_38_; 
v___x_38_ = lean_nat_dec_le(v_t_37_, v_k_36_);
if (v___x_38_ == 0)
{
lean_inc(v_k_36_);
return v_k_36_;
}
else
{
lean_inc(v_t_37_);
return v_t_37_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_usedOnceMat___boxed(lean_object* v_k_39_, lean_object* v_t_40_){
_start:
{
lean_object* v_res_41_; 
v_res_41_ = lp_TensorEngine_TensorEngine_Programs_usedOnceMat(v_k_39_, v_t_40_);
lean_dec(v_t_40_);
lean_dec(v_k_39_);
return v_res_41_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_MasterThm(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_K4(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Independence_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_MasterThm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
