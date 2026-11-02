// Lean compiler output
// Module: TensorEngine.Proofs.PreNormLimit.Init
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.PreNormLimit.Depth public import TensorEngine.Proofs.PreNormLimit.Order public import TensorEngine.Proofs.PreNormLimit.Prog public import TensorEngine.Proofs.Programs.Degenerate.FrozenDefs public import TensorEngine.Proofs.Programs.General.Algebra public import TensorEngine.Proofs.Programs.General.X.MlpStep public import TensorEngine.Proofs.Programs.Stability.Tail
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
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_iF(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_eg(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_x0Row___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_x0Row___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_x0Row(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_PreNormLimit_Init_0__TensorEngine_Programs_PreNorm_cfN_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_PreNormLimit_Init_0__TensorEngine_Programs_PreNorm_cfN_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_PreNormLimit_Init_0__TensorEngine_Programs_PreNorm_cfN_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_PreNormLimit_Init_0__TensorEngine_Programs_PreNorm_cfN_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_x0Row___lam__0(lean_object* v_L_1_, lean_object* v_T_2_, lean_object* v___x_3_, lean_object* v_k_4_, lean_object* v_g_5_, lean_object* v_j_6_){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; 
v___x_7_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_iF(v_L_1_, v_T_2_, v_j_6_, v___x_3_);
v___x_8_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_4_, v_g_5_, v___x_7_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_x0Row___lam__0___boxed(lean_object* v_L_9_, lean_object* v_T_10_, lean_object* v___x_11_, lean_object* v_k_12_, lean_object* v_g_13_, lean_object* v_j_14_){
_start:
{
lean_object* v_res_15_; 
v_res_15_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_x0Row___lam__0(v_L_9_, v_T_10_, v___x_11_, v_k_12_, v_g_13_, v_j_14_);
lean_dec(v_j_14_);
lean_dec(v_k_12_);
lean_dec(v___x_11_);
lean_dec(v_T_10_);
lean_dec(v_L_9_);
return v_res_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_x0Row(lean_object* v_c_16_, lean_object* v_L_17_, lean_object* v_T_18_, lean_object* v_l_19_, lean_object* v_k_20_, lean_object* v_g_21_){
_start:
{
lean_object* v___x_22_; lean_object* v___f_23_; lean_object* v___x_24_; lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___f_27_; lean_object* v___f_28_; 
v___x_22_ = lean_unsigned_to_nat(0u);
lean_inc(v_g_21_);
lean_inc(v_k_20_);
v___f_23_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_PreNorm_x0Row___lam__0___boxed), 6, 5);
lean_closure_set(v___f_23_, 0, v_L_17_);
lean_closure_set(v___f_23_, 1, v_T_18_);
lean_closure_set(v___f_23_, 2, v___x_22_);
lean_closure_set(v___f_23_, 3, v_k_20_);
lean_closure_set(v___f_23_, 4, v_g_21_);
v___x_24_ = lp_TensorEngine_TensorEngine_Programs_eg(v_k_20_, v_g_21_, v___x_22_);
lean_dec(v_k_20_);
v___x_25_ = l_List_finRange(v_l_19_);
v___x_26_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_25_, v___f_23_);
v___f_27_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_27_, 0, v_c_16_);
lean_closure_set(v___f_27_, 1, v___x_26_);
v___f_28_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_28_, 0, v___x_24_);
lean_closure_set(v___f_28_, 1, v___f_27_);
return v___f_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_PreNormLimit_Init_0__TensorEngine_Programs_PreNorm_cfN_match__1_splitter___redArg(lean_object* v_x_29_, lean_object* v_h__1_30_, lean_object* v_h__2_31_){
_start:
{
lean_object* v_zero_32_; uint8_t v_isZero_33_; 
v_zero_32_ = lean_unsigned_to_nat(0u);
v_isZero_33_ = lean_nat_dec_eq(v_x_29_, v_zero_32_);
if (v_isZero_33_ == 1)
{
lean_object* v___x_34_; lean_object* v___x_35_; 
lean_dec(v_h__2_31_);
v___x_34_ = lean_box(0);
v___x_35_ = lean_apply_1(v_h__1_30_, v___x_34_);
return v___x_35_;
}
else
{
lean_object* v_one_36_; lean_object* v_n_37_; lean_object* v___x_38_; 
lean_dec(v_h__1_30_);
v_one_36_ = lean_unsigned_to_nat(1u);
v_n_37_ = lean_nat_sub(v_x_29_, v_one_36_);
v___x_38_ = lean_apply_1(v_h__2_31_, v_n_37_);
return v___x_38_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_PreNormLimit_Init_0__TensorEngine_Programs_PreNorm_cfN_match__1_splitter___redArg___boxed(lean_object* v_x_39_, lean_object* v_h__1_40_, lean_object* v_h__2_41_){
_start:
{
lean_object* v_res_42_; 
v_res_42_ = lp_TensorEngine___private_TensorEngine_Proofs_PreNormLimit_Init_0__TensorEngine_Programs_PreNorm_cfN_match__1_splitter___redArg(v_x_39_, v_h__1_40_, v_h__2_41_);
lean_dec(v_x_39_);
return v_res_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_PreNormLimit_Init_0__TensorEngine_Programs_PreNorm_cfN_match__1_splitter(lean_object* v_motive_43_, lean_object* v_x_44_, lean_object* v_h__1_45_, lean_object* v_h__2_46_){
_start:
{
lean_object* v_zero_47_; uint8_t v_isZero_48_; 
v_zero_47_ = lean_unsigned_to_nat(0u);
v_isZero_48_ = lean_nat_dec_eq(v_x_44_, v_zero_47_);
if (v_isZero_48_ == 1)
{
lean_object* v___x_49_; lean_object* v___x_50_; 
lean_dec(v_h__2_46_);
v___x_49_ = lean_box(0);
v___x_50_ = lean_apply_1(v_h__1_45_, v___x_49_);
return v___x_50_;
}
else
{
lean_object* v_one_51_; lean_object* v_n_52_; lean_object* v___x_53_; 
lean_dec(v_h__1_45_);
v_one_51_ = lean_unsigned_to_nat(1u);
v_n_52_ = lean_nat_sub(v_x_44_, v_one_51_);
v___x_53_ = lean_apply_1(v_h__2_46_, v_n_52_);
return v___x_53_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_PreNormLimit_Init_0__TensorEngine_Programs_PreNorm_cfN_match__1_splitter___boxed(lean_object* v_motive_54_, lean_object* v_x_55_, lean_object* v_h__1_56_, lean_object* v_h__2_57_){
_start:
{
lean_object* v_res_58_; 
v_res_58_ = lp_TensorEngine___private_TensorEngine_Proofs_PreNormLimit_Init_0__TensorEngine_Programs_PreNorm_cfN_match__1_splitter(v_motive_54_, v_x_55_, v_h__1_56_, v_h__2_57_);
lean_dec(v_x_55_);
return v_res_58_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_PreNormLimit_Depth(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_PreNormLimit_Order(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_PreNormLimit_Prog(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenDefs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Algebra(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpStep(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Tail(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_PreNormLimit_Init(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_PreNormLimit_Depth(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_PreNormLimit_Order(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_PreNormLimit_Prog(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Algebra(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpStep(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Tail(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
