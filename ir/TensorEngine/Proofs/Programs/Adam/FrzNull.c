// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Adam.FrzNull
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.Algebra.BigOperators.Ring.Finset public import Mathlib.Data.Finset.Basic public import Mathlib.MeasureTheory.Measure.MeasureSpaceDef public import Mathlib.Analysis.SpecialFunctions.Exponential public import Mathlib.Analysis.Analytic.Order public import Mathlib.Analysis.SpecialFunctions.Complex.Analytic public import Mathlib.Analysis.SpecialFunctions.ExpDeriv public import Mathlib.Analysis.SpecialFunctions.Pow.Real public import Mathlib.MeasureTheory.Topology public import TensorEngine.Proofs.Programs.Adam.IdealPL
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
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_mathlib_Finset_Icc___at___00Nat_divisorsAntidiagonal_spec__0(lean_object*, lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* l_List_range(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_frz___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_frz___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_frz(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_frz___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_frzSum___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_frzSum(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_frzSum___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_mB___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_mB___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_mB(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_frz___redArg(lean_object* v_g_1_, lean_object* v_r_2_, lean_object* v_a_3_, lean_object* v_i_4_){
_start:
{
uint8_t v___x_5_; 
v___x_5_ = lean_nat_dec_lt(v_i_4_, v_r_2_);
if (v___x_5_ == 0)
{
uint8_t v___x_6_; 
lean_dec(v_g_1_);
v___x_6_ = lean_nat_dec_eq(v_i_4_, v_r_2_);
lean_dec(v_i_4_);
if (v___x_6_ == 0)
{
lean_object* v___x_7_; 
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_7_;
}
else
{
lean_inc(v_a_3_);
return v_a_3_;
}
}
else
{
lean_object* v___x_8_; 
v___x_8_ = lean_apply_1(v_g_1_, v_i_4_);
return v___x_8_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_frz___redArg___boxed(lean_object* v_g_9_, lean_object* v_r_10_, lean_object* v_a_11_, lean_object* v_i_12_){
_start:
{
lean_object* v_res_13_; 
v_res_13_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_frz___redArg(v_g_9_, v_r_10_, v_a_11_, v_i_12_);
lean_dec(v_a_11_);
lean_dec(v_r_10_);
return v_res_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_frz(lean_object* v_g_14_, lean_object* v_r_15_, lean_object* v_a_16_, lean_object* v_k_17_, lean_object* v_i_18_){
_start:
{
lean_object* v___x_19_; 
v___x_19_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_frz___redArg(v_g_14_, v_r_15_, v_a_16_, v_i_18_);
return v___x_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_frz___boxed(lean_object* v_g_20_, lean_object* v_r_21_, lean_object* v_a_22_, lean_object* v_k_23_, lean_object* v_i_24_){
_start:
{
lean_object* v_res_25_; 
v_res_25_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_frz(v_g_20_, v_r_21_, v_a_22_, v_k_23_, v_i_24_);
lean_dec(v_k_23_);
lean_dec(v_a_22_);
lean_dec(v_r_21_);
return v_res_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_frzSum___lam__0(lean_object* v_g_26_, lean_object* v_r_27_, lean_object* v_a_28_, lean_object* v_A_29_, lean_object* v_k_30_){
_start:
{
lean_object* v___x_31_; lean_object* v___x_32_; lean_object* v___x_33_; lean_object* v___x_34_; 
v___x_31_ = lean_unsigned_to_nat(1u);
v___x_32_ = lean_nat_add(v_k_30_, v___x_31_);
v___x_33_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_frz___boxed), 5, 4);
lean_closure_set(v___x_33_, 0, v_g_26_);
lean_closure_set(v___x_33_, 1, v_r_27_);
lean_closure_set(v___x_33_, 2, v_a_28_);
lean_closure_set(v___x_33_, 3, v_k_30_);
v___x_34_ = lean_apply_2(v_A_29_, v___x_32_, v___x_33_);
return v___x_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_frzSum(lean_object* v_A_35_, lean_object* v_g_36_, lean_object* v_r_37_, lean_object* v_s_38_, lean_object* v_a_39_){
_start:
{
lean_object* v___f_40_; lean_object* v___x_41_; lean_object* v___x_42_; 
lean_inc(v_r_37_);
v___f_40_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_frzSum___lam__0), 5, 4);
lean_closure_set(v___f_40_, 0, v_g_36_);
lean_closure_set(v___f_40_, 1, v_r_37_);
lean_closure_set(v___f_40_, 2, v_a_39_);
lean_closure_set(v___f_40_, 3, v_A_35_);
v___x_41_ = lp_mathlib_Finset_Icc___at___00Nat_divisorsAntidiagonal_spec__0(v_r_37_, v_s_38_);
lean_dec(v_r_37_);
v___x_42_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_41_, v___f_40_);
return v___x_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_frzSum___boxed(lean_object* v_A_43_, lean_object* v_g_44_, lean_object* v_r_45_, lean_object* v_s_46_, lean_object* v_a_47_){
_start:
{
lean_object* v_res_48_; 
v_res_48_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_frzSum(v_A_43_, v_g_44_, v_r_45_, v_s_46_, v_a_47_);
lean_dec(v_s_46_);
return v_res_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_mB___lam__0(lean_object* v_00_u03b2_49_, lean_object* v_r_50_, lean_object* v_g_51_, lean_object* v_i_52_){
_start:
{
lean_object* v___x_53_; lean_object* v___f_54_; lean_object* v___f_55_; lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___f_58_; lean_object* v___x_59_; lean_object* v___f_60_; 
v___x_53_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_inc(v_00_u03b2_49_);
v___f_54_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_54_, 0, v_00_u03b2_49_);
v___f_55_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_55_, 0, v___x_53_);
lean_closure_set(v___f_55_, 1, v___f_54_);
v___x_56_ = lean_nat_sub(v_r_50_, v_i_52_);
v___x_57_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_56_, v_00_u03b2_49_);
lean_dec(v___x_56_);
v___f_58_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_58_, 0, v___f_55_);
lean_closure_set(v___f_58_, 1, v___x_57_);
v___x_59_ = lean_apply_1(v_g_51_, v_i_52_);
v___f_60_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_60_, 0, v___f_58_);
lean_closure_set(v___f_60_, 1, v___x_59_);
return v___f_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_mB___lam__0___boxed(lean_object* v_00_u03b2_61_, lean_object* v_r_62_, lean_object* v_g_63_, lean_object* v_i_64_){
_start:
{
lean_object* v_res_65_; 
v_res_65_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_mB___lam__0(v_00_u03b2_61_, v_r_62_, v_g_63_, v_i_64_);
lean_dec(v_r_62_);
return v_res_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_mB(lean_object* v_00_u03b2_66_, lean_object* v_g_67_, lean_object* v_r_68_){
_start:
{
lean_object* v___f_69_; lean_object* v___x_70_; lean_object* v___x_71_; 
lean_inc(v_r_68_);
v___f_69_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_mB___lam__0___boxed), 4, 3);
lean_closure_set(v___f_69_, 0, v_00_u03b2_66_);
lean_closure_set(v___f_69_, 1, v_r_68_);
lean_closure_set(v___f_69_, 2, v_g_67_);
v___x_70_ = l_List_range(v_r_68_);
v___x_71_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_70_, v___f_69_);
return v___x_71_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Data_Finset_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Measure_MeasureSpaceDef(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_SpecialFunctions_Exponential(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Analytic_Order(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_SpecialFunctions_Complex_Analytic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_SpecialFunctions_ExpDeriv(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_SpecialFunctions_Pow_Real(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Topology(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_IdealPL(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_FrzNull(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Data_Finset_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_MeasureTheory_Measure_MeasureSpaceDef(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Analysis_SpecialFunctions_Exponential(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Analysis_Analytic_Order(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Analysis_SpecialFunctions_Complex_Analytic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Analysis_SpecialFunctions_ExpDeriv(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Analysis_SpecialFunctions_Pow_Real(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_MeasureTheory_Topology(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_IdealPL(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
