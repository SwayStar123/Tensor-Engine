// Lean compiler output
// Module: TensorEngine.Proofs.TrainedRules.SplitWitness
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Independence.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import Mathlib.Data.Finset.Basic public import Mathlib.MeasureTheory.Measure.MeasureSpaceDef public import Mathlib.Probability.Distributions.Gaussian.Real public import Mathlib.Basic.Real.Basic public import Mathlib.Tactic.Ring public import TensorEngine.Proofs.TrainedRules.WitnessSpace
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Multiset_map___redArg(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_foldrTR___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_zS___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_zS(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_zS___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_eS___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_eS(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_eS___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_bS___redArg___lam__0(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Rules_Trained_Witness_bS_spec__0_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Rules_Trained_Witness_bS_spec__0_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Rules_Trained_Witness_bS_spec__0_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Rules_Trained_Witness_bS_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Rules_Trained_Witness_bS_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_bS___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_bS(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_bS___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Rules_Trained_Witness_bS_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_zS___redArg(lean_object* v_i_1_, lean_object* v_j_2_, lean_object* v_a_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_4_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_4_, 0, v_i_1_);
lean_ctor_set(v___x_4_, 1, v_j_2_);
v___x_5_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_5_, 0, v___x_4_);
v___x_6_ = lean_apply_1(v_a_3_, v___x_5_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_zS(lean_object* v_m_7_, lean_object* v_p_8_, lean_object* v_i_9_, lean_object* v_j_10_, lean_object* v_a_11_){
_start:
{
lean_object* v___x_12_; 
v___x_12_ = lp_TensorEngine_TensorEngine_Rules_Trained_Witness_zS___redArg(v_i_9_, v_j_10_, v_a_11_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_zS___boxed(lean_object* v_m_13_, lean_object* v_p_14_, lean_object* v_i_15_, lean_object* v_j_16_, lean_object* v_a_17_){
_start:
{
lean_object* v_res_18_; 
v_res_18_ = lp_TensorEngine_TensorEngine_Rules_Trained_Witness_zS(v_m_13_, v_p_14_, v_i_15_, v_j_16_, v_a_17_);
lean_dec(v_p_14_);
lean_dec(v_m_13_);
return v_res_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_eS___redArg(lean_object* v_j_19_, lean_object* v_a_20_){
_start:
{
lean_object* v___x_21_; lean_object* v___x_22_; 
v___x_21_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_21_, 0, v_j_19_);
v___x_22_ = lean_apply_1(v_a_20_, v___x_21_);
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_eS(lean_object* v_m_23_, lean_object* v_p_24_, lean_object* v_j_25_, lean_object* v_a_26_){
_start:
{
lean_object* v___x_27_; 
v___x_27_ = lp_TensorEngine_TensorEngine_Rules_Trained_Witness_eS___redArg(v_j_25_, v_a_26_);
return v___x_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_eS___boxed(lean_object* v_m_28_, lean_object* v_p_29_, lean_object* v_j_30_, lean_object* v_a_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine_TensorEngine_Rules_Trained_Witness_eS(v_m_28_, v_p_29_, v_j_30_, v_a_31_);
lean_dec(v_p_29_);
lean_dec(v_m_28_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_bS___redArg___lam__0(lean_object* v_j_33_, lean_object* v_a_34_, lean_object* v_i_35_){
_start:
{
lean_object* v___x_36_; lean_object* v___x_37_; lean_object* v___x_38_; 
v___x_36_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_36_, 0, v_i_35_);
lean_ctor_set(v___x_36_, 1, v_j_33_);
v___x_37_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_37_, 0, v___x_36_);
v___x_38_ = lean_apply_1(v_a_34_, v___x_37_);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Rules_Trained_Witness_bS_spec__0_spec__0(lean_object* v_s_40_){
_start:
{
lean_object* v___f_41_; lean_object* v___x_42_; lean_object* v___x_43_; 
v___f_41_ = ((lean_object*)(lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Rules_Trained_Witness_bS_spec__0_spec__0___closed__0));
v___x_42_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_43_ = l_List_foldrTR___redArg(v___f_41_, v___x_42_, v_s_40_);
return v___x_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Rules_Trained_Witness_bS_spec__0___redArg(lean_object* v_s_44_, lean_object* v_f_45_){
_start:
{
lean_object* v___x_46_; lean_object* v___x_47_; 
v___x_46_ = lp_mathlib_Multiset_map___redArg(v_f_45_, v_s_44_);
v___x_47_ = lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Rules_Trained_Witness_bS_spec__0_spec__0(v___x_46_);
return v___x_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_bS___redArg(lean_object* v_p_48_, lean_object* v_k_49_, lean_object* v_j_50_, lean_object* v_a_51_){
_start:
{
lean_object* v___f_52_; lean_object* v___x_53_; lean_object* v___x_54_; lean_object* v___f_55_; 
v___f_52_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_Trained_Witness_bS___redArg___lam__0), 3, 2);
lean_closure_set(v___f_52_, 0, v_j_50_);
lean_closure_set(v___f_52_, 1, v_a_51_);
v___x_53_ = l_List_finRange(v_p_48_);
v___x_54_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Rules_Trained_Witness_bS_spec__0___redArg(v___x_53_, v___f_52_);
v___f_55_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_55_, 0, v_k_49_);
lean_closure_set(v___f_55_, 1, v___x_54_);
return v___f_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_bS(lean_object* v_m_56_, lean_object* v_p_57_, lean_object* v_k_58_, lean_object* v_j_59_, lean_object* v_a_60_){
_start:
{
lean_object* v___x_61_; 
v___x_61_ = lp_TensorEngine_TensorEngine_Rules_Trained_Witness_bS___redArg(v_p_57_, v_k_58_, v_j_59_, v_a_60_);
return v___x_61_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_Witness_bS___boxed(lean_object* v_m_62_, lean_object* v_p_63_, lean_object* v_k_64_, lean_object* v_j_65_, lean_object* v_a_66_){
_start:
{
lean_object* v_res_67_; 
v_res_67_ = lp_TensorEngine_TensorEngine_Rules_Trained_Witness_bS(v_m_62_, v_p_63_, v_k_64_, v_j_65_, v_a_66_);
lean_dec(v_m_62_);
return v_res_67_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Rules_Trained_Witness_bS_spec__0(lean_object* v_00_u03b9_68_, lean_object* v_s_69_, lean_object* v_f_70_){
_start:
{
lean_object* v___x_71_; 
v___x_71_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Rules_Trained_Witness_bS_spec__0___redArg(v_s_69_, v_f_70_);
return v___x_71_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Data_Finset_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Measure_MeasureSpaceDef(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Basic_Real_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_Ring(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_WitnessSpace(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_SplitWitness(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Data_Finset_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_MeasureTheory_Measure_MeasureSpaceDef(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Basic_Real_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_Ring(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_WitnessSpace(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
