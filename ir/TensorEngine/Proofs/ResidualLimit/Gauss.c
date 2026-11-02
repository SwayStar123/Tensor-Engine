// Lean compiler output
// Module: TensorEngine.Proofs.ResidualLimit.Gauss
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Limits.Netsor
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Multiset_map___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_foldrTR___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_cf___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_cf___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_cf(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_cf___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_strmL___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_strmL___lam__0___boxed(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_strmL_spec__0_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_strmL_spec__0_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_strmL_spec__0_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_strmL_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_strmL_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_strmL(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_strmL_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_qvar___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_qvar___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_qvar(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_qvarN(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_cf___redArg(lean_object* v_c_1_, lean_object* v_j_2_){
_start:
{
lean_object* v___x_3_; uint8_t v___x_4_; 
v___x_3_ = lean_unsigned_to_nat(0u);
v___x_4_ = lean_nat_dec_eq(v_j_2_, v___x_3_);
if (v___x_4_ == 0)
{
lean_inc(v_c_1_);
return v_c_1_;
}
else
{
lean_object* v___x_5_; 
v___x_5_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_5_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_cf___redArg___boxed(lean_object* v_c_6_, lean_object* v_j_7_){
_start:
{
lean_object* v_res_8_; 
v_res_8_ = lp_TensorEngine_TensorEngine_Programs_ResNet_cf___redArg(v_c_6_, v_j_7_);
lean_dec(v_j_7_);
lean_dec(v_c_6_);
return v_res_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_cf(lean_object* v_c_9_, lean_object* v_m_10_, lean_object* v_j_11_){
_start:
{
lean_object* v___x_12_; 
v___x_12_ = lp_TensorEngine_TensorEngine_Programs_ResNet_cf___redArg(v_c_9_, v_j_11_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_cf___boxed(lean_object* v_c_13_, lean_object* v_m_14_, lean_object* v_j_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Programs_ResNet_cf(v_c_13_, v_m_14_, v_j_15_);
lean_dec(v_j_15_);
lean_dec(v_m_14_);
lean_dec(v_c_13_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_strmL___lam__0(lean_object* v_c_17_, lean_object* v_u_18_, lean_object* v_j_19_){
_start:
{
lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___f_22_; 
v___x_20_ = lp_TensorEngine_TensorEngine_Programs_ResNet_cf___redArg(v_c_17_, v_j_19_);
v___x_21_ = lean_apply_1(v_u_18_, v_j_19_);
v___f_22_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_22_, 0, v___x_20_);
lean_closure_set(v___f_22_, 1, v___x_21_);
return v___f_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_strmL___lam__0___boxed(lean_object* v_c_23_, lean_object* v_u_24_, lean_object* v_j_25_){
_start:
{
lean_object* v_res_26_; 
v_res_26_ = lp_TensorEngine_TensorEngine_Programs_ResNet_strmL___lam__0(v_c_23_, v_u_24_, v_j_25_);
lean_dec(v_c_23_);
return v_res_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_strmL_spec__0_spec__0(lean_object* v_s_28_){
_start:
{
lean_object* v___f_29_; lean_object* v___x_30_; lean_object* v___x_31_; 
v___f_29_ = ((lean_object*)(lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_strmL_spec__0_spec__0___closed__0));
v___x_30_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_31_ = l_List_foldrTR___redArg(v___f_29_, v___x_30_, v_s_28_);
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_strmL_spec__0___redArg(lean_object* v_s_32_, lean_object* v_f_33_){
_start:
{
lean_object* v___x_34_; lean_object* v___x_35_; 
v___x_34_ = lp_mathlib_Multiset_map___redArg(v_f_33_, v_s_32_);
v___x_35_ = lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_strmL_spec__0_spec__0(v___x_34_);
return v___x_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_strmL(lean_object* v_c_36_, lean_object* v_m_37_, lean_object* v_u_38_){
_start:
{
lean_object* v___f_39_; lean_object* v___x_40_; lean_object* v___x_41_; 
v___f_39_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_ResNet_strmL___lam__0___boxed), 3, 2);
lean_closure_set(v___f_39_, 0, v_c_36_);
lean_closure_set(v___f_39_, 1, v_u_38_);
v___x_40_ = l_List_finRange(v_m_37_);
v___x_41_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_strmL_spec__0___redArg(v___x_40_, v___f_39_);
return v___x_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_strmL_spec__0(lean_object* v_00_u03b9_42_, lean_object* v_s_43_, lean_object* v_f_44_){
_start:
{
lean_object* v___x_45_; 
v___x_45_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_strmL_spec__0___redArg(v_s_43_, v_f_44_);
return v___x_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_qvar___lam__0(lean_object* v_c_46_, lean_object* v_v_47_, lean_object* v_j_48_){
_start:
{
lean_object* v___x_49_; lean_object* v___x_50_; lean_object* v___x_51_; lean_object* v___x_52_; lean_object* v___f_53_; 
v___x_49_ = lp_TensorEngine_TensorEngine_Programs_ResNet_cf___redArg(v_c_46_, v_j_48_);
v___x_50_ = lean_unsigned_to_nat(2u);
v___x_51_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_50_, v___x_49_);
v___x_52_ = lean_apply_1(v_v_47_, v_j_48_);
v___f_53_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_53_, 0, v___x_51_);
lean_closure_set(v___f_53_, 1, v___x_52_);
return v___f_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_qvar___lam__0___boxed(lean_object* v_c_54_, lean_object* v_v_55_, lean_object* v_j_56_){
_start:
{
lean_object* v_res_57_; 
v_res_57_ = lp_TensorEngine_TensorEngine_Programs_ResNet_qvar___lam__0(v_c_54_, v_v_55_, v_j_56_);
lean_dec(v_c_54_);
return v_res_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_qvar(lean_object* v_c_58_, lean_object* v_m_59_, lean_object* v_v_60_){
_start:
{
lean_object* v___f_61_; lean_object* v___x_62_; lean_object* v___x_63_; 
v___f_61_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_ResNet_qvar___lam__0___boxed), 3, 2);
lean_closure_set(v___f_61_, 0, v_c_58_);
lean_closure_set(v___f_61_, 1, v_v_60_);
v___x_62_ = l_List_finRange(v_m_59_);
v___x_63_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_strmL_spec__0___redArg(v___x_62_, v___f_61_);
return v___x_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_qvarN(lean_object* v_c_64_, lean_object* v_m_65_, lean_object* v_v_66_){
_start:
{
lean_object* v___x_67_; 
v___x_67_ = lp_TensorEngine_TensorEngine_Programs_ResNet_qvar(v_c_64_, v_m_65_, v_v_66_);
return v___x_67_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Limits_Netsor(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Gauss(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Limits_Netsor(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
