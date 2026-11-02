// Lean compiler output
// Module: TensorEngine.Proofs.ResidualLimit.GradTail
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Calculus.Deriv.Comp public import Mathlib.Analysis.Calculus.FDeriv.Mul public import Mathlib.Analysis.InnerProductSpace.Basic public import Mathlib.Topology.Algebra.Module.ModuleTopology public import TensorEngine.OpsReal public import TensorEngine.Proofs.ResidualLimit.Net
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
lean_object* lp_mathlib_Multiset_map___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_foldrTR___redArg(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_LinearMap_proj___at___00ContinuousLinearMap_proj___at___00TensorEngine_Programs_ResNet_dotL_spec__0_spec__0___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_LinearMap_proj___at___00ContinuousLinearMap_proj___at___00TensorEngine_Programs_ResNet_dotL_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_ContinuousLinearMap_proj___at___00TensorEngine_Programs_ResNet_dotL_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_dotL___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___lam__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___lam__1___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___lam__0(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___lam__0, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___closed__0 = (const lean_object*)&lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___closed__0_value;
static const lean_closure_object lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___lam__1___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___closed__1 = (const lean_object*)&lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_dotL(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_GradTail_0__TensorEngine_Programs_ResNet_tailF_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_GradTail_0__TensorEngine_Programs_ResNet_tailF_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_GradTail_0__TensorEngine_Programs_ResNet_tailF_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_GradTail_0__TensorEngine_Programs_ResNet_tailF_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_LinearMap_proj___at___00ContinuousLinearMap_proj___at___00TensorEngine_Programs_ResNet_dotL_spec__0_spec__0___lam__0(lean_object* v_i_1_, lean_object* v___y_2_){
_start:
{
lean_object* v___x_3_; 
v___x_3_ = lean_apply_1(v___y_2_, v_i_1_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_LinearMap_proj___at___00ContinuousLinearMap_proj___at___00TensorEngine_Programs_ResNet_dotL_spec__0_spec__0(lean_object* v_i_4_){
_start:
{
lean_object* v___f_5_; 
v___f_5_ = lean_alloc_closure((void*)(lp_TensorEngine_LinearMap_proj___at___00ContinuousLinearMap_proj___at___00TensorEngine_Programs_ResNet_dotL_spec__0_spec__0___lam__0), 2, 1);
lean_closure_set(v___f_5_, 0, v_i_4_);
return v___f_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_ContinuousLinearMap_proj___at___00TensorEngine_Programs_ResNet_dotL_spec__0(lean_object* v_i_6_){
_start:
{
lean_object* v___f_7_; 
v___f_7_ = lean_alloc_closure((void*)(lp_TensorEngine_LinearMap_proj___at___00ContinuousLinearMap_proj___at___00TensorEngine_Programs_ResNet_dotL_spec__0_spec__0___lam__0), 2, 1);
lean_closure_set(v___f_7_, 0, v_i_6_);
return v___f_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_dotL___lam__0(lean_object* v_g_8_, lean_object* v_i_9_, lean_object* v___y_10_){
_start:
{
lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___f_13_; 
lean_inc(v_i_9_);
v___x_11_ = lean_apply_1(v_g_8_, v_i_9_);
v___x_12_ = lean_apply_1(v___y_10_, v_i_9_);
v___f_13_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_13_, 0, v___x_11_);
lean_closure_set(v___f_13_, 1, v___x_12_);
return v___f_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___lam__1(lean_object* v_x_14_){
_start:
{
lean_object* v___x_15_; 
v___x_15_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___lam__1___boxed(lean_object* v_x_16_){
_start:
{
lean_object* v_res_17_; 
v_res_17_ = lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___lam__1(v_x_16_);
lean_dec(v_x_16_);
return v_res_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___lam__0(lean_object* v_x1_18_, lean_object* v_x2_19_, lean_object* v___y_20_){
_start:
{
lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___f_23_; 
lean_inc(v___y_20_);
v___x_21_ = lean_apply_1(v_x1_18_, v___y_20_);
v___x_22_ = lean_apply_1(v_x2_19_, v___y_20_);
v___f_23_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_23_, 0, v___x_21_);
lean_closure_set(v___f_23_, 1, v___x_22_);
return v___f_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2(lean_object* v_s_26_){
_start:
{
lean_object* v___f_27_; lean_object* v___f_28_; lean_object* v___x_29_; 
v___f_27_ = ((lean_object*)(lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___closed__0));
v___f_28_ = ((lean_object*)(lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2___closed__1));
v___x_29_ = l_List_foldrTR___redArg(v___f_27_, v___f_28_, v_s_26_);
return v___x_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1___redArg(lean_object* v_s_30_, lean_object* v_f_31_){
_start:
{
lean_object* v___x_32_; lean_object* v___x_33_; 
v___x_32_ = lp_mathlib_Multiset_map___redArg(v_f_31_, v_s_30_);
v___x_33_ = lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1_spec__2(v___x_32_);
return v___x_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_dotL(lean_object* v_n_34_, lean_object* v_g_35_){
_start:
{
lean_object* v___f_36_; lean_object* v___x_37_; lean_object* v___x_38_; 
v___f_36_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_ResNet_dotL___lam__0), 3, 1);
lean_closure_set(v___f_36_, 0, v_g_35_);
v___x_37_ = l_List_finRange(v_n_34_);
v___x_38_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1___redArg(v___x_37_, v___f_36_);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1(lean_object* v_00_u03b9_39_, lean_object* v_s_40_, lean_object* v_f_41_){
_start:
{
lean_object* v___x_42_; 
v___x_42_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_dotL_spec__1___redArg(v_s_40_, v_f_41_);
return v___x_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_GradTail_0__TensorEngine_Programs_ResNet_tailF_match__1_splitter___redArg(lean_object* v_x_43_, lean_object* v_h__1_44_, lean_object* v_h__2_45_){
_start:
{
lean_object* v_zero_46_; uint8_t v_isZero_47_; 
v_zero_46_ = lean_unsigned_to_nat(0u);
v_isZero_47_ = lean_nat_dec_eq(v_x_43_, v_zero_46_);
if (v_isZero_47_ == 1)
{
lean_object* v___x_48_; lean_object* v___x_49_; 
lean_dec(v_h__2_45_);
v___x_48_ = lean_box(0);
v___x_49_ = lean_apply_1(v_h__1_44_, v___x_48_);
return v___x_49_;
}
else
{
lean_object* v_one_50_; lean_object* v_n_51_; lean_object* v___x_52_; 
lean_dec(v_h__1_44_);
v_one_50_ = lean_unsigned_to_nat(1u);
v_n_51_ = lean_nat_sub(v_x_43_, v_one_50_);
v___x_52_ = lean_apply_1(v_h__2_45_, v_n_51_);
return v___x_52_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_GradTail_0__TensorEngine_Programs_ResNet_tailF_match__1_splitter___redArg___boxed(lean_object* v_x_53_, lean_object* v_h__1_54_, lean_object* v_h__2_55_){
_start:
{
lean_object* v_res_56_; 
v_res_56_ = lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_GradTail_0__TensorEngine_Programs_ResNet_tailF_match__1_splitter___redArg(v_x_53_, v_h__1_54_, v_h__2_55_);
lean_dec(v_x_53_);
return v_res_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_GradTail_0__TensorEngine_Programs_ResNet_tailF_match__1_splitter(lean_object* v_motive_57_, lean_object* v_x_58_, lean_object* v_h__1_59_, lean_object* v_h__2_60_){
_start:
{
lean_object* v_zero_61_; uint8_t v_isZero_62_; 
v_zero_61_ = lean_unsigned_to_nat(0u);
v_isZero_62_ = lean_nat_dec_eq(v_x_58_, v_zero_61_);
if (v_isZero_62_ == 1)
{
lean_object* v___x_63_; lean_object* v___x_64_; 
lean_dec(v_h__2_60_);
v___x_63_ = lean_box(0);
v___x_64_ = lean_apply_1(v_h__1_59_, v___x_63_);
return v___x_64_;
}
else
{
lean_object* v_one_65_; lean_object* v_n_66_; lean_object* v___x_67_; 
lean_dec(v_h__1_59_);
v_one_65_ = lean_unsigned_to_nat(1u);
v_n_66_ = lean_nat_sub(v_x_58_, v_one_65_);
v___x_67_ = lean_apply_1(v_h__2_60_, v_n_66_);
return v___x_67_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_GradTail_0__TensorEngine_Programs_ResNet_tailF_match__1_splitter___boxed(lean_object* v_motive_68_, lean_object* v_x_69_, lean_object* v_h__1_70_, lean_object* v_h__2_71_){
_start:
{
lean_object* v_res_72_; 
v_res_72_ = lp_TensorEngine___private_TensorEngine_Proofs_ResidualLimit_GradTail_0__TensorEngine_Programs_ResNet_tailF_match__1_splitter(v_motive_68_, v_x_69_, v_h__1_70_, v_h__2_71_);
lean_dec(v_x_69_);
return v_res_72_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Calculus_Deriv_Comp(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Calculus_FDeriv_Mul(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_InnerProductSpace_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Topology_Algebra_Module_ModuleTopology(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_OpsReal(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Net(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_GradTail(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_Calculus_Deriv_Comp(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Analysis_Calculus_FDeriv_Mul(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Analysis_InnerProductSpace_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Topology_Algebra_Module_ModuleTopology(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_OpsReal(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Net(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
