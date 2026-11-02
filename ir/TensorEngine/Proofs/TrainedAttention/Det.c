// Lean compiler output
// Module: TensorEngine.Proofs.TrainedAttention.Det
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.Algebra.Order.Chebyshev public import TensorEngine.OpsReal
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
lean_object* lp_mathlib_Multiset_map___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_foldrTR___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* lp_mathlib_npowRec___at___00NNReal_instSemiring_spec__1(lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_hc___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_hc(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_hc___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headSq___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Rules_TrainedAttn_headSq_spec__0_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Rules_TrainedAttn_headSq_spec__0_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Rules_TrainedAttn_headSq_spec__0_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Rules_TrainedAttn_headSq_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Rules_TrainedAttn_headSq_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headSq___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headSq(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headSq___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Rules_TrainedAttn_headSq_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headDot___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headDot___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headDot(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headDot___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_hc___redArg(lean_object* v_D_1_, lean_object* v_h_2_, lean_object* v_o_3_){
_start:
{
lean_object* v___x_4_; lean_object* v_toFun_5_; lean_object* v___x_7_; uint8_t v_isShared_8_; uint8_t v_isSharedCheck_13_; 
v___x_4_ = lp_mathlib_finProdFinEquiv___redArg(v_D_1_);
v_toFun_5_ = lean_ctor_get(v___x_4_, 0);
v_isSharedCheck_13_ = !lean_is_exclusive(v___x_4_);
if (v_isSharedCheck_13_ == 0)
{
lean_object* v_unused_14_; 
v_unused_14_ = lean_ctor_get(v___x_4_, 1);
lean_dec(v_unused_14_);
v___x_7_ = v___x_4_;
v_isShared_8_ = v_isSharedCheck_13_;
goto v_resetjp_6_;
}
else
{
lean_inc(v_toFun_5_);
lean_dec(v___x_4_);
v___x_7_ = lean_box(0);
v_isShared_8_ = v_isSharedCheck_13_;
goto v_resetjp_6_;
}
v_resetjp_6_:
{
lean_object* v___x_10_; 
if (v_isShared_8_ == 0)
{
lean_ctor_set(v___x_7_, 1, v_o_3_);
lean_ctor_set(v___x_7_, 0, v_h_2_);
v___x_10_ = v___x_7_;
goto v_reusejp_9_;
}
else
{
lean_object* v_reuseFailAlloc_12_; 
v_reuseFailAlloc_12_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_12_, 0, v_h_2_);
lean_ctor_set(v_reuseFailAlloc_12_, 1, v_o_3_);
v___x_10_ = v_reuseFailAlloc_12_;
goto v_reusejp_9_;
}
v_reusejp_9_:
{
lean_object* v___x_11_; 
v___x_11_ = lean_apply_1(v_toFun_5_, v___x_10_);
return v___x_11_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_hc(lean_object* v_H_15_, lean_object* v_D_16_, lean_object* v_h_17_, lean_object* v_o_18_){
_start:
{
lean_object* v___x_19_; 
v___x_19_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_hc___redArg(v_D_16_, v_h_17_, v_o_18_);
return v___x_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_hc___boxed(lean_object* v_H_20_, lean_object* v_D_21_, lean_object* v_h_22_, lean_object* v_o_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_hc(v_H_20_, v_D_21_, v_h_22_, v_o_23_);
lean_dec(v_H_20_);
return v_res_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headSq___redArg___lam__0(lean_object* v_D_25_, lean_object* v_h_26_, lean_object* v_x_27_, lean_object* v_o_28_){
_start:
{
lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___x_32_; 
v___x_29_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_hc___redArg(v_D_25_, v_h_26_, v_o_28_);
v___x_30_ = lean_apply_1(v_x_27_, v___x_29_);
v___x_31_ = lean_unsigned_to_nat(2u);
v___x_32_ = lp_mathlib_npowRec___at___00NNReal_instSemiring_spec__1(v___x_31_, v___x_30_);
return v___x_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Rules_TrainedAttn_headSq_spec__0_spec__0(lean_object* v_s_34_){
_start:
{
lean_object* v___f_35_; lean_object* v___x_36_; lean_object* v___x_37_; 
v___f_35_ = ((lean_object*)(lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Rules_TrainedAttn_headSq_spec__0_spec__0___closed__0));
v___x_36_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_37_ = l_List_foldrTR___redArg(v___f_35_, v___x_36_, v_s_34_);
return v___x_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Rules_TrainedAttn_headSq_spec__0___redArg(lean_object* v_s_38_, lean_object* v_f_39_){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; 
v___x_40_ = lp_mathlib_Multiset_map___redArg(v_f_39_, v_s_38_);
v___x_41_ = lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Rules_TrainedAttn_headSq_spec__0_spec__0(v___x_40_);
return v___x_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headSq___redArg(lean_object* v_D_42_, lean_object* v_x_43_, lean_object* v_h_44_){
_start:
{
lean_object* v___f_45_; lean_object* v___x_46_; lean_object* v___x_47_; 
lean_inc(v_D_42_);
v___f_45_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headSq___redArg___lam__0), 4, 3);
lean_closure_set(v___f_45_, 0, v_D_42_);
lean_closure_set(v___f_45_, 1, v_h_44_);
lean_closure_set(v___f_45_, 2, v_x_43_);
v___x_46_ = l_List_finRange(v_D_42_);
v___x_47_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Rules_TrainedAttn_headSq_spec__0___redArg(v___x_46_, v___f_45_);
return v___x_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headSq(lean_object* v_H_48_, lean_object* v_D_49_, lean_object* v_x_50_, lean_object* v_h_51_){
_start:
{
lean_object* v___x_52_; 
v___x_52_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headSq___redArg(v_D_49_, v_x_50_, v_h_51_);
return v___x_52_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headSq___boxed(lean_object* v_H_53_, lean_object* v_D_54_, lean_object* v_x_55_, lean_object* v_h_56_){
_start:
{
lean_object* v_res_57_; 
v_res_57_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headSq(v_H_53_, v_D_54_, v_x_55_, v_h_56_);
lean_dec(v_H_53_);
return v_res_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Rules_TrainedAttn_headSq_spec__0(lean_object* v_00_u03b9_58_, lean_object* v_s_59_, lean_object* v_f_60_){
_start:
{
lean_object* v___x_61_; 
v___x_61_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Rules_TrainedAttn_headSq_spec__0___redArg(v_s_59_, v_f_60_);
return v___x_61_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headDot___redArg___lam__0(lean_object* v_D_62_, lean_object* v_h_63_, lean_object* v_x_64_, lean_object* v_y_65_, lean_object* v_o_66_){
_start:
{
lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; lean_object* v___f_70_; 
v___x_67_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_hc___redArg(v_D_62_, v_h_63_, v_o_66_);
lean_inc(v___x_67_);
v___x_68_ = lean_apply_1(v_x_64_, v___x_67_);
v___x_69_ = lean_apply_1(v_y_65_, v___x_67_);
v___f_70_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_70_, 0, v___x_68_);
lean_closure_set(v___f_70_, 1, v___x_69_);
return v___f_70_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headDot___redArg(lean_object* v_D_71_, lean_object* v_x_72_, lean_object* v_y_73_, lean_object* v_h_74_){
_start:
{
lean_object* v___f_75_; lean_object* v___x_76_; lean_object* v___x_77_; 
lean_inc(v_D_71_);
v___f_75_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headDot___redArg___lam__0), 5, 4);
lean_closure_set(v___f_75_, 0, v_D_71_);
lean_closure_set(v___f_75_, 1, v_h_74_);
lean_closure_set(v___f_75_, 2, v_x_72_);
lean_closure_set(v___f_75_, 3, v_y_73_);
v___x_76_ = l_List_finRange(v_D_71_);
v___x_77_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Rules_TrainedAttn_headSq_spec__0___redArg(v___x_76_, v___f_75_);
return v___x_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headDot(lean_object* v_H_78_, lean_object* v_D_79_, lean_object* v_x_80_, lean_object* v_y_81_, lean_object* v_h_82_){
_start:
{
lean_object* v___x_83_; 
v___x_83_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headDot___redArg(v_D_79_, v_x_80_, v_y_81_, v_h_82_);
return v___x_83_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headDot___boxed(lean_object* v_H_84_, lean_object* v_D_85_, lean_object* v_x_86_, lean_object* v_y_87_, lean_object* v_h_88_){
_start:
{
lean_object* v_res_89_; 
v_res_89_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headDot(v_H_84_, v_D_85_, v_x_86_, v_y_87_, v_h_88_);
lean_dec(v_H_84_);
return v_res_89_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_Order_Chebyshev(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_OpsReal(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_Det(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_Order_Chebyshev(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_OpsReal(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
