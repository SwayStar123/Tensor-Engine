// Lean compiler output
// Module: TensorEngine.Proofs.AttentionLimit.Exec1
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import TensorEngine.Proofs.AttentionLimit.FormsOrder2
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
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Finset_sigma___redArg(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_blk___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_disjSum___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Finset_map___redArg(lean_object*, lean_object*);
lean_object* l_List_lengthTR___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__2___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__3___boxed(lean_object*, lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_wsMat___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_wsMat(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_wsMat___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__0(lean_object* v_S_1_, lean_object* v_x_2_){
_start:
{
lean_object* v___x_3_; 
v___x_3_ = l_List_finRange(v_S_1_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__0___boxed(lean_object* v_S_4_, lean_object* v_x_5_){
_start:
{
lean_object* v_res_6_; 
v_res_6_ = lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__0(v_S_4_, v_x_5_);
lean_dec(v_x_5_);
return v_res_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__1(lean_object* v___x_7_, lean_object* v___y_8_){
_start:
{
lean_object* v_toFun_9_; lean_object* v___x_10_; 
v_toFun_9_ = lean_ctor_get(v___x_7_, 0);
lean_inc(v_toFun_9_);
lean_dec_ref(v___x_7_);
v___x_10_ = lean_apply_1(v_toFun_9_, v___y_8_);
return v___x_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__2(lean_object* v___x_11_, lean_object* v_x_12_){
_start:
{
lean_inc(v___x_11_);
return v___x_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__2___boxed(lean_object* v___x_13_, lean_object* v_x_14_){
_start:
{
lean_object* v_res_15_; 
v_res_15_ = lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__2(v___x_13_, v_x_14_);
lean_dec(v_x_14_);
lean_dec(v___x_13_);
return v_res_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__3(lean_object* v___x_16_, lean_object* v___f_17_, lean_object* v_x_18_){
_start:
{
lean_object* v___x_19_; 
v___x_19_ = lp_mathlib_Finset_sigma___redArg(v___x_16_, v___f_17_);
return v___x_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__3___boxed(lean_object* v___x_20_, lean_object* v___f_21_, lean_object* v_x_22_){
_start:
{
lean_object* v_res_23_; 
v_res_23_ = lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__3(v___x_20_, v___f_21_, v_x_22_);
lean_dec(v_x_22_);
return v_res_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0(lean_object* v_S_27_, lean_object* v_d_28_, lean_object* v_T_29_){
_start:
{
lean_object* v___f_30_; lean_object* v___x_31_; lean_object* v___x_32_; lean_object* v___x_33_; lean_object* v___f_34_; lean_object* v___x_35_; lean_object* v___x_36_; lean_object* v___x_37_; lean_object* v___f_38_; lean_object* v___f_39_; lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___f_42_; lean_object* v___x_43_; lean_object* v___x_44_; lean_object* v___x_45_; lean_object* v___x_46_; lean_object* v___x_47_; lean_object* v___x_48_; lean_object* v___x_49_; lean_object* v___x_50_; lean_object* v___x_51_; lean_object* v___x_52_; lean_object* v___x_53_; lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; 
lean_inc(v_S_27_);
v___f_30_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__0___boxed), 2, 1);
lean_closure_set(v___f_30_, 0, v_S_27_);
v___x_31_ = lean_unsigned_to_nat(1u);
v___x_32_ = lean_nat_add(v_T_29_, v___x_31_);
v___x_33_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Tag_proxyTypeEquiv(v_S_27_, v_d_28_, v_T_29_);
v___f_34_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__1), 2, 1);
lean_closure_set(v___f_34_, 0, v___x_33_);
v___x_35_ = l_List_finRange(v_d_28_);
v___x_36_ = ((lean_object*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___closed__0));
v___x_37_ = l_List_finRange(v_S_27_);
lean_inc_n(v___x_37_, 5);
v___f_38_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__2___boxed), 2, 1);
lean_closure_set(v___f_38_, 0, v___x_37_);
lean_inc_ref(v___f_38_);
v___f_39_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__3___boxed), 3, 2);
lean_closure_set(v___f_39_, 0, v___x_37_);
lean_closure_set(v___f_39_, 1, v___f_38_);
v___x_40_ = lp_mathlib_Finset_sigma___redArg(v___x_37_, v___f_30_);
v___x_41_ = l_List_finRange(v___x_32_);
lean_inc_ref(v___f_39_);
lean_inc_n(v___x_41_, 3);
v___f_42_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___lam__3___boxed), 3, 2);
lean_closure_set(v___f_42_, 0, v___x_41_);
lean_closure_set(v___f_42_, 1, v___f_39_);
v___x_43_ = lp_mathlib_Finset_sigma___redArg(v___x_41_, v___f_39_);
v___x_44_ = lp_mathlib_Finset_sigma___redArg(v___x_41_, v___f_42_);
v___x_45_ = lp_mathlib_Finset_sigma___redArg(v___x_41_, v___f_38_);
lean_inc(v___x_43_);
lean_inc_n(v___x_45_, 2);
v___x_46_ = lp_mathlib_Multiset_disjSum___redArg(v___x_45_, v___x_43_);
lean_inc(v___x_44_);
v___x_47_ = lp_mathlib_Multiset_disjSum___redArg(v___x_44_, v___x_46_);
v___x_48_ = lp_mathlib_Multiset_disjSum___redArg(v___x_45_, v___x_47_);
v___x_49_ = lp_mathlib_Multiset_disjSum___redArg(v___x_45_, v___x_48_);
v___x_50_ = lp_mathlib_Multiset_disjSum___redArg(v___x_44_, v___x_49_);
v___x_51_ = lp_mathlib_Multiset_disjSum___redArg(v___x_43_, v___x_50_);
v___x_52_ = lp_mathlib_Multiset_disjSum___redArg(v___x_37_, v___x_51_);
v___x_53_ = lp_mathlib_Multiset_disjSum___redArg(v___x_37_, v___x_52_);
v___x_54_ = lp_mathlib_Multiset_disjSum___redArg(v___x_37_, v___x_53_);
v___x_55_ = lp_mathlib_Multiset_disjSum___redArg(v___x_40_, v___x_54_);
v___x_56_ = lp_mathlib_Multiset_disjSum___redArg(v___x_36_, v___x_55_);
v___x_57_ = lp_mathlib_Multiset_disjSum___redArg(v___x_35_, v___x_56_);
v___x_58_ = lp_mathlib_Finset_map___redArg(v___f_34_, v___x_57_);
v___x_59_ = l_List_lengthTR___redArg(v___x_58_);
lean_dec(v___x_58_);
return v___x_59_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0___boxed(lean_object* v_S_60_, lean_object* v_d_61_, lean_object* v_T_62_){
_start:
{
lean_object* v_res_63_; 
v_res_63_ = lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_AttnNet_wsMat_spec__0(v_S_60_, v_d_61_, v_T_62_);
lean_dec(v_T_62_);
return v_res_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_wsMat___redArg(lean_object* v_Ws_64_, lean_object* v_w_65_, lean_object* v_a_66_, lean_object* v_a_67_){
_start:
{
lean_object* v___x_68_; 
v___x_68_ = lp_TensorEngine_TensorEngine_Programs_blk___redArg(v_Ws_64_, v_w_65_, v_a_66_, v_a_67_);
return v___x_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_wsMat(lean_object* v_S_69_, lean_object* v_d_70_, lean_object* v_T_71_, lean_object* v_n_72_, lean_object* v_Ws_73_, lean_object* v_w_74_, lean_object* v_a_75_, lean_object* v_a_76_){
_start:
{
lean_object* v___x_77_; 
v___x_77_ = lp_TensorEngine_TensorEngine_Programs_blk___redArg(v_Ws_73_, v_w_74_, v_a_75_, v_a_76_);
return v___x_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_wsMat___boxed(lean_object* v_S_78_, lean_object* v_d_79_, lean_object* v_T_80_, lean_object* v_n_81_, lean_object* v_Ws_82_, lean_object* v_w_83_, lean_object* v_a_84_, lean_object* v_a_85_){
_start:
{
lean_object* v_res_86_; 
v_res_86_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_wsMat(v_S_78_, v_d_79_, v_T_80_, v_n_81_, v_Ws_82_, v_w_83_, v_a_84_, v_a_85_);
lean_dec(v_n_81_);
lean_dec(v_T_80_);
lean_dec(v_d_79_);
lean_dec(v_S_78_);
return v_res_86_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_FormsOrder2(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Exec1(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_FormsOrder2(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
