// Lean compiler output
// Module: TensorEngine.Proofs.AttentionHeads.Exec1
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import TensorEngine.Proofs.AttentionHeads.Order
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
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wi(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Finset_sigma___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Sigma_instFintype___redArg(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_disjSum___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Finset_map___redArg(lean_object*, lean_object*);
lean_object* l_List_lengthTR___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__7(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__7___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__2___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__3___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__4(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__12(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__12___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__6(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__5(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__5___boxed(lean_object*, lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___closed__0_value;
static lean_once_cell_t lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsMat___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsMat(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsMat___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsZ___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsZ(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsZ___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_Heads_wsO___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsO___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsO___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsO(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsO___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__0(lean_object* v_S_1_, lean_object* v_x_2_){
_start:
{
lean_object* v___x_3_; 
v___x_3_ = l_List_finRange(v_S_1_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__0___boxed(lean_object* v_S_4_, lean_object* v_x_5_){
_start:
{
lean_object* v_res_6_; 
v_res_6_ = lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__0(v_S_4_, v_x_5_);
lean_dec(v_x_5_);
return v_res_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__1(lean_object* v_S_7_, lean_object* v___f_8_, lean_object* v_x_9_){
_start:
{
lean_object* v___x_10_; lean_object* v___x_11_; 
v___x_10_ = l_List_finRange(v_S_7_);
v___x_11_ = lp_mathlib_Finset_sigma___redArg(v___x_10_, v___f_8_);
return v___x_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__1___boxed(lean_object* v_S_12_, lean_object* v___f_13_, lean_object* v_x_14_){
_start:
{
lean_object* v_res_15_; 
v_res_15_ = lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__1(v_S_12_, v___f_13_, v_x_14_);
lean_dec(v_x_14_);
return v_res_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__7(lean_object* v___x_16_, lean_object* v_i_17_){
_start:
{
lean_inc(v___x_16_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__7___boxed(lean_object* v___x_18_, lean_object* v_i_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__7(v___x_18_, v_i_19_);
lean_dec(v_i_19_);
lean_dec(v___x_18_);
return v_res_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__2(lean_object* v___f_21_, lean_object* v___x_22_, lean_object* v_i_23_){
_start:
{
lean_object* v___x_24_; 
v___x_24_ = lp_mathlib_Sigma_instFintype___redArg(v___f_21_, v___x_22_);
return v___x_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__2___boxed(lean_object* v___f_25_, lean_object* v___x_26_, lean_object* v_i_27_){
_start:
{
lean_object* v_res_28_; 
v_res_28_ = lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__2(v___f_25_, v___x_26_, v_i_27_);
lean_dec(v_i_27_);
return v_res_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__3(lean_object* v_T_29_, lean_object* v___f_30_, lean_object* v_i_31_){
_start:
{
lean_object* v___x_32_; lean_object* v___x_33_; lean_object* v___x_34_; lean_object* v___x_35_; 
v___x_32_ = lean_unsigned_to_nat(1u);
v___x_33_ = lean_nat_add(v_T_29_, v___x_32_);
v___x_34_ = l_List_finRange(v___x_33_);
v___x_35_ = lp_mathlib_Sigma_instFintype___redArg(v___f_30_, v___x_34_);
return v___x_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__3___boxed(lean_object* v_T_36_, lean_object* v___f_37_, lean_object* v_i_38_){
_start:
{
lean_object* v_res_39_; 
v_res_39_ = lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__3(v_T_36_, v___f_37_, v_i_38_);
lean_dec(v_i_38_);
lean_dec(v_T_36_);
return v_res_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__4(lean_object* v___f_40_, lean_object* v_x_41_){
_start:
{
lean_object* v___x_42_; 
v___x_42_ = lean_apply_1(v___f_40_, v_x_41_);
return v___x_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__12(lean_object* v_H_43_, lean_object* v___f_44_, lean_object* v_x_45_){
_start:
{
lean_object* v___x_46_; lean_object* v___x_47_; 
v___x_46_ = l_List_finRange(v_H_43_);
v___x_47_ = lp_mathlib_Finset_sigma___redArg(v___x_46_, v___f_44_);
return v___x_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__12___boxed(lean_object* v_H_48_, lean_object* v___f_49_, lean_object* v_x_50_){
_start:
{
lean_object* v_res_51_; 
v_res_51_ = lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__12(v_H_48_, v___f_49_, v_x_50_);
lean_dec(v_x_50_);
return v_res_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__6(lean_object* v___x_52_, lean_object* v___y_53_){
_start:
{
lean_object* v_toFun_54_; lean_object* v___x_55_; 
v_toFun_54_ = lean_ctor_get(v___x_52_, 0);
lean_inc(v_toFun_54_);
lean_dec_ref(v___x_52_);
v___x_55_ = lean_apply_1(v_toFun_54_, v___y_53_);
return v___x_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__5(lean_object* v___x_56_, lean_object* v___f_57_, lean_object* v_x_58_){
_start:
{
lean_object* v___x_59_; 
v___x_59_ = lp_mathlib_Finset_sigma___redArg(v___x_56_, v___f_57_);
return v___x_59_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__5___boxed(lean_object* v___x_60_, lean_object* v___f_61_, lean_object* v_x_62_){
_start:
{
lean_object* v_res_63_; 
v_res_63_ = lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__5(v___x_60_, v___f_61_, v_x_62_);
lean_dec(v_x_62_);
return v_res_63_;
}
}
static lean_object* _init_lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___closed__1(void){
_start:
{
lean_object* v___x_67_; lean_object* v___x_68_; 
v___x_67_ = lean_unsigned_to_nat(3u);
v___x_68_ = l_List_finRange(v___x_67_);
return v___x_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0(lean_object* v_H_69_, lean_object* v_S_70_, lean_object* v_d_71_, lean_object* v_T_72_){
_start:
{
lean_object* v___f_73_; lean_object* v___f_74_; lean_object* v___x_75_; lean_object* v___f_76_; lean_object* v___f_77_; lean_object* v___f_78_; lean_object* v___f_79_; lean_object* v___f_80_; lean_object* v___f_81_; lean_object* v___f_82_; lean_object* v___x_83_; lean_object* v___x_84_; lean_object* v___x_85_; lean_object* v___f_86_; lean_object* v___x_87_; lean_object* v___x_88_; lean_object* v___x_89_; lean_object* v___x_90_; lean_object* v___x_91_; lean_object* v___f_92_; lean_object* v___f_93_; lean_object* v___f_94_; lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___f_97_; lean_object* v___f_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; lean_object* v___x_106_; lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___x_112_; lean_object* v___x_113_; lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; 
lean_inc_n(v_S_70_, 3);
v___f_73_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__0___boxed), 2, 1);
lean_closure_set(v___f_73_, 0, v_S_70_);
lean_inc_ref_n(v___f_73_, 2);
v___f_74_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__1___boxed), 3, 2);
lean_closure_set(v___f_74_, 0, v_S_70_);
lean_closure_set(v___f_74_, 1, v___f_73_);
v___x_75_ = l_List_finRange(v_S_70_);
lean_inc(v___x_75_);
v___f_76_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__7___boxed), 2, 1);
lean_closure_set(v___f_76_, 0, v___x_75_);
lean_inc_ref(v___f_76_);
v___f_77_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__2___boxed), 3, 2);
lean_closure_set(v___f_77_, 0, v___f_76_);
lean_closure_set(v___f_77_, 1, v___x_75_);
lean_inc_n(v_T_72_, 2);
v___f_78_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__3___boxed), 3, 2);
lean_closure_set(v___f_78_, 0, v_T_72_);
lean_closure_set(v___f_78_, 1, v___f_77_);
v___f_79_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__4), 2, 1);
lean_closure_set(v___f_79_, 0, v___f_78_);
v___f_80_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__3___boxed), 3, 2);
lean_closure_set(v___f_80_, 0, v_T_72_);
lean_closure_set(v___f_80_, 1, v___f_76_);
v___f_81_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__4), 2, 1);
lean_closure_set(v___f_81_, 0, v___f_80_);
lean_inc_ref(v___f_81_);
lean_inc(v_H_69_);
v___f_82_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__12___boxed), 3, 2);
lean_closure_set(v___f_82_, 0, v_H_69_);
lean_closure_set(v___f_82_, 1, v___f_81_);
v___x_83_ = lean_unsigned_to_nat(1u);
v___x_84_ = lean_nat_add(v_T_72_, v___x_83_);
v___x_85_ = lp_TensorEngine_TensorEngine_Programs_Heads_Tag_proxyTypeEquiv(v_H_69_, v_S_70_, v_d_71_, v_T_72_);
lean_dec(v_T_72_);
lean_dec(v_S_70_);
v___f_86_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__6), 2, 1);
lean_closure_set(v___f_86_, 0, v___x_85_);
v___x_87_ = l_List_finRange(v_d_71_);
v___x_88_ = ((lean_object*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___closed__0));
v___x_89_ = lean_obj_once(&lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___closed__1, &lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___closed__1_once, _init_lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___closed__1);
v___x_90_ = lp_mathlib_Finset_sigma___redArg(v___x_89_, v___f_82_);
v___x_91_ = l_List_finRange(v___x_84_);
lean_inc_n(v___x_91_, 4);
v___f_92_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__5___boxed), 3, 2);
lean_closure_set(v___f_92_, 0, v___x_91_);
lean_closure_set(v___f_92_, 1, v___f_74_);
lean_inc_ref(v___f_79_);
v___f_93_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__5___boxed), 3, 2);
lean_closure_set(v___f_93_, 0, v___x_91_);
lean_closure_set(v___f_93_, 1, v___f_79_);
v___f_94_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__5___boxed), 3, 2);
lean_closure_set(v___f_94_, 0, v___x_91_);
lean_closure_set(v___f_94_, 1, v___f_73_);
v___x_95_ = lp_mathlib_Finset_sigma___redArg(v___x_91_, v___f_79_);
v___x_96_ = l_List_finRange(v_H_69_);
lean_inc_ref(v___f_93_);
lean_inc_n(v___x_96_, 4);
v___f_97_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__5___boxed), 3, 2);
lean_closure_set(v___f_97_, 0, v___x_96_);
lean_closure_set(v___f_97_, 1, v___f_93_);
v___f_98_ = lean_alloc_closure((void*)(lp_TensorEngine_Fintype_card___at___00TensorEngine_Programs_Heads_wsMat_spec__0___lam__5___boxed), 3, 2);
lean_closure_set(v___f_98_, 0, v___x_96_);
lean_closure_set(v___f_98_, 1, v___f_81_);
v___x_99_ = lp_mathlib_Finset_sigma___redArg(v___x_96_, v___f_92_);
v___x_100_ = lp_mathlib_Finset_sigma___redArg(v___x_96_, v___f_93_);
v___x_101_ = lp_mathlib_Finset_sigma___redArg(v___x_96_, v___f_94_);
v___x_102_ = lp_mathlib_Finset_sigma___redArg(v___x_91_, v___f_73_);
v___x_103_ = lp_mathlib_Finset_sigma___redArg(v___x_89_, v___f_98_);
v___x_104_ = lp_mathlib_Finset_sigma___redArg(v___x_89_, v___f_97_);
v___x_105_ = lp_mathlib_Multiset_disjSum___redArg(v___x_103_, v___x_104_);
lean_inc(v___x_99_);
v___x_106_ = lp_mathlib_Multiset_disjSum___redArg(v___x_99_, v___x_105_);
lean_inc(v___x_101_);
v___x_107_ = lp_mathlib_Multiset_disjSum___redArg(v___x_101_, v___x_106_);
lean_inc(v___x_95_);
v___x_108_ = lp_mathlib_Multiset_disjSum___redArg(v___x_95_, v___x_107_);
v___x_109_ = lp_mathlib_Multiset_disjSum___redArg(v___x_102_, v___x_108_);
v___x_110_ = lp_mathlib_Multiset_disjSum___redArg(v___x_101_, v___x_109_);
v___x_111_ = lp_mathlib_Multiset_disjSum___redArg(v___x_100_, v___x_110_);
v___x_112_ = lp_mathlib_Multiset_disjSum___redArg(v___x_99_, v___x_111_);
v___x_113_ = lp_mathlib_Multiset_disjSum___redArg(v___x_95_, v___x_112_);
v___x_114_ = lp_mathlib_Multiset_disjSum___redArg(v___x_90_, v___x_113_);
v___x_115_ = lp_mathlib_Multiset_disjSum___redArg(v___x_88_, v___x_114_);
v___x_116_ = lp_mathlib_Multiset_disjSum___redArg(v___x_87_, v___x_115_);
v___x_117_ = lp_mathlib_Finset_map___redArg(v___f_86_, v___x_116_);
v___x_118_ = l_List_lengthTR___redArg(v___x_117_);
lean_dec(v___x_117_);
return v___x_118_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsMat___redArg(lean_object* v_Ws_119_, lean_object* v_w_120_, lean_object* v_a_121_, lean_object* v_a_122_){
_start:
{
lean_object* v___x_123_; 
v___x_123_ = lp_TensorEngine_TensorEngine_Programs_blk___redArg(v_Ws_119_, v_w_120_, v_a_121_, v_a_122_);
return v___x_123_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsMat(lean_object* v_H_124_, lean_object* v_S_125_, lean_object* v_d_126_, lean_object* v_T_127_, lean_object* v_n_128_, lean_object* v_Ws_129_, lean_object* v_w_130_, lean_object* v_a_131_, lean_object* v_a_132_){
_start:
{
lean_object* v___x_133_; 
v___x_133_ = lp_TensorEngine_TensorEngine_Programs_blk___redArg(v_Ws_129_, v_w_130_, v_a_131_, v_a_132_);
return v___x_133_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsMat___boxed(lean_object* v_H_134_, lean_object* v_S_135_, lean_object* v_d_136_, lean_object* v_T_137_, lean_object* v_n_138_, lean_object* v_Ws_139_, lean_object* v_w_140_, lean_object* v_a_141_, lean_object* v_a_142_){
_start:
{
lean_object* v_res_143_; 
v_res_143_ = lp_TensorEngine_TensorEngine_Programs_Heads_wsMat(v_H_134_, v_S_135_, v_d_136_, v_T_137_, v_n_138_, v_Ws_139_, v_w_140_, v_a_141_, v_a_142_);
lean_dec(v_n_138_);
lean_dec(v_T_137_);
lean_dec(v_d_136_);
lean_dec(v_S_135_);
lean_dec(v_H_134_);
return v_res_143_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsZ___redArg(lean_object* v_H_144_, lean_object* v_Ws_145_, lean_object* v_k_146_, lean_object* v_hd_147_, lean_object* v_a_148_, lean_object* v_a_149_){
_start:
{
lean_object* v___x_150_; lean_object* v___x_151_; 
v___x_150_ = lp_TensorEngine_TensorEngine_Programs_Heads_wi(v_H_144_, v_k_146_, v_hd_147_);
v___x_151_ = lp_TensorEngine_TensorEngine_Programs_blk___redArg(v_Ws_145_, v___x_150_, v_a_148_, v_a_149_);
return v___x_151_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsZ(lean_object* v_H_152_, lean_object* v_S_153_, lean_object* v_d_154_, lean_object* v_T_155_, lean_object* v_n_156_, lean_object* v_Ws_157_, lean_object* v_k_158_, lean_object* v_hd_159_, lean_object* v_a_160_, lean_object* v_a_161_){
_start:
{
lean_object* v___x_162_; 
v___x_162_ = lp_TensorEngine_TensorEngine_Programs_Heads_wsZ___redArg(v_H_152_, v_Ws_157_, v_k_158_, v_hd_159_, v_a_160_, v_a_161_);
return v___x_162_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsZ___boxed(lean_object* v_H_163_, lean_object* v_S_164_, lean_object* v_d_165_, lean_object* v_T_166_, lean_object* v_n_167_, lean_object* v_Ws_168_, lean_object* v_k_169_, lean_object* v_hd_170_, lean_object* v_a_171_, lean_object* v_a_172_){
_start:
{
lean_object* v_res_173_; 
v_res_173_ = lp_TensorEngine_TensorEngine_Programs_Heads_wsZ(v_H_163_, v_S_164_, v_d_165_, v_T_166_, v_n_167_, v_Ws_168_, v_k_169_, v_hd_170_, v_a_171_, v_a_172_);
lean_dec(v_n_167_);
lean_dec(v_T_166_);
lean_dec(v_d_165_);
lean_dec(v_S_164_);
return v_res_173_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_Heads_wsO___redArg___closed__0(void){
_start:
{
lean_object* v___x_174_; lean_object* v___x_175_; lean_object* v___x_176_; 
v___x_174_ = lean_unsigned_to_nat(4u);
v___x_175_ = lean_unsigned_to_nat(3u);
v___x_176_ = lean_nat_mod(v___x_175_, v___x_174_);
return v___x_176_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsO___redArg(lean_object* v_H_177_, lean_object* v_Ws_178_, lean_object* v_hd_179_, lean_object* v_a_180_, lean_object* v_a_181_){
_start:
{
lean_object* v___x_182_; lean_object* v___x_183_; lean_object* v___x_184_; 
v___x_182_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_Heads_wsO___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_Heads_wsO___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_Heads_wsO___redArg___closed__0);
v___x_183_ = lp_TensorEngine_TensorEngine_Programs_Heads_wi(v_H_177_, v___x_182_, v_hd_179_);
v___x_184_ = lp_TensorEngine_TensorEngine_Programs_blk___redArg(v_Ws_178_, v___x_183_, v_a_180_, v_a_181_);
return v___x_184_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsO(lean_object* v_H_185_, lean_object* v_S_186_, lean_object* v_d_187_, lean_object* v_T_188_, lean_object* v_n_189_, lean_object* v_Ws_190_, lean_object* v_hd_191_, lean_object* v_a_192_, lean_object* v_a_193_){
_start:
{
lean_object* v___x_194_; 
v___x_194_ = lp_TensorEngine_TensorEngine_Programs_Heads_wsO___redArg(v_H_185_, v_Ws_190_, v_hd_191_, v_a_192_, v_a_193_);
return v___x_194_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_wsO___boxed(lean_object* v_H_195_, lean_object* v_S_196_, lean_object* v_d_197_, lean_object* v_T_198_, lean_object* v_n_199_, lean_object* v_Ws_200_, lean_object* v_hd_201_, lean_object* v_a_202_, lean_object* v_a_203_){
_start:
{
lean_object* v_res_204_; 
v_res_204_ = lp_TensorEngine_TensorEngine_Programs_Heads_wsO(v_H_195_, v_S_196_, v_d_197_, v_T_198_, v_n_199_, v_Ws_200_, v_hd_201_, v_a_202_, v_a_203_);
lean_dec(v_n_199_);
lean_dec(v_T_198_);
lean_dec(v_d_197_);
lean_dec(v_S_196_);
return v_res_204_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Order(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Exec1(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Order(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
