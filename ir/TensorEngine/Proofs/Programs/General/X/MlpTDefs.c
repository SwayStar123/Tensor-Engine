// Lean compiler output
// Module: TensorEngine.Proofs.Programs.General.X.MlpTDefs
// Imports: public import Init public meta import Init public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Programs.General.X.MlpDefs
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
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lean_nat_div(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_TensorEngine_TensorEngine_Programs_eg___boxed(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_bsz(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_bsz___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_fIdx(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_fIdx___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_outIdx(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_outIdx___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_pIdx(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_pIdx___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_qIdx(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_qIdx___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_bIdx(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_bIdx___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tK(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tK___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_h1F___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_h1F(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_h1F___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_h1F___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTDefs_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTDefs_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTDefs_0__TensorEngine_Programs_GenX_h1F_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTDefs_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_h2F___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_h2F___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_h2F(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_h2F___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_vF(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_d2F(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_stepOf(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_stepOf___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_posOf(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_posOf___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_GenX_instDecidableIsW(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_instDecidableIsW___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tMat(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tMat___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_GenX_tTr(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tTr___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tPhi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tPsi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_bsz(lean_object* v_T_1_){
_start:
{
lean_object* v___x_2_; lean_object* v___x_3_; lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_2_ = lean_unsigned_to_nat(2u);
v___x_3_ = lean_nat_mul(v___x_2_, v_T_1_);
v___x_4_ = lean_unsigned_to_nat(3u);
v___x_5_ = lean_nat_add(v___x_3_, v___x_4_);
lean_dec(v___x_3_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_bsz___boxed(lean_object* v_T_6_){
_start:
{
lean_object* v_res_7_; 
v_res_7_ = lp_TensorEngine_TensorEngine_Programs_GenX_bsz(v_T_6_);
lean_dec(v_T_6_);
return v_res_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_fIdx(lean_object* v_T_8_, lean_object* v_t_9_){
_start:
{
lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; lean_object* v___x_14_; 
v___x_10_ = lean_unsigned_to_nat(2u);
v___x_11_ = lp_TensorEngine_TensorEngine_Programs_GenX_bsz(v_T_8_);
v___x_12_ = lean_nat_mul(v___x_11_, v_t_9_);
lean_dec(v___x_11_);
v___x_13_ = lean_nat_add(v_T_8_, v___x_12_);
lean_dec(v___x_12_);
v___x_14_ = lean_nat_add(v___x_10_, v___x_13_);
lean_dec(v___x_13_);
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_fIdx___boxed(lean_object* v_T_15_, lean_object* v_t_16_){
_start:
{
lean_object* v_res_17_; 
v_res_17_ = lp_TensorEngine_TensorEngine_Programs_GenX_fIdx(v_T_15_, v_t_16_);
lean_dec(v_t_16_);
lean_dec(v_T_15_);
return v_res_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_outIdx(lean_object* v_T_18_, lean_object* v_t_19_){
_start:
{
lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; lean_object* v___x_26_; 
v___x_20_ = lean_unsigned_to_nat(2u);
v___x_21_ = lean_unsigned_to_nat(1u);
v___x_22_ = lean_nat_add(v_T_18_, v___x_21_);
v___x_23_ = lp_TensorEngine_TensorEngine_Programs_GenX_bsz(v_T_18_);
v___x_24_ = lean_nat_mul(v___x_23_, v_t_19_);
lean_dec(v___x_23_);
v___x_25_ = lean_nat_add(v___x_22_, v___x_24_);
lean_dec(v___x_24_);
lean_dec(v___x_22_);
v___x_26_ = lean_nat_add(v___x_20_, v___x_25_);
lean_dec(v___x_25_);
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_outIdx___boxed(lean_object* v_T_27_, lean_object* v_t_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine_TensorEngine_Programs_GenX_outIdx(v_T_27_, v_t_28_);
lean_dec(v_t_28_);
lean_dec(v_T_27_);
return v_res_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_pIdx(lean_object* v_T_30_, lean_object* v_r_31_, lean_object* v_t_32_){
_start:
{
lean_object* v___x_33_; lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; lean_object* v___x_37_; 
v___x_33_ = lean_unsigned_to_nat(2u);
v___x_34_ = lp_TensorEngine_TensorEngine_Programs_GenX_bsz(v_T_30_);
v___x_35_ = lean_nat_mul(v___x_34_, v_t_32_);
lean_dec(v___x_34_);
v___x_36_ = lean_nat_add(v_r_31_, v___x_35_);
lean_dec(v___x_35_);
v___x_37_ = lean_nat_add(v___x_33_, v___x_36_);
lean_dec(v___x_36_);
return v___x_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_pIdx___boxed(lean_object* v_T_38_, lean_object* v_r_39_, lean_object* v_t_40_){
_start:
{
lean_object* v_res_41_; 
v_res_41_ = lp_TensorEngine_TensorEngine_Programs_GenX_pIdx(v_T_38_, v_r_39_, v_t_40_);
lean_dec(v_t_40_);
lean_dec(v_r_39_);
lean_dec(v_T_38_);
return v_res_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_qIdx(lean_object* v_T_42_, lean_object* v_r_43_, lean_object* v_t_44_){
_start:
{
lean_object* v___x_45_; lean_object* v___x_46_; lean_object* v___x_47_; lean_object* v___x_48_; lean_object* v___x_49_; lean_object* v___x_50_; lean_object* v___x_51_; 
v___x_45_ = lean_unsigned_to_nat(2u);
v___x_46_ = lean_nat_add(v_T_42_, v___x_45_);
v___x_47_ = lean_nat_add(v___x_46_, v_r_43_);
lean_dec(v___x_46_);
v___x_48_ = lp_TensorEngine_TensorEngine_Programs_GenX_bsz(v_T_42_);
v___x_49_ = lean_nat_mul(v___x_48_, v_t_44_);
lean_dec(v___x_48_);
v___x_50_ = lean_nat_add(v___x_47_, v___x_49_);
lean_dec(v___x_49_);
lean_dec(v___x_47_);
v___x_51_ = lean_nat_add(v___x_45_, v___x_50_);
lean_dec(v___x_50_);
return v___x_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_qIdx___boxed(lean_object* v_T_52_, lean_object* v_r_53_, lean_object* v_t_54_){
_start:
{
lean_object* v_res_55_; 
v_res_55_ = lp_TensorEngine_TensorEngine_Programs_GenX_qIdx(v_T_52_, v_r_53_, v_t_54_);
lean_dec(v_t_54_);
lean_dec(v_r_53_);
lean_dec(v_T_52_);
return v_res_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_bIdx(lean_object* v_T_56_, lean_object* v_t_57_){
_start:
{
lean_object* v___x_58_; lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___x_64_; 
v___x_58_ = lean_unsigned_to_nat(2u);
v___x_59_ = lean_nat_mul(v___x_58_, v_T_56_);
v___x_60_ = lean_nat_add(v___x_59_, v___x_58_);
lean_dec(v___x_59_);
v___x_61_ = lp_TensorEngine_TensorEngine_Programs_GenX_bsz(v_T_56_);
v___x_62_ = lean_nat_mul(v___x_61_, v_t_57_);
lean_dec(v___x_61_);
v___x_63_ = lean_nat_add(v___x_60_, v___x_62_);
lean_dec(v___x_62_);
lean_dec(v___x_60_);
v___x_64_ = lean_nat_add(v___x_58_, v___x_63_);
lean_dec(v___x_63_);
return v___x_64_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_bIdx___boxed(lean_object* v_T_65_, lean_object* v_t_66_){
_start:
{
lean_object* v_res_67_; 
v_res_67_ = lp_TensorEngine_TensorEngine_Programs_GenX_bIdx(v_T_65_, v_t_66_);
lean_dec(v_t_66_);
lean_dec(v_T_65_);
return v_res_67_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tK(lean_object* v_T_68_){
_start:
{
lean_object* v___x_69_; lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___x_72_; lean_object* v___x_73_; lean_object* v___x_74_; 
v___x_69_ = lean_unsigned_to_nat(2u);
v___x_70_ = lp_TensorEngine_TensorEngine_Programs_GenX_bsz(v_T_68_);
v___x_71_ = lean_unsigned_to_nat(1u);
v___x_72_ = lean_nat_add(v_T_68_, v___x_71_);
v___x_73_ = lean_nat_mul(v___x_70_, v___x_72_);
lean_dec(v___x_72_);
lean_dec(v___x_70_);
v___x_74_ = lean_nat_add(v___x_69_, v___x_73_);
lean_dec(v___x_73_);
return v___x_74_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tK___boxed(lean_object* v_T_75_){
_start:
{
lean_object* v_res_76_; 
v_res_76_ = lp_TensorEngine_TensorEngine_Programs_GenX_tK(v_T_75_);
lean_dec(v_T_75_);
return v_res_76_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_h1F___lam__0___boxed(lean_object* v_T_77_, lean_object* v_n_78_, lean_object* v_m_79_, lean_object* v_act_80_, lean_object* v_dact_81_, lean_object* v_00_u03b7_82_, lean_object* v_u_83_, lean_object* v_r_84_){
_start:
{
lean_object* v_res_85_; 
v_res_85_ = lp_TensorEngine_TensorEngine_Programs_GenX_h1F___lam__0(v_T_77_, v_n_78_, v_m_79_, v_act_80_, v_dact_81_, v_00_u03b7_82_, v_u_83_, v_r_84_);
lean_dec(v_r_84_);
lean_dec(v_n_78_);
return v_res_85_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_h1F(lean_object* v_act_86_, lean_object* v_dact_87_, lean_object* v_00_u03b7_88_, lean_object* v_T_89_, lean_object* v_u_90_, lean_object* v_m_91_, lean_object* v_x_92_){
_start:
{
lean_object* v_zero_93_; uint8_t v_isZero_94_; 
v_zero_93_ = lean_unsigned_to_nat(0u);
v_isZero_94_ = lean_nat_dec_eq(v_x_92_, v_zero_93_);
if (v_isZero_94_ == 1)
{
lean_object* v___x_95_; 
lean_dec(v_m_91_);
lean_dec(v_T_89_);
lean_dec(v_00_u03b7_88_);
lean_dec(v_dact_87_);
lean_dec(v_act_86_);
v___x_95_ = lean_apply_1(v_u_90_, v_zero_93_);
return v___x_95_;
}
else
{
lean_object* v_one_96_; lean_object* v_n_97_; lean_object* v___f_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___x_103_; lean_object* v___f_104_; lean_object* v___f_105_; lean_object* v___f_106_; lean_object* v___f_107_; lean_object* v___x_108_; lean_object* v___f_109_; lean_object* v___f_110_; lean_object* v___f_111_; 
v_one_96_ = lean_unsigned_to_nat(1u);
v_n_97_ = lean_nat_sub(v_x_92_, v_one_96_);
lean_inc_n(v_u_90_, 2);
lean_inc_n(v_00_u03b7_88_, 3);
lean_inc_n(v_dact_87_, 2);
lean_inc(v_act_86_);
lean_inc(v_m_91_);
lean_inc(v_n_97_);
lean_inc_n(v_T_89_, 2);
v___f_98_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_h1F___lam__0___boxed), 8, 7);
lean_closure_set(v___f_98_, 0, v_T_89_);
lean_closure_set(v___f_98_, 1, v_n_97_);
lean_closure_set(v___f_98_, 2, v_m_91_);
lean_closure_set(v___f_98_, 3, v_act_86_);
lean_closure_set(v___f_98_, 4, v_dact_87_);
lean_closure_set(v___f_98_, 5, v_00_u03b7_88_);
lean_closure_set(v___f_98_, 6, v_u_90_);
v___x_99_ = lp_TensorEngine_TensorEngine_Programs_GenX_h1F(v_act_86_, v_dact_87_, v_00_u03b7_88_, v_T_89_, v_u_90_, v_m_91_, v_n_97_);
v___x_100_ = lp_TensorEngine_TensorEngine_Programs_GenX_bIdx(v_T_89_, v_n_97_);
lean_dec(v_T_89_);
v___x_101_ = lean_apply_1(v_u_90_, v___x_100_);
v___x_102_ = l_List_finRange(v_n_97_);
v___x_103_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_102_, v___f_98_);
v___f_104_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_104_, 0, v_00_u03b7_88_);
lean_closure_set(v___f_104_, 1, v___x_103_);
v___f_105_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_105_, 0, v___f_104_);
v___f_106_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_106_, 0, v___x_101_);
lean_closure_set(v___f_106_, 1, v___f_105_);
v___f_107_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_107_, 0, v_00_u03b7_88_);
lean_closure_set(v___f_107_, 1, v___f_106_);
lean_inc(v___x_99_);
v___x_108_ = lean_apply_1(v_dact_87_, v___x_99_);
v___f_109_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_109_, 0, v___f_107_);
lean_closure_set(v___f_109_, 1, v___x_108_);
v___f_110_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_110_, 0, v___f_109_);
v___f_111_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_111_, 0, v___x_99_);
lean_closure_set(v___f_111_, 1, v___f_110_);
return v___f_111_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_h1F___lam__0(lean_object* v_T_112_, lean_object* v_n_113_, lean_object* v_m_114_, lean_object* v_act_115_, lean_object* v_dact_116_, lean_object* v_00_u03b7_117_, lean_object* v_u_118_, lean_object* v_r_119_){
_start:
{
lean_object* v___x_120_; lean_object* v___x_121_; lean_object* v___x_122_; lean_object* v___x_123_; lean_object* v___f_124_; 
v___x_120_ = lp_TensorEngine_TensorEngine_Programs_GenX_qIdx(v_T_112_, v_r_119_, v_n_113_);
lean_inc(v_m_114_);
v___x_121_ = lean_apply_1(v_m_114_, v___x_120_);
lean_inc(v_act_115_);
v___x_122_ = lp_TensorEngine_TensorEngine_Programs_GenX_h1F(v_act_115_, v_dact_116_, v_00_u03b7_117_, v_T_112_, v_u_118_, v_m_114_, v_r_119_);
v___x_123_ = lean_apply_1(v_act_115_, v___x_122_);
v___f_124_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_124_, 0, v___x_121_);
lean_closure_set(v___f_124_, 1, v___x_123_);
return v___f_124_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_h1F___boxed(lean_object* v_act_125_, lean_object* v_dact_126_, lean_object* v_00_u03b7_127_, lean_object* v_T_128_, lean_object* v_u_129_, lean_object* v_m_130_, lean_object* v_x_131_){
_start:
{
lean_object* v_res_132_; 
v_res_132_ = lp_TensorEngine_TensorEngine_Programs_GenX_h1F(v_act_125_, v_dact_126_, v_00_u03b7_127_, v_T_128_, v_u_129_, v_m_130_, v_x_131_);
lean_dec(v_x_131_);
return v_res_132_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTDefs_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___redArg(lean_object* v_x_133_, lean_object* v_h__1_134_, lean_object* v_h__2_135_){
_start:
{
lean_object* v_zero_136_; uint8_t v_isZero_137_; 
v_zero_136_ = lean_unsigned_to_nat(0u);
v_isZero_137_ = lean_nat_dec_eq(v_x_133_, v_zero_136_);
if (v_isZero_137_ == 1)
{
lean_object* v___x_138_; lean_object* v___x_139_; 
lean_dec(v_h__2_135_);
v___x_138_ = lean_box(0);
v___x_139_ = lean_apply_1(v_h__1_134_, v___x_138_);
return v___x_139_;
}
else
{
lean_object* v_one_140_; lean_object* v_n_141_; lean_object* v___x_142_; 
lean_dec(v_h__1_134_);
v_one_140_ = lean_unsigned_to_nat(1u);
v_n_141_ = lean_nat_sub(v_x_133_, v_one_140_);
v___x_142_ = lean_apply_1(v_h__2_135_, v_n_141_);
return v___x_142_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTDefs_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___redArg___boxed(lean_object* v_x_143_, lean_object* v_h__1_144_, lean_object* v_h__2_145_){
_start:
{
lean_object* v_res_146_; 
v_res_146_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTDefs_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___redArg(v_x_143_, v_h__1_144_, v_h__2_145_);
lean_dec(v_x_143_);
return v_res_146_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTDefs_0__TensorEngine_Programs_GenX_h1F_match__1_splitter(lean_object* v_motive_147_, lean_object* v_x_148_, lean_object* v_h__1_149_, lean_object* v_h__2_150_){
_start:
{
lean_object* v_zero_151_; uint8_t v_isZero_152_; 
v_zero_151_ = lean_unsigned_to_nat(0u);
v_isZero_152_ = lean_nat_dec_eq(v_x_148_, v_zero_151_);
if (v_isZero_152_ == 1)
{
lean_object* v___x_153_; lean_object* v___x_154_; 
lean_dec(v_h__2_150_);
v___x_153_ = lean_box(0);
v___x_154_ = lean_apply_1(v_h__1_149_, v___x_153_);
return v___x_154_;
}
else
{
lean_object* v_one_155_; lean_object* v_n_156_; lean_object* v___x_157_; 
lean_dec(v_h__1_149_);
v_one_155_ = lean_unsigned_to_nat(1u);
v_n_156_ = lean_nat_sub(v_x_148_, v_one_155_);
v___x_157_ = lean_apply_1(v_h__2_150_, v_n_156_);
return v___x_157_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTDefs_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___boxed(lean_object* v_motive_158_, lean_object* v_x_159_, lean_object* v_h__1_160_, lean_object* v_h__2_161_){
_start:
{
lean_object* v_res_162_; 
v_res_162_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_MlpTDefs_0__TensorEngine_Programs_GenX_h1F_match__1_splitter(v_motive_158_, v_x_159_, v_h__1_160_, v_h__2_161_);
lean_dec(v_x_159_);
return v_res_162_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_h2F___lam__1(lean_object* v_T_163_, lean_object* v_t_164_, lean_object* v_m_165_, lean_object* v_dl_166_, lean_object* v_u_167_, lean_object* v___f_168_, lean_object* v_00_u03b7_169_, lean_object* v_act_170_, lean_object* v_dact_171_, lean_object* v_r_172_){
_start:
{
lean_object* v___x_173_; lean_object* v___x_174_; lean_object* v___x_175_; lean_object* v___x_176_; lean_object* v___x_177_; lean_object* v___x_178_; lean_object* v___x_179_; lean_object* v___x_180_; lean_object* v___x_181_; lean_object* v___f_182_; lean_object* v___f_183_; lean_object* v___f_184_; lean_object* v___f_185_; lean_object* v___x_186_; lean_object* v___x_187_; lean_object* v___f_188_; lean_object* v___f_189_; 
v___x_173_ = lp_TensorEngine_TensorEngine_Programs_GenX_pIdx(v_T_163_, v_r_172_, v_t_164_);
lean_inc_n(v_m_165_, 2);
v___x_174_ = lean_apply_1(v_m_165_, v___x_173_);
v___x_175_ = lp_TensorEngine_TensorEngine_Programs_GenX_outIdx(v_T_163_, v_r_172_);
v___x_176_ = lean_apply_1(v_m_165_, v___x_175_);
lean_inc(v_dl_166_);
v___x_177_ = lean_apply_1(v_dl_166_, v___x_176_);
v___x_178_ = lean_unsigned_to_nat(1u);
lean_inc(v_u_167_);
v___x_179_ = lean_apply_1(v_u_167_, v___x_178_);
lean_inc(v_r_172_);
v___x_180_ = l_List_finRange(v_r_172_);
v___x_181_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_180_, v___f_168_);
lean_inc(v_00_u03b7_169_);
v___f_182_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_182_, 0, v_00_u03b7_169_);
lean_closure_set(v___f_182_, 1, v___x_181_);
v___f_183_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_183_, 0, v___f_182_);
v___f_184_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_184_, 0, v___x_179_);
lean_closure_set(v___f_184_, 1, v___f_183_);
v___f_185_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_185_, 0, v___x_177_);
lean_closure_set(v___f_185_, 1, v___f_184_);
lean_inc(v_dact_171_);
v___x_186_ = lp_TensorEngine_TensorEngine_Programs_GenX_h2F(v_act_170_, v_dact_171_, v_dl_166_, v_00_u03b7_169_, v_T_163_, v_u_167_, v_m_165_, v_r_172_);
v___x_187_ = lean_apply_1(v_dact_171_, v___x_186_);
v___f_188_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_188_, 0, v___f_185_);
lean_closure_set(v___f_188_, 1, v___x_187_);
v___f_189_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_189_, 0, v___x_174_);
lean_closure_set(v___f_189_, 1, v___f_188_);
return v___f_189_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_h2F___lam__1___boxed(lean_object* v_T_190_, lean_object* v_t_191_, lean_object* v_m_192_, lean_object* v_dl_193_, lean_object* v_u_194_, lean_object* v___f_195_, lean_object* v_00_u03b7_196_, lean_object* v_act_197_, lean_object* v_dact_198_, lean_object* v_r_199_){
_start:
{
lean_object* v_res_200_; 
v_res_200_ = lp_TensorEngine_TensorEngine_Programs_GenX_h2F___lam__1(v_T_190_, v_t_191_, v_m_192_, v_dl_193_, v_u_194_, v___f_195_, v_00_u03b7_196_, v_act_197_, v_dact_198_, v_r_199_);
lean_dec(v_t_191_);
return v_res_200_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_h2F(lean_object* v_act_201_, lean_object* v_dact_202_, lean_object* v_dl_203_, lean_object* v_00_u03b7_204_, lean_object* v_T_205_, lean_object* v_u_206_, lean_object* v_m_207_, lean_object* v_t_208_){
_start:
{
lean_object* v___f_209_; lean_object* v___f_210_; lean_object* v___x_211_; lean_object* v___x_212_; lean_object* v___x_213_; lean_object* v___x_214_; lean_object* v___f_215_; lean_object* v___f_216_; lean_object* v___f_217_; 
lean_inc_n(v_u_206_, 2);
lean_inc_n(v_00_u03b7_204_, 2);
lean_inc(v_dact_202_);
lean_inc(v_act_201_);
lean_inc(v_dl_203_);
lean_inc(v_m_207_);
lean_inc_n(v_T_205_, 2);
v___f_209_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_h2F___lam__0), 8, 7);
lean_closure_set(v___f_209_, 0, v_T_205_);
lean_closure_set(v___f_209_, 1, v_m_207_);
lean_closure_set(v___f_209_, 2, v_dl_203_);
lean_closure_set(v___f_209_, 3, v_act_201_);
lean_closure_set(v___f_209_, 4, v_dact_202_);
lean_closure_set(v___f_209_, 5, v_00_u03b7_204_);
lean_closure_set(v___f_209_, 6, v_u_206_);
lean_inc(v_t_208_);
v___f_210_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_h2F___lam__1___boxed), 10, 9);
lean_closure_set(v___f_210_, 0, v_T_205_);
lean_closure_set(v___f_210_, 1, v_t_208_);
lean_closure_set(v___f_210_, 2, v_m_207_);
lean_closure_set(v___f_210_, 3, v_dl_203_);
lean_closure_set(v___f_210_, 4, v_u_206_);
lean_closure_set(v___f_210_, 5, v___f_209_);
lean_closure_set(v___f_210_, 6, v_00_u03b7_204_);
lean_closure_set(v___f_210_, 7, v_act_201_);
lean_closure_set(v___f_210_, 8, v_dact_202_);
v___x_211_ = lp_TensorEngine_TensorEngine_Programs_GenX_fIdx(v_T_205_, v_t_208_);
lean_dec(v_T_205_);
v___x_212_ = lean_apply_1(v_u_206_, v___x_211_);
v___x_213_ = l_List_finRange(v_t_208_);
v___x_214_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_213_, v___f_210_);
v___f_215_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_215_, 0, v_00_u03b7_204_);
lean_closure_set(v___f_215_, 1, v___x_214_);
v___f_216_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_216_, 0, v___f_215_);
v___f_217_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_217_, 0, v___x_212_);
lean_closure_set(v___f_217_, 1, v___f_216_);
return v___f_217_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_h2F___lam__0(lean_object* v_T_218_, lean_object* v_m_219_, lean_object* v_dl_220_, lean_object* v_act_221_, lean_object* v_dact_222_, lean_object* v_00_u03b7_223_, lean_object* v_u_224_, lean_object* v_s_225_){
_start:
{
lean_object* v___x_226_; lean_object* v___x_227_; lean_object* v___x_228_; lean_object* v___x_229_; lean_object* v___x_230_; lean_object* v___f_231_; 
v___x_226_ = lp_TensorEngine_TensorEngine_Programs_GenX_outIdx(v_T_218_, v_s_225_);
lean_inc(v_m_219_);
v___x_227_ = lean_apply_1(v_m_219_, v___x_226_);
lean_inc(v_dl_220_);
v___x_228_ = lean_apply_1(v_dl_220_, v___x_227_);
lean_inc(v_act_221_);
v___x_229_ = lp_TensorEngine_TensorEngine_Programs_GenX_h2F(v_act_221_, v_dact_222_, v_dl_220_, v_00_u03b7_223_, v_T_218_, v_u_224_, v_m_219_, v_s_225_);
v___x_230_ = lean_apply_1(v_act_221_, v___x_229_);
v___f_231_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_231_, 0, v___x_228_);
lean_closure_set(v___f_231_, 1, v___x_230_);
return v___f_231_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_vF(lean_object* v_act_232_, lean_object* v_dact_233_, lean_object* v_dl_234_, lean_object* v_00_u03b7_235_, lean_object* v_T_236_, lean_object* v_u_237_, lean_object* v_m_238_, lean_object* v_t_239_){
_start:
{
lean_object* v___f_240_; lean_object* v___x_241_; lean_object* v___x_242_; lean_object* v___x_243_; lean_object* v___x_244_; lean_object* v___f_245_; lean_object* v___f_246_; lean_object* v___f_247_; 
lean_inc(v_u_237_);
lean_inc(v_00_u03b7_235_);
v___f_240_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_h2F___lam__0), 8, 7);
lean_closure_set(v___f_240_, 0, v_T_236_);
lean_closure_set(v___f_240_, 1, v_m_238_);
lean_closure_set(v___f_240_, 2, v_dl_234_);
lean_closure_set(v___f_240_, 3, v_act_232_);
lean_closure_set(v___f_240_, 4, v_dact_233_);
lean_closure_set(v___f_240_, 5, v_00_u03b7_235_);
lean_closure_set(v___f_240_, 6, v_u_237_);
v___x_241_ = lean_unsigned_to_nat(1u);
v___x_242_ = lean_apply_1(v_u_237_, v___x_241_);
v___x_243_ = l_List_finRange(v_t_239_);
v___x_244_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_243_, v___f_240_);
v___f_245_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_245_, 0, v_00_u03b7_235_);
lean_closure_set(v___f_245_, 1, v___x_244_);
v___f_246_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_246_, 0, v___f_245_);
v___f_247_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_247_, 0, v___x_242_);
lean_closure_set(v___f_247_, 1, v___f_246_);
return v___f_247_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_d2F(lean_object* v_act_248_, lean_object* v_dact_249_, lean_object* v_dl_250_, lean_object* v_00_u03b7_251_, lean_object* v_T_252_, lean_object* v_u_253_, lean_object* v_m_254_, lean_object* v_t_255_){
_start:
{
lean_object* v___x_256_; lean_object* v___x_257_; lean_object* v___x_258_; lean_object* v___x_259_; lean_object* v___f_260_; lean_object* v___x_261_; lean_object* v___x_262_; lean_object* v___f_263_; 
v___x_256_ = lp_TensorEngine_TensorEngine_Programs_GenX_outIdx(v_T_252_, v_t_255_);
lean_inc_n(v_m_254_, 2);
v___x_257_ = lean_apply_1(v_m_254_, v___x_256_);
lean_inc_n(v_dl_250_, 2);
v___x_258_ = lean_apply_1(v_dl_250_, v___x_257_);
lean_inc(v_t_255_);
lean_inc(v_u_253_);
lean_inc(v_T_252_);
lean_inc(v_00_u03b7_251_);
lean_inc_n(v_dact_249_, 2);
lean_inc(v_act_248_);
v___x_259_ = lp_TensorEngine_TensorEngine_Programs_GenX_vF(v_act_248_, v_dact_249_, v_dl_250_, v_00_u03b7_251_, v_T_252_, v_u_253_, v_m_254_, v_t_255_);
v___f_260_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_260_, 0, v___x_258_);
lean_closure_set(v___f_260_, 1, v___x_259_);
v___x_261_ = lp_TensorEngine_TensorEngine_Programs_GenX_h2F(v_act_248_, v_dact_249_, v_dl_250_, v_00_u03b7_251_, v_T_252_, v_u_253_, v_m_254_, v_t_255_);
v___x_262_ = lean_apply_1(v_dact_249_, v___x_261_);
v___f_263_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_263_, 0, v___f_260_);
lean_closure_set(v___f_263_, 1, v___x_262_);
return v___f_263_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_stepOf(lean_object* v_T_264_, lean_object* v_k_265_){
_start:
{
lean_object* v___x_266_; lean_object* v___x_267_; lean_object* v___x_268_; lean_object* v___x_269_; 
v___x_266_ = lean_unsigned_to_nat(2u);
v___x_267_ = lean_nat_sub(v_k_265_, v___x_266_);
v___x_268_ = lp_TensorEngine_TensorEngine_Programs_GenX_bsz(v_T_264_);
v___x_269_ = lean_nat_div(v___x_267_, v___x_268_);
lean_dec(v___x_268_);
lean_dec(v___x_267_);
return v___x_269_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_stepOf___boxed(lean_object* v_T_270_, lean_object* v_k_271_){
_start:
{
lean_object* v_res_272_; 
v_res_272_ = lp_TensorEngine_TensorEngine_Programs_GenX_stepOf(v_T_270_, v_k_271_);
lean_dec(v_k_271_);
lean_dec(v_T_270_);
return v_res_272_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_posOf(lean_object* v_T_273_, lean_object* v_k_274_){
_start:
{
lean_object* v___x_275_; lean_object* v___x_276_; lean_object* v___x_277_; lean_object* v___x_278_; 
v___x_275_ = lean_unsigned_to_nat(2u);
v___x_276_ = lean_nat_sub(v_k_274_, v___x_275_);
v___x_277_ = lp_TensorEngine_TensorEngine_Programs_GenX_bsz(v_T_273_);
v___x_278_ = lean_nat_mod(v___x_276_, v___x_277_);
lean_dec(v___x_277_);
lean_dec(v___x_276_);
return v___x_278_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_posOf___boxed(lean_object* v_T_279_, lean_object* v_k_280_){
_start:
{
lean_object* v_res_281_; 
v_res_281_ = lp_TensorEngine_TensorEngine_Programs_GenX_posOf(v_T_279_, v_k_280_);
lean_dec(v_k_280_);
lean_dec(v_T_279_);
return v_res_281_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_GenX_instDecidableIsW(lean_object* v_T_282_, lean_object* v_k_283_){
_start:
{
lean_object* v___x_284_; uint8_t v___x_285_; 
v___x_284_ = lean_unsigned_to_nat(2u);
v___x_285_ = lean_nat_dec_le(v___x_284_, v_k_283_);
if (v___x_285_ == 0)
{
return v___x_285_;
}
else
{
lean_object* v___x_286_; uint8_t v___x_287_; 
v___x_286_ = lp_TensorEngine_TensorEngine_Programs_GenX_posOf(v_T_282_, v_k_283_);
v___x_287_ = lean_nat_dec_eq(v___x_286_, v_T_282_);
if (v___x_287_ == 0)
{
lean_object* v___x_288_; lean_object* v___x_289_; uint8_t v___x_290_; 
v___x_288_ = lean_nat_mul(v___x_284_, v_T_282_);
v___x_289_ = lean_nat_add(v___x_288_, v___x_284_);
lean_dec(v___x_288_);
v___x_290_ = lean_nat_dec_eq(v___x_286_, v___x_289_);
lean_dec(v___x_289_);
lean_dec(v___x_286_);
if (v___x_290_ == 0)
{
return v___x_290_;
}
else
{
lean_object* v___x_291_; uint8_t v___x_292_; 
v___x_291_ = lp_TensorEngine_TensorEngine_Programs_GenX_stepOf(v_T_282_, v_k_283_);
v___x_292_ = lean_nat_dec_lt(v___x_291_, v_T_282_);
lean_dec(v___x_291_);
return v___x_292_;
}
}
else
{
lean_dec(v___x_286_);
return v___x_287_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_instDecidableIsW___boxed(lean_object* v_T_293_, lean_object* v_k_294_){
_start:
{
uint8_t v_res_295_; lean_object* v_r_296_; 
v_res_295_ = lp_TensorEngine_TensorEngine_Programs_GenX_instDecidableIsW(v_T_293_, v_k_294_);
lean_dec(v_k_294_);
lean_dec(v_T_293_);
v_r_296_ = lean_box(v_res_295_);
return v_r_296_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tMat(lean_object* v_T_297_, lean_object* v_k_298_){
_start:
{
uint8_t v___x_299_; 
v___x_299_ = lp_TensorEngine_TensorEngine_Programs_GenX_instDecidableIsW(v_T_297_, v_k_298_);
if (v___x_299_ == 0)
{
lean_object* v___x_300_; lean_object* v___x_301_; lean_object* v___x_302_; uint8_t v___x_303_; 
v___x_300_ = lp_TensorEngine_TensorEngine_Programs_GenX_tK(v_T_297_);
v___x_301_ = lean_unsigned_to_nat(1u);
v___x_302_ = lean_nat_add(v_k_298_, v___x_301_);
v___x_303_ = lean_nat_dec_le(v___x_302_, v___x_300_);
if (v___x_303_ == 0)
{
lean_dec(v___x_302_);
return v___x_300_;
}
else
{
lean_dec(v___x_300_);
return v___x_302_;
}
}
else
{
lean_object* v___x_304_; lean_object* v___x_305_; lean_object* v___x_306_; lean_object* v___x_307_; lean_object* v___x_308_; 
v___x_304_ = lp_TensorEngine_TensorEngine_Programs_GenX_tK(v_T_297_);
v___x_305_ = lean_unsigned_to_nat(1u);
v___x_306_ = lean_nat_add(v___x_304_, v___x_305_);
lean_dec(v___x_304_);
v___x_307_ = lean_unsigned_to_nat(0u);
v___x_308_ = lean_nat_mod(v___x_307_, v___x_306_);
lean_dec(v___x_306_);
return v___x_308_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tMat___boxed(lean_object* v_T_309_, lean_object* v_k_310_){
_start:
{
lean_object* v_res_311_; 
v_res_311_ = lp_TensorEngine_TensorEngine_Programs_GenX_tMat(v_T_309_, v_k_310_);
lean_dec(v_k_310_);
lean_dec(v_T_309_);
return v_res_311_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_GenX_tTr(lean_object* v_T_312_, lean_object* v_k_313_){
_start:
{
lean_object* v___x_314_; uint8_t v___x_315_; 
v___x_314_ = lean_unsigned_to_nat(2u);
v___x_315_ = lean_nat_dec_le(v___x_314_, v_k_313_);
if (v___x_315_ == 0)
{
return v___x_315_;
}
else
{
lean_object* v___x_316_; lean_object* v___x_317_; lean_object* v___x_318_; uint8_t v___x_319_; 
v___x_316_ = lp_TensorEngine_TensorEngine_Programs_GenX_posOf(v_T_312_, v_k_313_);
v___x_317_ = lean_nat_mul(v___x_314_, v_T_312_);
v___x_318_ = lean_nat_add(v___x_317_, v___x_314_);
lean_dec(v___x_317_);
v___x_319_ = lean_nat_dec_eq(v___x_316_, v___x_318_);
lean_dec(v___x_318_);
lean_dec(v___x_316_);
if (v___x_319_ == 0)
{
return v___x_319_;
}
else
{
lean_object* v___x_320_; uint8_t v___x_321_; 
v___x_320_ = lp_TensorEngine_TensorEngine_Programs_GenX_stepOf(v_T_312_, v_k_313_);
v___x_321_ = lean_nat_dec_lt(v___x_320_, v_T_312_);
lean_dec(v___x_320_);
return v___x_321_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tTr___boxed(lean_object* v_T_322_, lean_object* v_k_323_){
_start:
{
uint8_t v_res_324_; lean_object* v_r_325_; 
v_res_324_ = lp_TensorEngine_TensorEngine_Programs_GenX_tTr(v_T_322_, v_k_323_);
lean_dec(v_k_323_);
lean_dec(v_T_322_);
v_r_325_ = lean_box(v_res_324_);
return v_r_325_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tPhi(lean_object* v_act_326_, lean_object* v_dact_327_, lean_object* v_dl_328_, lean_object* v_00_u03b7_329_, lean_object* v_T_330_, lean_object* v_k_331_, lean_object* v_m_332_, lean_object* v_u_333_){
_start:
{
lean_object* v___x_334_; uint8_t v___x_335_; 
v___x_334_ = lean_unsigned_to_nat(2u);
v___x_335_ = lean_nat_dec_le(v___x_334_, v_k_331_);
if (v___x_335_ == 0)
{
goto v___jp_336_;
}
else
{
lean_object* v___x_349_; uint8_t v___x_350_; 
v___x_349_ = lp_TensorEngine_TensorEngine_Programs_GenX_posOf(v_T_330_, v_k_331_);
v___x_350_ = lean_nat_dec_eq(v___x_349_, v_T_330_);
lean_dec(v___x_349_);
if (v___x_350_ == 0)
{
goto v___jp_336_;
}
else
{
lean_object* v___x_351_; lean_object* v___x_352_; lean_object* v___x_353_; lean_object* v___x_354_; lean_object* v___x_355_; 
lean_dec(v_dl_328_);
lean_inc_n(v_k_331_, 2);
v___x_351_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_351_, 0, v_k_331_);
lean_closure_set(v___x_351_, 1, v_u_333_);
v___x_352_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_352_, 0, v_k_331_);
lean_closure_set(v___x_352_, 1, v_m_332_);
v___x_353_ = lp_TensorEngine_TensorEngine_Programs_GenX_stepOf(v_T_330_, v_k_331_);
lean_dec(v_k_331_);
lean_inc(v_act_326_);
v___x_354_ = lp_TensorEngine_TensorEngine_Programs_GenX_h1F(v_act_326_, v_dact_327_, v_00_u03b7_329_, v_T_330_, v___x_351_, v___x_352_, v___x_353_);
lean_dec(v___x_353_);
v___x_355_ = lean_apply_1(v_act_326_, v___x_354_);
return v___x_355_;
}
}
v___jp_336_:
{
if (v___x_335_ == 0)
{
lean_object* v___x_337_; 
lean_dec(v_u_333_);
lean_dec(v_m_332_);
lean_dec(v_k_331_);
lean_dec(v_T_330_);
lean_dec(v_00_u03b7_329_);
lean_dec(v_dl_328_);
lean_dec(v_dact_327_);
lean_dec(v_act_326_);
v___x_337_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_337_;
}
else
{
lean_object* v___x_338_; lean_object* v___x_339_; lean_object* v___x_340_; uint8_t v___x_341_; 
v___x_338_ = lp_TensorEngine_TensorEngine_Programs_GenX_posOf(v_T_330_, v_k_331_);
v___x_339_ = lean_nat_mul(v___x_334_, v_T_330_);
v___x_340_ = lean_nat_add(v___x_339_, v___x_334_);
lean_dec(v___x_339_);
v___x_341_ = lean_nat_dec_eq(v___x_338_, v___x_340_);
lean_dec(v___x_340_);
lean_dec(v___x_338_);
if (v___x_341_ == 0)
{
lean_object* v___x_342_; 
lean_dec(v_u_333_);
lean_dec(v_m_332_);
lean_dec(v_k_331_);
lean_dec(v_T_330_);
lean_dec(v_00_u03b7_329_);
lean_dec(v_dl_328_);
lean_dec(v_dact_327_);
lean_dec(v_act_326_);
v___x_342_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_342_;
}
else
{
lean_object* v___x_343_; uint8_t v___x_344_; 
v___x_343_ = lp_TensorEngine_TensorEngine_Programs_GenX_stepOf(v_T_330_, v_k_331_);
v___x_344_ = lean_nat_dec_lt(v___x_343_, v_T_330_);
if (v___x_344_ == 0)
{
lean_object* v___x_345_; 
lean_dec(v___x_343_);
lean_dec(v_u_333_);
lean_dec(v_m_332_);
lean_dec(v_k_331_);
lean_dec(v_T_330_);
lean_dec(v_00_u03b7_329_);
lean_dec(v_dl_328_);
lean_dec(v_dact_327_);
lean_dec(v_act_326_);
v___x_345_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_345_;
}
else
{
lean_object* v___x_346_; lean_object* v___x_347_; lean_object* v___x_348_; 
lean_inc(v_k_331_);
v___x_346_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_346_, 0, v_k_331_);
lean_closure_set(v___x_346_, 1, v_u_333_);
v___x_347_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_347_, 0, v_k_331_);
lean_closure_set(v___x_347_, 1, v_m_332_);
v___x_348_ = lp_TensorEngine_TensorEngine_Programs_GenX_d2F(v_act_326_, v_dact_327_, v_dl_328_, v_00_u03b7_329_, v_T_330_, v___x_346_, v___x_347_, v___x_343_);
return v___x_348_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_tPsi(lean_object* v_act_356_, lean_object* v_dact_357_, lean_object* v_dl_358_, lean_object* v_00_u03b7_359_, lean_object* v_T_360_, lean_object* v_k_361_, lean_object* v_m_362_, lean_object* v_u_363_){
_start:
{
lean_object* v___x_364_; uint8_t v___x_365_; 
v___x_364_ = lean_unsigned_to_nat(2u);
v___x_365_ = lean_nat_dec_le(v___x_364_, v_k_361_);
if (v___x_365_ == 0)
{
goto v___jp_385_;
}
else
{
lean_object* v___x_397_; uint8_t v___x_398_; 
v___x_397_ = lp_TensorEngine_TensorEngine_Programs_GenX_posOf(v_T_360_, v_k_361_);
v___x_398_ = lean_nat_dec_lt(v___x_397_, v_T_360_);
if (v___x_398_ == 0)
{
lean_dec(v___x_397_);
goto v___jp_385_;
}
else
{
lean_object* v___x_399_; uint8_t v___x_400_; 
v___x_399_ = lp_TensorEngine_TensorEngine_Programs_GenX_stepOf(v_T_360_, v_k_361_);
v___x_400_ = lean_nat_dec_lt(v___x_397_, v___x_399_);
if (v___x_400_ == 0)
{
lean_dec(v___x_399_);
lean_dec(v___x_397_);
goto v___jp_385_;
}
else
{
lean_object* v___x_401_; lean_object* v___x_402_; lean_object* v___x_403_; lean_object* v___x_404_; lean_object* v___x_405_; lean_object* v___x_406_; lean_object* v___f_407_; 
lean_dec(v_dl_358_);
lean_inc(v_k_361_);
v___x_401_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_401_, 0, v_k_361_);
lean_closure_set(v___x_401_, 1, v_u_363_);
v___x_402_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_402_, 0, v_k_361_);
lean_closure_set(v___x_402_, 1, v_m_362_);
lean_inc_ref(v___x_402_);
lean_inc_ref(v___x_401_);
lean_inc(v_T_360_);
lean_inc(v_00_u03b7_359_);
lean_inc(v_dact_357_);
lean_inc_n(v_act_356_, 3);
v___x_403_ = lp_TensorEngine_TensorEngine_Programs_GenX_h1F(v_act_356_, v_dact_357_, v_00_u03b7_359_, v_T_360_, v___x_401_, v___x_402_, v___x_397_);
lean_dec(v___x_397_);
v___x_404_ = lean_apply_1(v_act_356_, v___x_403_);
v___x_405_ = lp_TensorEngine_TensorEngine_Programs_GenX_h1F(v_act_356_, v_dact_357_, v_00_u03b7_359_, v_T_360_, v___x_401_, v___x_402_, v___x_399_);
lean_dec(v___x_399_);
v___x_406_ = lean_apply_1(v_act_356_, v___x_405_);
v___f_407_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_407_, 0, v___x_404_);
lean_closure_set(v___f_407_, 1, v___x_406_);
return v___f_407_;
}
}
}
v___jp_366_:
{
if (v___x_365_ == 0)
{
lean_object* v___x_367_; 
lean_dec(v_u_363_);
lean_dec(v_m_362_);
lean_dec(v_k_361_);
lean_dec(v_T_360_);
lean_dec(v_00_u03b7_359_);
lean_dec(v_dl_358_);
lean_dec(v_dact_357_);
lean_dec(v_act_356_);
v___x_367_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_367_;
}
else
{
lean_object* v___x_368_; lean_object* v___x_369_; uint8_t v___x_370_; 
v___x_368_ = lean_nat_add(v_T_360_, v___x_364_);
v___x_369_ = lp_TensorEngine_TensorEngine_Programs_GenX_posOf(v_T_360_, v_k_361_);
v___x_370_ = lean_nat_dec_le(v___x_368_, v___x_369_);
if (v___x_370_ == 0)
{
lean_object* v___x_371_; 
lean_dec(v___x_369_);
lean_dec(v___x_368_);
lean_dec(v_u_363_);
lean_dec(v_m_362_);
lean_dec(v_k_361_);
lean_dec(v_T_360_);
lean_dec(v_00_u03b7_359_);
lean_dec(v_dl_358_);
lean_dec(v_dact_357_);
lean_dec(v_act_356_);
v___x_371_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_371_;
}
else
{
lean_object* v___x_372_; lean_object* v___x_373_; uint8_t v___x_374_; 
v___x_372_ = lean_nat_mul(v___x_364_, v_T_360_);
v___x_373_ = lean_nat_add(v___x_372_, v___x_364_);
lean_dec(v___x_372_);
v___x_374_ = lean_nat_dec_lt(v___x_369_, v___x_373_);
lean_dec(v___x_373_);
if (v___x_374_ == 0)
{
lean_object* v___x_375_; 
lean_dec(v___x_369_);
lean_dec(v___x_368_);
lean_dec(v_u_363_);
lean_dec(v_m_362_);
lean_dec(v_k_361_);
lean_dec(v_T_360_);
lean_dec(v_00_u03b7_359_);
lean_dec(v_dl_358_);
lean_dec(v_dact_357_);
lean_dec(v_act_356_);
v___x_375_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_375_;
}
else
{
lean_object* v___x_376_; lean_object* v___x_377_; uint8_t v___x_378_; 
v___x_376_ = lean_nat_sub(v___x_369_, v___x_368_);
lean_dec(v___x_368_);
lean_dec(v___x_369_);
v___x_377_ = lp_TensorEngine_TensorEngine_Programs_GenX_stepOf(v_T_360_, v_k_361_);
v___x_378_ = lean_nat_dec_lt(v___x_376_, v___x_377_);
if (v___x_378_ == 0)
{
lean_object* v___x_379_; 
lean_dec(v___x_377_);
lean_dec(v___x_376_);
lean_dec(v_u_363_);
lean_dec(v_m_362_);
lean_dec(v_k_361_);
lean_dec(v_T_360_);
lean_dec(v_00_u03b7_359_);
lean_dec(v_dl_358_);
lean_dec(v_dact_357_);
lean_dec(v_act_356_);
v___x_379_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_379_;
}
else
{
lean_object* v___x_380_; lean_object* v___x_381_; lean_object* v___x_382_; lean_object* v___x_383_; lean_object* v___f_384_; 
lean_inc(v_k_361_);
v___x_380_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_380_, 0, v_k_361_);
lean_closure_set(v___x_380_, 1, v_u_363_);
v___x_381_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_381_, 0, v_k_361_);
lean_closure_set(v___x_381_, 1, v_m_362_);
lean_inc_ref(v___x_381_);
lean_inc_ref(v___x_380_);
lean_inc(v_T_360_);
lean_inc(v_00_u03b7_359_);
lean_inc(v_dl_358_);
lean_inc(v_dact_357_);
lean_inc(v_act_356_);
v___x_382_ = lp_TensorEngine_TensorEngine_Programs_GenX_d2F(v_act_356_, v_dact_357_, v_dl_358_, v_00_u03b7_359_, v_T_360_, v___x_380_, v___x_381_, v___x_376_);
v___x_383_ = lp_TensorEngine_TensorEngine_Programs_GenX_d2F(v_act_356_, v_dact_357_, v_dl_358_, v_00_u03b7_359_, v_T_360_, v___x_380_, v___x_381_, v___x_377_);
v___f_384_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_384_, 0, v___x_382_);
lean_closure_set(v___f_384_, 1, v___x_383_);
return v___f_384_;
}
}
}
}
}
v___jp_385_:
{
if (v___x_365_ == 0)
{
goto v___jp_366_;
}
else
{
lean_object* v___x_386_; lean_object* v___x_387_; lean_object* v___x_388_; uint8_t v___x_389_; 
v___x_386_ = lp_TensorEngine_TensorEngine_Programs_GenX_posOf(v_T_360_, v_k_361_);
v___x_387_ = lean_unsigned_to_nat(1u);
v___x_388_ = lean_nat_add(v_T_360_, v___x_387_);
v___x_389_ = lean_nat_dec_eq(v___x_386_, v___x_388_);
lean_dec(v___x_388_);
lean_dec(v___x_386_);
if (v___x_389_ == 0)
{
goto v___jp_366_;
}
else
{
lean_object* v___x_390_; lean_object* v___x_391_; lean_object* v___x_392_; lean_object* v___x_393_; lean_object* v___x_394_; lean_object* v___x_395_; lean_object* v___f_396_; 
lean_inc_n(v_k_361_, 2);
v___x_390_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_390_, 0, v_k_361_);
lean_closure_set(v___x_390_, 1, v_u_363_);
v___x_391_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_391_, 0, v_k_361_);
lean_closure_set(v___x_391_, 1, v_m_362_);
v___x_392_ = lp_TensorEngine_TensorEngine_Programs_GenX_stepOf(v_T_360_, v_k_361_);
lean_dec(v_k_361_);
lean_inc(v___x_392_);
lean_inc_ref(v___x_391_);
lean_inc_ref(v___x_390_);
lean_inc(v_T_360_);
lean_inc(v_00_u03b7_359_);
lean_inc(v_dl_358_);
lean_inc(v_dact_357_);
lean_inc_n(v_act_356_, 2);
v___x_393_ = lp_TensorEngine_TensorEngine_Programs_GenX_vF(v_act_356_, v_dact_357_, v_dl_358_, v_00_u03b7_359_, v_T_360_, v___x_390_, v___x_391_, v___x_392_);
v___x_394_ = lp_TensorEngine_TensorEngine_Programs_GenX_h2F(v_act_356_, v_dact_357_, v_dl_358_, v_00_u03b7_359_, v_T_360_, v___x_390_, v___x_391_, v___x_392_);
v___x_395_ = lean_apply_1(v_act_356_, v___x_394_);
v___f_396_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_396_, 0, v___x_393_);
lean_closure_set(v___f_396_, 1, v___x_395_);
return v___f_396_;
}
}
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpDefs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpTDefs(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
