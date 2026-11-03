// Lean compiler output
// Module: TensorEngine.Proofs.BatchLimit.Defs
// Imports: public import Init public meta import Init public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Programs.General.Defs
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
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_div(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_P(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_P___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_N(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_N___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_o(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_o___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bsz(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bsz___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_nb(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_nb___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_K(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_K___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_ex(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_ex___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_cut(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_cut___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_gram___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_gram(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bS(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bS___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_pIdx(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_pIdx___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_fIdx(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_fIdx___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_outIdx(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_outIdx___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_qIdx(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_qIdx___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bIdx(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bIdx___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_stepOf(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_stepOf___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_posOf(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_posOf___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_BatchLimit_Cfg_instDecidableIsW(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_instDecidableIsW___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_tMat(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_tMat___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_BatchLimit_Cfg_tTr(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_tTr___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_P(lean_object* v_c_1_){
_start:
{
lean_object* v_B_2_; lean_object* v_E_3_; lean_object* v___x_4_; 
v_B_2_ = lean_ctor_get(v_c_1_, 1);
v_E_3_ = lean_ctor_get(v_c_1_, 2);
v___x_4_ = lean_nat_add(v_B_2_, v_E_3_);
return v___x_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_P___boxed(lean_object* v_c_5_){
_start:
{
lean_object* v_res_6_; 
v_res_6_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_P(v_c_5_);
lean_dec_ref(v_c_5_);
return v_res_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_N(lean_object* v_c_7_){
_start:
{
lean_object* v_T_8_; lean_object* v___x_9_; lean_object* v___x_10_; 
v_T_8_ = lean_ctor_get(v_c_7_, 3);
v___x_9_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_P(v_c_7_);
v___x_10_ = lean_nat_mul(v_T_8_, v___x_9_);
lean_dec(v___x_9_);
return v___x_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_N___boxed(lean_object* v_c_11_){
_start:
{
lean_object* v_res_12_; 
v_res_12_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_N(v_c_11_);
lean_dec_ref(v_c_11_);
return v_res_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_o(lean_object* v_c_13_){
_start:
{
lean_object* v_d_14_; lean_object* v___x_15_; lean_object* v___x_16_; 
v_d_14_ = lean_ctor_get(v_c_13_, 0);
v___x_15_ = lean_unsigned_to_nat(1u);
v___x_16_ = lean_nat_add(v_d_14_, v___x_15_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_o___boxed(lean_object* v_c_17_){
_start:
{
lean_object* v_res_18_; 
v_res_18_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_o(v_c_17_);
lean_dec_ref(v_c_17_);
return v_res_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bsz(lean_object* v_c_19_){
_start:
{
lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; 
v___x_20_ = lean_unsigned_to_nat(2u);
v___x_21_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_N(v_c_19_);
v___x_22_ = lean_nat_mul(v___x_20_, v___x_21_);
lean_dec(v___x_21_);
v___x_23_ = lean_unsigned_to_nat(3u);
v___x_24_ = lean_nat_add(v___x_22_, v___x_23_);
lean_dec(v___x_22_);
return v___x_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bsz___boxed(lean_object* v_c_25_){
_start:
{
lean_object* v_res_26_; 
v_res_26_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bsz(v_c_25_);
lean_dec_ref(v_c_25_);
return v_res_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_nb(lean_object* v_c_27_){
_start:
{
lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; 
v___x_28_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_N(v_c_27_);
v___x_29_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_P(v_c_27_);
v___x_30_ = lean_nat_add(v___x_28_, v___x_29_);
lean_dec(v___x_29_);
lean_dec(v___x_28_);
return v___x_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_nb___boxed(lean_object* v_c_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_nb(v_c_31_);
lean_dec_ref(v_c_31_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_K(lean_object* v_c_33_){
_start:
{
lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; lean_object* v___x_37_; lean_object* v___x_38_; 
v___x_34_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_o(v_c_33_);
v___x_35_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bsz(v_c_33_);
v___x_36_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_nb(v_c_33_);
v___x_37_ = lean_nat_mul(v___x_35_, v___x_36_);
lean_dec(v___x_36_);
lean_dec(v___x_35_);
v___x_38_ = lean_nat_add(v___x_34_, v___x_37_);
lean_dec(v___x_37_);
lean_dec(v___x_34_);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_K___boxed(lean_object* v_c_39_){
_start:
{
lean_object* v_res_40_; 
v_res_40_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_K(v_c_39_);
lean_dec_ref(v_c_39_);
return v_res_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_ex(lean_object* v_c_41_, lean_object* v_s_42_){
_start:
{
lean_object* v___x_43_; lean_object* v___x_44_; 
v___x_43_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_P(v_c_41_);
v___x_44_ = lean_nat_mod(v_s_42_, v___x_43_);
lean_dec(v___x_43_);
return v___x_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_ex___boxed(lean_object* v_c_45_, lean_object* v_s_46_){
_start:
{
lean_object* v_res_47_; 
v_res_47_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_ex(v_c_45_, v_s_46_);
lean_dec(v_s_46_);
lean_dec_ref(v_c_45_);
return v_res_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_cut(lean_object* v_c_48_, lean_object* v_s_49_){
_start:
{
lean_object* v___x_50_; lean_object* v___x_51_; lean_object* v___x_52_; 
v___x_50_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_P(v_c_48_);
v___x_51_ = lean_nat_div(v_s_49_, v___x_50_);
v___x_52_ = lean_nat_mul(v___x_50_, v___x_51_);
lean_dec(v___x_51_);
lean_dec(v___x_50_);
return v___x_52_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_cut___boxed(lean_object* v_c_53_, lean_object* v_s_54_){
_start:
{
lean_object* v_res_55_; 
v_res_55_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_cut(v_c_53_, v_s_54_);
lean_dec(v_s_54_);
lean_dec_ref(v_c_53_);
return v_res_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_gram___lam__0(lean_object* v_X_56_, lean_object* v_a_57_, lean_object* v_b_58_, lean_object* v_j_59_){
_start:
{
lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___f_62_; 
lean_inc(v_X_56_);
lean_inc(v_j_59_);
v___x_60_ = lean_apply_2(v_X_56_, v_a_57_, v_j_59_);
v___x_61_ = lean_apply_2(v_X_56_, v_b_58_, v_j_59_);
v___f_62_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_62_, 0, v___x_60_);
lean_closure_set(v___f_62_, 1, v___x_61_);
return v___f_62_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_gram(lean_object* v_c_63_, lean_object* v_a_64_, lean_object* v_b_65_){
_start:
{
lean_object* v_d_66_; lean_object* v_X_67_; lean_object* v___f_68_; lean_object* v___x_69_; lean_object* v___x_70_; 
v_d_66_ = lean_ctor_get(v_c_63_, 0);
lean_inc(v_d_66_);
v_X_67_ = lean_ctor_get(v_c_63_, 4);
lean_inc(v_X_67_);
lean_dec_ref(v_c_63_);
v___f_68_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_BatchLimit_Cfg_gram___lam__0), 4, 3);
lean_closure_set(v___f_68_, 0, v_X_67_);
lean_closure_set(v___f_68_, 1, v_a_64_);
lean_closure_set(v___f_68_, 2, v_b_65_);
v___x_69_ = l_List_finRange(v_d_66_);
v___x_70_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_69_, v___f_68_);
return v___x_70_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bS(lean_object* v_c_71_, lean_object* v_s_72_){
_start:
{
lean_object* v___x_73_; lean_object* v___x_74_; lean_object* v___x_75_; lean_object* v___x_76_; 
v___x_73_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_o(v_c_71_);
v___x_74_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bsz(v_c_71_);
v___x_75_ = lean_nat_mul(v___x_74_, v_s_72_);
lean_dec(v___x_74_);
v___x_76_ = lean_nat_add(v___x_73_, v___x_75_);
lean_dec(v___x_75_);
lean_dec(v___x_73_);
return v___x_76_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bS___boxed(lean_object* v_c_77_, lean_object* v_s_78_){
_start:
{
lean_object* v_res_79_; 
v_res_79_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bS(v_c_77_, v_s_78_);
lean_dec(v_s_78_);
lean_dec_ref(v_c_77_);
return v_res_79_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_pIdx(lean_object* v_c_80_, lean_object* v_r_81_, lean_object* v_s_82_){
_start:
{
lean_object* v___x_83_; lean_object* v___x_84_; lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; 
v___x_83_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_o(v_c_80_);
v___x_84_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bsz(v_c_80_);
v___x_85_ = lean_nat_mul(v___x_84_, v_s_82_);
lean_dec(v___x_84_);
v___x_86_ = lean_nat_add(v_r_81_, v___x_85_);
lean_dec(v___x_85_);
v___x_87_ = lean_nat_add(v___x_83_, v___x_86_);
lean_dec(v___x_86_);
lean_dec(v___x_83_);
return v___x_87_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_pIdx___boxed(lean_object* v_c_88_, lean_object* v_r_89_, lean_object* v_s_90_){
_start:
{
lean_object* v_res_91_; 
v_res_91_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_pIdx(v_c_88_, v_r_89_, v_s_90_);
lean_dec(v_s_90_);
lean_dec(v_r_89_);
lean_dec_ref(v_c_88_);
return v_res_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_fIdx(lean_object* v_c_92_, lean_object* v_s_93_){
_start:
{
lean_object* v___x_94_; lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; lean_object* v___x_98_; lean_object* v___x_99_; 
v___x_94_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_o(v_c_92_);
v___x_95_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_N(v_c_92_);
v___x_96_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bsz(v_c_92_);
v___x_97_ = lean_nat_mul(v___x_96_, v_s_93_);
lean_dec(v___x_96_);
v___x_98_ = lean_nat_add(v___x_95_, v___x_97_);
lean_dec(v___x_97_);
lean_dec(v___x_95_);
v___x_99_ = lean_nat_add(v___x_94_, v___x_98_);
lean_dec(v___x_98_);
lean_dec(v___x_94_);
return v___x_99_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_fIdx___boxed(lean_object* v_c_100_, lean_object* v_s_101_){
_start:
{
lean_object* v_res_102_; 
v_res_102_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_fIdx(v_c_100_, v_s_101_);
lean_dec(v_s_101_);
lean_dec_ref(v_c_100_);
return v_res_102_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_outIdx(lean_object* v_c_103_, lean_object* v_s_104_){
_start:
{
lean_object* v___x_105_; lean_object* v___x_106_; lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___x_112_; 
v___x_105_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_o(v_c_103_);
v___x_106_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_N(v_c_103_);
v___x_107_ = lean_unsigned_to_nat(1u);
v___x_108_ = lean_nat_add(v___x_106_, v___x_107_);
lean_dec(v___x_106_);
v___x_109_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bsz(v_c_103_);
v___x_110_ = lean_nat_mul(v___x_109_, v_s_104_);
lean_dec(v___x_109_);
v___x_111_ = lean_nat_add(v___x_108_, v___x_110_);
lean_dec(v___x_110_);
lean_dec(v___x_108_);
v___x_112_ = lean_nat_add(v___x_105_, v___x_111_);
lean_dec(v___x_111_);
lean_dec(v___x_105_);
return v___x_112_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_outIdx___boxed(lean_object* v_c_113_, lean_object* v_s_114_){
_start:
{
lean_object* v_res_115_; 
v_res_115_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_outIdx(v_c_113_, v_s_114_);
lean_dec(v_s_114_);
lean_dec_ref(v_c_113_);
return v_res_115_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_qIdx(lean_object* v_c_116_, lean_object* v_r_117_, lean_object* v_s_118_){
_start:
{
lean_object* v___x_119_; lean_object* v___x_120_; lean_object* v___x_121_; lean_object* v___x_122_; lean_object* v___x_123_; lean_object* v___x_124_; lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; 
v___x_119_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_o(v_c_116_);
v___x_120_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_N(v_c_116_);
v___x_121_ = lean_unsigned_to_nat(2u);
v___x_122_ = lean_nat_add(v___x_120_, v___x_121_);
lean_dec(v___x_120_);
v___x_123_ = lean_nat_add(v___x_122_, v_r_117_);
lean_dec(v___x_122_);
v___x_124_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bsz(v_c_116_);
v___x_125_ = lean_nat_mul(v___x_124_, v_s_118_);
lean_dec(v___x_124_);
v___x_126_ = lean_nat_add(v___x_123_, v___x_125_);
lean_dec(v___x_125_);
lean_dec(v___x_123_);
v___x_127_ = lean_nat_add(v___x_119_, v___x_126_);
lean_dec(v___x_126_);
lean_dec(v___x_119_);
return v___x_127_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_qIdx___boxed(lean_object* v_c_128_, lean_object* v_r_129_, lean_object* v_s_130_){
_start:
{
lean_object* v_res_131_; 
v_res_131_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_qIdx(v_c_128_, v_r_129_, v_s_130_);
lean_dec(v_s_130_);
lean_dec(v_r_129_);
lean_dec_ref(v_c_128_);
return v_res_131_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bIdx(lean_object* v_c_132_, lean_object* v_s_133_){
_start:
{
lean_object* v___x_134_; lean_object* v___x_135_; lean_object* v___x_136_; lean_object* v___x_137_; lean_object* v___x_138_; lean_object* v___x_139_; lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___x_142_; 
v___x_134_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_o(v_c_132_);
v___x_135_ = lean_unsigned_to_nat(2u);
v___x_136_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_N(v_c_132_);
v___x_137_ = lean_nat_mul(v___x_135_, v___x_136_);
lean_dec(v___x_136_);
v___x_138_ = lean_nat_add(v___x_137_, v___x_135_);
lean_dec(v___x_137_);
v___x_139_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bsz(v_c_132_);
v___x_140_ = lean_nat_mul(v___x_139_, v_s_133_);
lean_dec(v___x_139_);
v___x_141_ = lean_nat_add(v___x_138_, v___x_140_);
lean_dec(v___x_140_);
lean_dec(v___x_138_);
v___x_142_ = lean_nat_add(v___x_134_, v___x_141_);
lean_dec(v___x_141_);
lean_dec(v___x_134_);
return v___x_142_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bIdx___boxed(lean_object* v_c_143_, lean_object* v_s_144_){
_start:
{
lean_object* v_res_145_; 
v_res_145_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bIdx(v_c_143_, v_s_144_);
lean_dec(v_s_144_);
lean_dec_ref(v_c_143_);
return v_res_145_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_stepOf(lean_object* v_c_146_, lean_object* v_k_147_){
_start:
{
lean_object* v___x_148_; lean_object* v___x_149_; lean_object* v___x_150_; lean_object* v___x_151_; 
v___x_148_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_o(v_c_146_);
v___x_149_ = lean_nat_sub(v_k_147_, v___x_148_);
lean_dec(v___x_148_);
v___x_150_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bsz(v_c_146_);
v___x_151_ = lean_nat_div(v___x_149_, v___x_150_);
lean_dec(v___x_150_);
lean_dec(v___x_149_);
return v___x_151_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_stepOf___boxed(lean_object* v_c_152_, lean_object* v_k_153_){
_start:
{
lean_object* v_res_154_; 
v_res_154_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_stepOf(v_c_152_, v_k_153_);
lean_dec(v_k_153_);
lean_dec_ref(v_c_152_);
return v_res_154_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_posOf(lean_object* v_c_155_, lean_object* v_k_156_){
_start:
{
lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___x_159_; lean_object* v___x_160_; 
v___x_157_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_o(v_c_155_);
v___x_158_ = lean_nat_sub(v_k_156_, v___x_157_);
lean_dec(v___x_157_);
v___x_159_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_bsz(v_c_155_);
v___x_160_ = lean_nat_mod(v___x_158_, v___x_159_);
lean_dec(v___x_159_);
lean_dec(v___x_158_);
return v___x_160_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_posOf___boxed(lean_object* v_c_161_, lean_object* v_k_162_){
_start:
{
lean_object* v_res_163_; 
v_res_163_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_posOf(v_c_161_, v_k_162_);
lean_dec(v_k_162_);
lean_dec_ref(v_c_161_);
return v_res_163_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_BatchLimit_Cfg_instDecidableIsW(lean_object* v_c_164_, lean_object* v_k_165_){
_start:
{
lean_object* v___x_166_; uint8_t v___x_167_; 
v___x_166_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_o(v_c_164_);
v___x_167_ = lean_nat_dec_le(v___x_166_, v_k_165_);
lean_dec(v___x_166_);
if (v___x_167_ == 0)
{
return v___x_167_;
}
else
{
lean_object* v___x_168_; lean_object* v___x_169_; uint8_t v___x_170_; 
v___x_168_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_posOf(v_c_164_, v_k_165_);
v___x_169_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_N(v_c_164_);
v___x_170_ = lean_nat_dec_eq(v___x_168_, v___x_169_);
if (v___x_170_ == 0)
{
lean_object* v___x_171_; lean_object* v___x_172_; lean_object* v___x_173_; uint8_t v___x_174_; 
v___x_171_ = lean_unsigned_to_nat(2u);
v___x_172_ = lean_nat_mul(v___x_171_, v___x_169_);
v___x_173_ = lean_nat_add(v___x_172_, v___x_171_);
lean_dec(v___x_172_);
v___x_174_ = lean_nat_dec_eq(v___x_168_, v___x_173_);
lean_dec(v___x_173_);
lean_dec(v___x_168_);
if (v___x_174_ == 0)
{
lean_dec(v___x_169_);
return v___x_174_;
}
else
{
lean_object* v___x_175_; uint8_t v___x_176_; 
v___x_175_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_stepOf(v_c_164_, v_k_165_);
v___x_176_ = lean_nat_dec_lt(v___x_175_, v___x_169_);
lean_dec(v___x_169_);
if (v___x_176_ == 0)
{
lean_dec(v___x_175_);
return v___x_176_;
}
else
{
lean_object* v_B_177_; lean_object* v___x_178_; uint8_t v___x_179_; 
v_B_177_ = lean_ctor_get(v_c_164_, 1);
v___x_178_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_ex(v_c_164_, v___x_175_);
lean_dec(v___x_175_);
v___x_179_ = lean_nat_dec_lt(v___x_178_, v_B_177_);
lean_dec(v___x_178_);
return v___x_179_;
}
}
}
else
{
lean_dec(v___x_169_);
lean_dec(v___x_168_);
return v___x_170_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_instDecidableIsW___boxed(lean_object* v_c_180_, lean_object* v_k_181_){
_start:
{
uint8_t v_res_182_; lean_object* v_r_183_; 
v_res_182_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_instDecidableIsW(v_c_180_, v_k_181_);
lean_dec(v_k_181_);
lean_dec_ref(v_c_180_);
v_r_183_ = lean_box(v_res_182_);
return v_r_183_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_tMat(lean_object* v_c_184_, lean_object* v_k_185_){
_start:
{
uint8_t v___x_186_; 
v___x_186_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_instDecidableIsW(v_c_184_, v_k_185_);
if (v___x_186_ == 0)
{
lean_object* v___x_187_; lean_object* v___x_188_; lean_object* v___x_189_; uint8_t v___x_190_; 
v___x_187_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_K(v_c_184_);
v___x_188_ = lean_unsigned_to_nat(1u);
v___x_189_ = lean_nat_add(v_k_185_, v___x_188_);
v___x_190_ = lean_nat_dec_le(v___x_189_, v___x_187_);
if (v___x_190_ == 0)
{
lean_dec(v___x_189_);
return v___x_187_;
}
else
{
lean_dec(v___x_187_);
return v___x_189_;
}
}
else
{
lean_object* v___x_191_; lean_object* v___x_192_; lean_object* v___x_193_; lean_object* v___x_194_; lean_object* v___x_195_; 
v___x_191_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_K(v_c_184_);
v___x_192_ = lean_unsigned_to_nat(1u);
v___x_193_ = lean_nat_add(v___x_191_, v___x_192_);
lean_dec(v___x_191_);
v___x_194_ = lean_unsigned_to_nat(0u);
v___x_195_ = lean_nat_mod(v___x_194_, v___x_193_);
lean_dec(v___x_193_);
return v___x_195_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_tMat___boxed(lean_object* v_c_196_, lean_object* v_k_197_){
_start:
{
lean_object* v_res_198_; 
v_res_198_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_tMat(v_c_196_, v_k_197_);
lean_dec(v_k_197_);
lean_dec_ref(v_c_196_);
return v_res_198_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_BatchLimit_Cfg_tTr(lean_object* v_c_199_, lean_object* v_k_200_){
_start:
{
lean_object* v___x_201_; uint8_t v___x_202_; 
v___x_201_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_o(v_c_199_);
v___x_202_ = lean_nat_dec_le(v___x_201_, v_k_200_);
lean_dec(v___x_201_);
if (v___x_202_ == 0)
{
return v___x_202_;
}
else
{
lean_object* v___x_203_; lean_object* v___x_204_; lean_object* v___x_205_; lean_object* v___x_206_; lean_object* v___x_207_; uint8_t v___x_208_; 
v___x_203_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_posOf(v_c_199_, v_k_200_);
v___x_204_ = lean_unsigned_to_nat(2u);
v___x_205_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_N(v_c_199_);
v___x_206_ = lean_nat_mul(v___x_204_, v___x_205_);
v___x_207_ = lean_nat_add(v___x_206_, v___x_204_);
lean_dec(v___x_206_);
v___x_208_ = lean_nat_dec_eq(v___x_203_, v___x_207_);
lean_dec(v___x_207_);
lean_dec(v___x_203_);
if (v___x_208_ == 0)
{
lean_dec(v___x_205_);
return v___x_208_;
}
else
{
lean_object* v___x_209_; uint8_t v___x_210_; 
v___x_209_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_stepOf(v_c_199_, v_k_200_);
v___x_210_ = lean_nat_dec_lt(v___x_209_, v___x_205_);
lean_dec(v___x_205_);
if (v___x_210_ == 0)
{
lean_dec(v___x_209_);
return v___x_210_;
}
else
{
lean_object* v_B_211_; lean_object* v___x_212_; uint8_t v___x_213_; 
v_B_211_ = lean_ctor_get(v_c_199_, 1);
v___x_212_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_ex(v_c_199_, v___x_209_);
lean_dec(v___x_209_);
v___x_213_ = lean_nat_dec_lt(v___x_212_, v_B_211_);
lean_dec(v___x_212_);
return v___x_213_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_tTr___boxed(lean_object* v_c_214_, lean_object* v_k_215_){
_start:
{
uint8_t v_res_216_; lean_object* v_r_217_; 
v_res_216_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_tTr(v_c_214_, v_k_215_);
lean_dec(v_k_215_);
lean_dec_ref(v_c_214_);
v_r_217_ = lean_box(v_res_216_);
return v_r_217_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_Defs(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
