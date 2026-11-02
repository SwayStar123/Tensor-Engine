// Lean compiler output
// Module: TensorEngine.Proofs.AdamBatch.Defs
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.AdamBatch.Net public import TensorEngine.Proofs.Programs.Adam.Defs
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lean_nat_div(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___redArg___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___redArg___lam__0___boxed(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___redArg___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_sI(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_sI___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_fI(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_fI___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_oI(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_oI___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_bI(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_bI___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_eF(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_eF___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_eO(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_eO___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_eB(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_eB___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_K(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_K___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AdamBatch_instDecidableIsW(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_instDecidableIsW___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_aMat(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_aMat___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AdamBatch_aTr(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_aTr___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_tOf(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_tOf___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_bOf(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_bOf___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_h1of___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_h1of(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_d1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_d1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamBatch_Defs_0__TensorEngine_Programs_AdamBatch_hh_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamBatch_Defs_0__TensorEngine_Programs_AdamBatch_hh_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamBatch_Defs_0__TensorEngine_Programs_AdamBatch_hh_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamBatch_Defs_0__TensorEngine_Programs_AdamBatch_hh_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_h2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_h2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___redArg___lam__0(lean_object* v_x_1_){
_start:
{
lean_object* v___x_2_; 
v___x_2_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_2_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___redArg___lam__0___boxed(lean_object* v_x_3_){
_start:
{
lean_object* v_res_4_; 
v_res_4_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___redArg___lam__0(v_x_3_);
lean_dec(v_x_3_);
return v_res_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___redArg(lean_object* v_c_6_){
_start:
{
lean_object* v_act_7_; lean_object* v_dact_8_; lean_object* v_00_u03b7_9_; lean_object* v_00_u03b2_u2081_10_; lean_object* v_00_u03b2_u2082_11_; lean_object* v_00_u03b5_12_; lean_object* v___f_13_; lean_object* v___x_14_; 
v_act_7_ = lean_ctor_get(v_c_6_, 1);
v_dact_8_ = lean_ctor_get(v_c_6_, 2);
v_00_u03b7_9_ = lean_ctor_get(v_c_6_, 5);
v_00_u03b2_u2081_10_ = lean_ctor_get(v_c_6_, 6);
v_00_u03b2_u2082_11_ = lean_ctor_get(v_c_6_, 7);
v_00_u03b5_12_ = lean_ctor_get(v_c_6_, 8);
v___f_13_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___redArg___closed__0));
lean_inc(v_00_u03b5_12_);
lean_inc(v_00_u03b2_u2082_11_);
lean_inc(v_00_u03b2_u2081_10_);
lean_inc(v_00_u03b7_9_);
lean_inc(v_dact_8_);
lean_inc(v_act_7_);
v___x_14_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v___x_14_, 0, v_act_7_);
lean_ctor_set(v___x_14_, 1, v_dact_8_);
lean_ctor_set(v___x_14_, 2, v___f_13_);
lean_ctor_set(v___x_14_, 3, v_00_u03b7_9_);
lean_ctor_set(v___x_14_, 4, v_00_u03b2_u2081_10_);
lean_ctor_set(v___x_14_, 5, v_00_u03b2_u2082_11_);
lean_ctor_set(v___x_14_, 6, v_00_u03b5_12_);
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___redArg___boxed(lean_object* v_c_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___redArg(v_c_15_);
lean_dec_ref(v_c_15_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad(lean_object* v_d_17_, lean_object* v_c_18_){
_start:
{
lean_object* v___x_19_; 
v___x_19_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___redArg(v_c_18_);
return v___x_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad___boxed(lean_object* v_d_20_, lean_object* v_c_21_){
_start:
{
lean_object* v_res_22_; 
v_res_22_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_Cfg_ad(v_d_20_, v_c_21_);
lean_dec_ref(v_c_21_);
lean_dec(v_d_20_);
return v_res_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_sI(lean_object* v_B_23_, lean_object* v_d_24_, lean_object* v_t_25_){
_start:
{
lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; 
v___x_26_ = lean_unsigned_to_nat(1u);
v___x_27_ = lean_nat_add(v_d_24_, v___x_26_);
v___x_28_ = lean_unsigned_to_nat(3u);
v___x_29_ = lean_nat_mul(v_t_25_, v_B_23_);
v___x_30_ = lean_nat_mul(v___x_28_, v___x_29_);
lean_dec(v___x_29_);
v___x_31_ = lean_nat_add(v___x_27_, v___x_30_);
lean_dec(v___x_30_);
lean_dec(v___x_27_);
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_sI___boxed(lean_object* v_B_32_, lean_object* v_d_33_, lean_object* v_t_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_sI(v_B_32_, v_d_33_, v_t_34_);
lean_dec(v_t_34_);
lean_dec(v_d_33_);
lean_dec(v_B_32_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_fI(lean_object* v_B_36_, lean_object* v_d_37_, lean_object* v_t_38_, lean_object* v_b_39_){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___x_44_; lean_object* v___x_45_; lean_object* v___x_46_; 
v___x_40_ = lean_unsigned_to_nat(1u);
v___x_41_ = lean_nat_add(v_d_37_, v___x_40_);
v___x_42_ = lean_unsigned_to_nat(3u);
v___x_43_ = lean_nat_mul(v_t_38_, v_B_36_);
v___x_44_ = lean_nat_add(v___x_43_, v_b_39_);
lean_dec(v___x_43_);
v___x_45_ = lean_nat_mul(v___x_42_, v___x_44_);
lean_dec(v___x_44_);
v___x_46_ = lean_nat_add(v___x_41_, v___x_45_);
lean_dec(v___x_45_);
lean_dec(v___x_41_);
return v___x_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_fI___boxed(lean_object* v_B_47_, lean_object* v_d_48_, lean_object* v_t_49_, lean_object* v_b_50_){
_start:
{
lean_object* v_res_51_; 
v_res_51_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_fI(v_B_47_, v_d_48_, v_t_49_, v_b_50_);
lean_dec(v_b_50_);
lean_dec(v_t_49_);
lean_dec(v_d_48_);
lean_dec(v_B_47_);
return v_res_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_oI(lean_object* v_B_52_, lean_object* v_d_53_, lean_object* v_t_54_, lean_object* v_b_55_){
_start:
{
lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; lean_object* v___x_63_; 
v___x_56_ = lean_unsigned_to_nat(1u);
v___x_57_ = lean_nat_add(v_d_53_, v___x_56_);
v___x_58_ = lean_unsigned_to_nat(3u);
v___x_59_ = lean_nat_mul(v_t_54_, v_B_52_);
v___x_60_ = lean_nat_add(v___x_59_, v_b_55_);
lean_dec(v___x_59_);
v___x_61_ = lean_nat_mul(v___x_58_, v___x_60_);
lean_dec(v___x_60_);
v___x_62_ = lean_nat_add(v___x_57_, v___x_61_);
lean_dec(v___x_61_);
lean_dec(v___x_57_);
v___x_63_ = lean_nat_add(v___x_62_, v___x_56_);
lean_dec(v___x_62_);
return v___x_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_oI___boxed(lean_object* v_B_64_, lean_object* v_d_65_, lean_object* v_t_66_, lean_object* v_b_67_){
_start:
{
lean_object* v_res_68_; 
v_res_68_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_oI(v_B_64_, v_d_65_, v_t_66_, v_b_67_);
lean_dec(v_b_67_);
lean_dec(v_t_66_);
lean_dec(v_d_65_);
lean_dec(v_B_64_);
return v_res_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_bI(lean_object* v_B_69_, lean_object* v_d_70_, lean_object* v_t_71_, lean_object* v_b_72_){
_start:
{
lean_object* v___x_73_; lean_object* v___x_74_; lean_object* v___x_75_; lean_object* v___x_76_; lean_object* v___x_77_; lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; 
v___x_73_ = lean_unsigned_to_nat(1u);
v___x_74_ = lean_nat_add(v_d_70_, v___x_73_);
v___x_75_ = lean_unsigned_to_nat(3u);
v___x_76_ = lean_nat_mul(v_t_71_, v_B_69_);
v___x_77_ = lean_nat_add(v___x_76_, v_b_72_);
lean_dec(v___x_76_);
v___x_78_ = lean_nat_mul(v___x_75_, v___x_77_);
lean_dec(v___x_77_);
v___x_79_ = lean_nat_add(v___x_74_, v___x_78_);
lean_dec(v___x_78_);
lean_dec(v___x_74_);
v___x_80_ = lean_unsigned_to_nat(2u);
v___x_81_ = lean_nat_add(v___x_79_, v___x_80_);
lean_dec(v___x_79_);
return v___x_81_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_bI___boxed(lean_object* v_B_82_, lean_object* v_d_83_, lean_object* v_t_84_, lean_object* v_b_85_){
_start:
{
lean_object* v_res_86_; 
v_res_86_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_bI(v_B_82_, v_d_83_, v_t_84_, v_b_85_);
lean_dec(v_b_85_);
lean_dec(v_t_84_);
lean_dec(v_d_83_);
lean_dec(v_B_82_);
return v_res_86_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_eF(lean_object* v_B_87_, lean_object* v_t_88_, lean_object* v_b_89_){
_start:
{
lean_object* v___x_90_; lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___x_93_; 
v___x_90_ = lean_unsigned_to_nat(3u);
v___x_91_ = lean_nat_mul(v_t_88_, v_B_87_);
v___x_92_ = lean_nat_add(v___x_91_, v_b_89_);
lean_dec(v___x_91_);
v___x_93_ = lean_nat_mul(v___x_90_, v___x_92_);
lean_dec(v___x_92_);
return v___x_93_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_eF___boxed(lean_object* v_B_94_, lean_object* v_t_95_, lean_object* v_b_96_){
_start:
{
lean_object* v_res_97_; 
v_res_97_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_eF(v_B_94_, v_t_95_, v_b_96_);
lean_dec(v_b_96_);
lean_dec(v_t_95_);
lean_dec(v_B_94_);
return v_res_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_eO(lean_object* v_B_98_, lean_object* v_t_99_, lean_object* v_b_100_){
_start:
{
lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; lean_object* v___x_106_; 
v___x_101_ = lean_unsigned_to_nat(3u);
v___x_102_ = lean_nat_mul(v_t_99_, v_B_98_);
v___x_103_ = lean_nat_add(v___x_102_, v_b_100_);
lean_dec(v___x_102_);
v___x_104_ = lean_nat_mul(v___x_101_, v___x_103_);
lean_dec(v___x_103_);
v___x_105_ = lean_unsigned_to_nat(1u);
v___x_106_ = lean_nat_add(v___x_104_, v___x_105_);
lean_dec(v___x_104_);
return v___x_106_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_eO___boxed(lean_object* v_B_107_, lean_object* v_t_108_, lean_object* v_b_109_){
_start:
{
lean_object* v_res_110_; 
v_res_110_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_eO(v_B_107_, v_t_108_, v_b_109_);
lean_dec(v_b_109_);
lean_dec(v_t_108_);
lean_dec(v_B_107_);
return v_res_110_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_eB(lean_object* v_B_111_, lean_object* v_t_112_, lean_object* v_b_113_){
_start:
{
lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; lean_object* v___x_119_; 
v___x_114_ = lean_unsigned_to_nat(3u);
v___x_115_ = lean_nat_mul(v_t_112_, v_B_111_);
v___x_116_ = lean_nat_add(v___x_115_, v_b_113_);
lean_dec(v___x_115_);
v___x_117_ = lean_nat_mul(v___x_114_, v___x_116_);
lean_dec(v___x_116_);
v___x_118_ = lean_unsigned_to_nat(2u);
v___x_119_ = lean_nat_add(v___x_117_, v___x_118_);
lean_dec(v___x_117_);
return v___x_119_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_eB___boxed(lean_object* v_B_120_, lean_object* v_t_121_, lean_object* v_b_122_){
_start:
{
lean_object* v_res_123_; 
v_res_123_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_eB(v_B_120_, v_t_121_, v_b_122_);
lean_dec(v_b_122_);
lean_dec(v_t_121_);
lean_dec(v_B_120_);
return v_res_123_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_K(lean_object* v_B_124_, lean_object* v_d_125_, lean_object* v_T_126_){
_start:
{
lean_object* v___x_127_; lean_object* v___x_128_; lean_object* v___x_129_; lean_object* v___x_130_; lean_object* v___x_131_; lean_object* v___x_132_; lean_object* v___x_133_; 
v___x_127_ = lean_unsigned_to_nat(1u);
v___x_128_ = lean_nat_add(v_d_125_, v___x_127_);
v___x_129_ = lean_unsigned_to_nat(3u);
v___x_130_ = lean_nat_add(v_T_126_, v___x_127_);
v___x_131_ = lean_nat_mul(v___x_130_, v_B_124_);
lean_dec(v___x_130_);
v___x_132_ = lean_nat_mul(v___x_129_, v___x_131_);
lean_dec(v___x_131_);
v___x_133_ = lean_nat_add(v___x_128_, v___x_132_);
lean_dec(v___x_132_);
lean_dec(v___x_128_);
return v___x_133_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_K___boxed(lean_object* v_B_134_, lean_object* v_d_135_, lean_object* v_T_136_){
_start:
{
lean_object* v_res_137_; 
v_res_137_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_K(v_B_134_, v_d_135_, v_T_136_);
lean_dec(v_T_136_);
lean_dec(v_d_135_);
lean_dec(v_B_134_);
return v_res_137_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AdamBatch_instDecidableIsW(lean_object* v_d_138_, lean_object* v_k_139_){
_start:
{
lean_object* v___x_140_; lean_object* v___x_141_; uint8_t v___x_142_; 
v___x_140_ = lean_unsigned_to_nat(1u);
v___x_141_ = lean_nat_add(v_d_138_, v___x_140_);
v___x_142_ = lean_nat_dec_le(v___x_141_, v_k_139_);
if (v___x_142_ == 0)
{
lean_dec(v___x_141_);
return v___x_142_;
}
else
{
lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; uint8_t v___x_146_; 
v___x_143_ = lean_nat_sub(v_k_139_, v___x_141_);
lean_dec(v___x_141_);
v___x_144_ = lean_unsigned_to_nat(3u);
v___x_145_ = lean_nat_mod(v___x_143_, v___x_144_);
lean_dec(v___x_143_);
v___x_146_ = lean_nat_dec_eq(v___x_145_, v___x_140_);
lean_dec(v___x_145_);
if (v___x_146_ == 0)
{
return v___x_142_;
}
else
{
uint8_t v___x_147_; 
v___x_147_ = 0;
return v___x_147_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_instDecidableIsW___boxed(lean_object* v_d_148_, lean_object* v_k_149_){
_start:
{
uint8_t v_res_150_; lean_object* v_r_151_; 
v_res_150_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_instDecidableIsW(v_d_148_, v_k_149_);
lean_dec(v_k_149_);
lean_dec(v_d_148_);
v_r_151_ = lean_box(v_res_150_);
return v_r_151_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_aMat(lean_object* v_B_152_, lean_object* v_d_153_, lean_object* v_T_154_, lean_object* v_k_155_){
_start:
{
uint8_t v___x_156_; 
v___x_156_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_instDecidableIsW(v_d_153_, v_k_155_);
if (v___x_156_ == 0)
{
lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___x_159_; uint8_t v___x_160_; 
v___x_157_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_K(v_B_152_, v_d_153_, v_T_154_);
v___x_158_ = lean_unsigned_to_nat(1u);
v___x_159_ = lean_nat_add(v_k_155_, v___x_158_);
v___x_160_ = lean_nat_dec_le(v___x_159_, v___x_157_);
if (v___x_160_ == 0)
{
lean_dec(v___x_159_);
return v___x_157_;
}
else
{
lean_dec(v___x_157_);
return v___x_159_;
}
}
else
{
lean_object* v___x_161_; lean_object* v___x_162_; lean_object* v___x_163_; lean_object* v___x_164_; lean_object* v___x_165_; 
v___x_161_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_K(v_B_152_, v_d_153_, v_T_154_);
v___x_162_ = lean_unsigned_to_nat(1u);
v___x_163_ = lean_nat_add(v___x_161_, v___x_162_);
lean_dec(v___x_161_);
v___x_164_ = lean_unsigned_to_nat(0u);
v___x_165_ = lean_nat_mod(v___x_164_, v___x_163_);
lean_dec(v___x_163_);
return v___x_165_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_aMat___boxed(lean_object* v_B_166_, lean_object* v_d_167_, lean_object* v_T_168_, lean_object* v_k_169_){
_start:
{
lean_object* v_res_170_; 
v_res_170_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_aMat(v_B_166_, v_d_167_, v_T_168_, v_k_169_);
lean_dec(v_k_169_);
lean_dec(v_T_168_);
lean_dec(v_d_167_);
lean_dec(v_B_166_);
return v_res_170_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AdamBatch_aTr(lean_object* v_d_171_, lean_object* v_k_172_){
_start:
{
lean_object* v___x_173_; lean_object* v___x_174_; uint8_t v___x_175_; 
v___x_173_ = lean_unsigned_to_nat(1u);
v___x_174_ = lean_nat_add(v_d_171_, v___x_173_);
v___x_175_ = lean_nat_dec_le(v___x_174_, v_k_172_);
if (v___x_175_ == 0)
{
lean_dec(v___x_174_);
return v___x_175_;
}
else
{
lean_object* v___x_176_; lean_object* v___x_177_; lean_object* v___x_178_; lean_object* v___x_179_; uint8_t v___x_180_; 
v___x_176_ = lean_nat_sub(v_k_172_, v___x_174_);
lean_dec(v___x_174_);
v___x_177_ = lean_unsigned_to_nat(3u);
v___x_178_ = lean_nat_mod(v___x_176_, v___x_177_);
lean_dec(v___x_176_);
v___x_179_ = lean_unsigned_to_nat(2u);
v___x_180_ = lean_nat_dec_eq(v___x_178_, v___x_179_);
lean_dec(v___x_178_);
return v___x_180_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_aTr___boxed(lean_object* v_d_181_, lean_object* v_k_182_){
_start:
{
uint8_t v_res_183_; lean_object* v_r_184_; 
v_res_183_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_aTr(v_d_181_, v_k_182_);
lean_dec(v_k_182_);
lean_dec(v_d_181_);
v_r_184_ = lean_box(v_res_183_);
return v_r_184_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_tOf(lean_object* v_B_185_, lean_object* v_p_186_){
_start:
{
lean_object* v___x_187_; 
v___x_187_ = lean_nat_div(v_p_186_, v_B_185_);
return v___x_187_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_tOf___boxed(lean_object* v_B_188_, lean_object* v_p_189_){
_start:
{
lean_object* v_res_190_; 
v_res_190_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_tOf(v_B_188_, v_p_189_);
lean_dec(v_p_189_);
lean_dec(v_B_188_);
return v_res_190_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_bOf(lean_object* v_B_191_, lean_object* v_p_192_){
_start:
{
lean_object* v___x_193_; 
v___x_193_ = lean_nat_mod(v_p_192_, v_B_191_);
return v___x_193_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_bOf___boxed(lean_object* v_B_194_, lean_object* v_p_195_){
_start:
{
lean_object* v_res_196_; 
v_res_196_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_bOf(v_B_194_, v_p_195_);
lean_dec(v_p_195_);
lean_dec(v_B_194_);
return v_res_196_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_h1of___lam__0(lean_object* v_c_197_, lean_object* v_b_198_, lean_object* v_w_199_, lean_object* v_j_200_){
_start:
{
lean_object* v_xs_201_; lean_object* v___x_202_; lean_object* v___x_203_; lean_object* v___f_204_; 
v_xs_201_ = lean_ctor_get(v_c_197_, 4);
lean_inc(v_xs_201_);
lean_dec_ref(v_c_197_);
lean_inc(v_j_200_);
v___x_202_ = lean_apply_2(v_xs_201_, v_b_198_, v_j_200_);
v___x_203_ = lean_apply_1(v_w_199_, v_j_200_);
v___f_204_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_204_, 0, v___x_202_);
lean_closure_set(v___f_204_, 1, v___x_203_);
return v___f_204_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_h1of(lean_object* v_d_205_, lean_object* v_c_206_, lean_object* v_w_207_, lean_object* v_b_208_){
_start:
{
lean_object* v___f_209_; lean_object* v___x_210_; lean_object* v___x_211_; 
v___f_209_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamBatch_h1of___lam__0), 4, 3);
lean_closure_set(v___f_209_, 0, v_c_206_);
lean_closure_set(v___f_209_, 1, v_b_208_);
lean_closure_set(v___f_209_, 2, v_w_207_);
v___x_210_ = l_List_finRange(v_d_205_);
v___x_211_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_210_, v___f_209_);
return v___x_211_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_d1(lean_object* v_d_212_, lean_object* v_c_213_, lean_object* v_u_214_, lean_object* v_z_215_, lean_object* v_s_216_, lean_object* v_b_217_){
_start:
{
lean_object* v_B_218_; lean_object* v_00_u03b7_219_; lean_object* v___x_220_; lean_object* v___x_221_; lean_object* v___x_222_; lean_object* v___x_223_; lean_object* v___f_224_; lean_object* v___f_225_; lean_object* v___f_226_; 
v_B_218_ = lean_ctor_get(v_c_213_, 0);
lean_inc(v_B_218_);
v_00_u03b7_219_ = lean_ctor_get(v_c_213_, 5);
lean_inc(v_00_u03b7_219_);
lean_dec_ref(v_c_213_);
v___x_220_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_bI(v_B_218_, v_d_212_, v_s_216_, v_b_217_);
v___x_221_ = lean_apply_1(v_u_214_, v___x_220_);
v___x_222_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_eB(v_B_218_, v_s_216_, v_b_217_);
lean_dec(v_B_218_);
v___x_223_ = lean_apply_1(v_z_215_, v___x_222_);
v___f_224_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_224_, 0, v_00_u03b7_219_);
lean_closure_set(v___f_224_, 1, v___x_223_);
v___f_225_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_225_, 0, v___f_224_);
v___f_226_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_226_, 0, v___x_221_);
lean_closure_set(v___f_226_, 1, v___f_225_);
return v___f_226_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_d1___boxed(lean_object* v_d_227_, lean_object* v_c_228_, lean_object* v_u_229_, lean_object* v_z_230_, lean_object* v_s_231_, lean_object* v_b_232_){
_start:
{
lean_object* v_res_233_; 
v_res_233_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_d1(v_d_227_, v_c_228_, v_u_229_, v_z_230_, v_s_231_, v_b_232_);
lean_dec(v_b_232_);
lean_dec(v_s_231_);
lean_dec(v_d_227_);
return v_res_233_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamBatch_Defs_0__TensorEngine_Programs_AdamBatch_hh_match__1_splitter___redArg(lean_object* v_x_234_, lean_object* v_h__1_235_, lean_object* v_h__2_236_){
_start:
{
lean_object* v_zero_237_; uint8_t v_isZero_238_; 
v_zero_237_ = lean_unsigned_to_nat(0u);
v_isZero_238_ = lean_nat_dec_eq(v_x_234_, v_zero_237_);
if (v_isZero_238_ == 1)
{
lean_object* v___x_239_; lean_object* v___x_240_; 
lean_dec(v_h__2_236_);
v___x_239_ = lean_box(0);
v___x_240_ = lean_apply_1(v_h__1_235_, v___x_239_);
return v___x_240_;
}
else
{
lean_object* v_one_241_; lean_object* v_n_242_; lean_object* v___x_243_; 
lean_dec(v_h__1_235_);
v_one_241_ = lean_unsigned_to_nat(1u);
v_n_242_ = lean_nat_sub(v_x_234_, v_one_241_);
v___x_243_ = lean_apply_1(v_h__2_236_, v_n_242_);
return v___x_243_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamBatch_Defs_0__TensorEngine_Programs_AdamBatch_hh_match__1_splitter___redArg___boxed(lean_object* v_x_244_, lean_object* v_h__1_245_, lean_object* v_h__2_246_){
_start:
{
lean_object* v_res_247_; 
v_res_247_ = lp_TensorEngine___private_TensorEngine_Proofs_AdamBatch_Defs_0__TensorEngine_Programs_AdamBatch_hh_match__1_splitter___redArg(v_x_244_, v_h__1_245_, v_h__2_246_);
lean_dec(v_x_244_);
return v_res_247_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamBatch_Defs_0__TensorEngine_Programs_AdamBatch_hh_match__1_splitter(lean_object* v_motive_248_, lean_object* v_x_249_, lean_object* v_h__1_250_, lean_object* v_h__2_251_){
_start:
{
lean_object* v_zero_252_; uint8_t v_isZero_253_; 
v_zero_252_ = lean_unsigned_to_nat(0u);
v_isZero_253_ = lean_nat_dec_eq(v_x_249_, v_zero_252_);
if (v_isZero_253_ == 1)
{
lean_object* v___x_254_; lean_object* v___x_255_; 
lean_dec(v_h__2_251_);
v___x_254_ = lean_box(0);
v___x_255_ = lean_apply_1(v_h__1_250_, v___x_254_);
return v___x_255_;
}
else
{
lean_object* v_one_256_; lean_object* v_n_257_; lean_object* v___x_258_; 
lean_dec(v_h__1_250_);
v_one_256_ = lean_unsigned_to_nat(1u);
v_n_257_ = lean_nat_sub(v_x_249_, v_one_256_);
v___x_258_ = lean_apply_1(v_h__2_251_, v_n_257_);
return v___x_258_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamBatch_Defs_0__TensorEngine_Programs_AdamBatch_hh_match__1_splitter___boxed(lean_object* v_motive_259_, lean_object* v_x_260_, lean_object* v_h__1_261_, lean_object* v_h__2_262_){
_start:
{
lean_object* v_res_263_; 
v_res_263_ = lp_TensorEngine___private_TensorEngine_Proofs_AdamBatch_Defs_0__TensorEngine_Programs_AdamBatch_hh_match__1_splitter(v_motive_259_, v_x_260_, v_h__1_261_, v_h__2_262_);
lean_dec(v_x_260_);
return v_res_263_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_h2(lean_object* v_d_264_, lean_object* v_c_265_, lean_object* v_u_266_, lean_object* v_z_267_, lean_object* v_t_268_, lean_object* v_b_269_){
_start:
{
lean_object* v_B_270_; lean_object* v_00_u03b7_271_; lean_object* v___x_272_; lean_object* v___x_273_; lean_object* v___x_274_; lean_object* v___x_275_; lean_object* v___f_276_; lean_object* v___f_277_; lean_object* v___f_278_; 
v_B_270_ = lean_ctor_get(v_c_265_, 0);
lean_inc(v_B_270_);
v_00_u03b7_271_ = lean_ctor_get(v_c_265_, 5);
lean_inc(v_00_u03b7_271_);
lean_dec_ref(v_c_265_);
v___x_272_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_fI(v_B_270_, v_d_264_, v_t_268_, v_b_269_);
v___x_273_ = lean_apply_1(v_u_266_, v___x_272_);
v___x_274_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_eF(v_B_270_, v_t_268_, v_b_269_);
lean_dec(v_B_270_);
v___x_275_ = lean_apply_1(v_z_267_, v___x_274_);
v___f_276_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_276_, 0, v_00_u03b7_271_);
lean_closure_set(v___f_276_, 1, v___x_275_);
v___f_277_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_277_, 0, v___f_276_);
v___f_278_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_278_, 0, v___x_273_);
lean_closure_set(v___f_278_, 1, v___f_277_);
return v___f_278_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_h2___boxed(lean_object* v_d_279_, lean_object* v_c_280_, lean_object* v_u_281_, lean_object* v_z_282_, lean_object* v_t_283_, lean_object* v_b_284_){
_start:
{
lean_object* v_res_285_; 
v_res_285_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_h2(v_d_279_, v_c_280_, v_u_281_, v_z_282_, v_t_283_, v_b_284_);
lean_dec(v_b_284_);
lean_dec(v_t_283_);
lean_dec(v_d_279_);
return v_res_285_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_Net(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_Defs(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_Net(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
