// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.TrainExec
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Blocks.TrainWit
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
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* lp_mathlib_Equiv_symm___redArg(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_rowsFlat___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Fin_addCases___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hv___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hv(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hv___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mg___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqW___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqW(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqW___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqE___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqE(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqE___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_exW0___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_exW0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainExec_0__TensorEngine_Blocks_momSeq_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainExec_0__TensorEngine_Blocks_momSeq_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainExec_0__TensorEngine_Blocks_momSeq_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainExec_0__TensorEngine_Blocks_momSeq_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_tsVec___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_tsVec___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_tsVec___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_tsVec___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_tsVec(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hv___redArg(lean_object* v_dh_1_, lean_object* v_v_2_, lean_object* v_j_3_, lean_object* v_c_4_){
_start:
{
lean_object* v___x_5_; lean_object* v_toFun_6_; lean_object* v___x_8_; uint8_t v_isShared_9_; uint8_t v_isSharedCheck_15_; 
v___x_5_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_1_);
v_toFun_6_ = lean_ctor_get(v___x_5_, 0);
v_isSharedCheck_15_ = !lean_is_exclusive(v___x_5_);
if (v_isSharedCheck_15_ == 0)
{
lean_object* v_unused_16_; 
v_unused_16_ = lean_ctor_get(v___x_5_, 1);
lean_dec(v_unused_16_);
v___x_8_ = v___x_5_;
v_isShared_9_ = v_isSharedCheck_15_;
goto v_resetjp_7_;
}
else
{
lean_inc(v_toFun_6_);
lean_dec(v___x_5_);
v___x_8_ = lean_box(0);
v_isShared_9_ = v_isSharedCheck_15_;
goto v_resetjp_7_;
}
v_resetjp_7_:
{
lean_object* v___x_11_; 
if (v_isShared_9_ == 0)
{
lean_ctor_set(v___x_8_, 1, v_c_4_);
lean_ctor_set(v___x_8_, 0, v_j_3_);
v___x_11_ = v___x_8_;
goto v_reusejp_10_;
}
else
{
lean_object* v_reuseFailAlloc_14_; 
v_reuseFailAlloc_14_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_14_, 0, v_j_3_);
lean_ctor_set(v_reuseFailAlloc_14_, 1, v_c_4_);
v___x_11_ = v_reuseFailAlloc_14_;
goto v_reusejp_10_;
}
v_reusejp_10_:
{
lean_object* v___x_12_; lean_object* v___x_13_; 
v___x_12_ = lean_apply_1(v_toFun_6_, v___x_11_);
v___x_13_ = lean_apply_1(v_v_2_, v___x_12_);
return v___x_13_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hv(lean_object* v_m_17_, lean_object* v_dh_18_, lean_object* v_v_19_, lean_object* v_j_20_, lean_object* v_c_21_){
_start:
{
lean_object* v___x_22_; 
v___x_22_ = lp_TensorEngine_TensorEngine_Blocks_hv___redArg(v_dh_18_, v_v_19_, v_j_20_, v_c_21_);
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hv___boxed(lean_object* v_m_23_, lean_object* v_dh_24_, lean_object* v_v_25_, lean_object* v_j_26_, lean_object* v_c_27_){
_start:
{
lean_object* v_res_28_; 
v_res_28_ = lp_TensorEngine_TensorEngine_Blocks_hv(v_m_23_, v_dh_24_, v_v_25_, v_j_26_, v_c_27_);
lean_dec(v_m_23_);
return v_res_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mg___redArg(lean_object* v_dh_29_, lean_object* v_h_30_, lean_object* v_i_31_){
_start:
{
lean_object* v___x_32_; lean_object* v___x_33_; lean_object* v_toFun_34_; lean_object* v___x_35_; lean_object* v_fst_36_; lean_object* v_snd_37_; lean_object* v___x_38_; 
v___x_32_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_29_);
v___x_33_ = lp_mathlib_Equiv_symm___redArg(v___x_32_);
v_toFun_34_ = lean_ctor_get(v___x_33_, 0);
lean_inc(v_toFun_34_);
lean_dec_ref(v___x_33_);
v___x_35_ = lean_apply_1(v_toFun_34_, v_i_31_);
v_fst_36_ = lean_ctor_get(v___x_35_, 0);
lean_inc(v_fst_36_);
v_snd_37_ = lean_ctor_get(v___x_35_, 1);
lean_inc(v_snd_37_);
lean_dec_ref(v___x_35_);
v___x_38_ = lean_apply_2(v_h_30_, v_fst_36_, v_snd_37_);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mg(lean_object* v_m_39_, lean_object* v_dh_40_, lean_object* v_h_41_, lean_object* v_i_42_){
_start:
{
lean_object* v___x_43_; 
v___x_43_ = lp_TensorEngine_TensorEngine_Blocks_mg___redArg(v_dh_40_, v_h_41_, v_i_42_);
return v___x_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mg___boxed(lean_object* v_m_44_, lean_object* v_dh_45_, lean_object* v_h_46_, lean_object* v_i_47_){
_start:
{
lean_object* v_res_48_; 
v_res_48_ = lp_TensorEngine_TensorEngine_Blocks_mg(v_m_44_, v_dh_45_, v_h_46_, v_i_47_);
lean_dec(v_m_44_);
return v_res_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqW___redArg(lean_object* v_Wd_49_, lean_object* v_w_50_, lean_object* v_i_51_, lean_object* v_i_x27_52_){
_start:
{
lean_object* v___x_53_; lean_object* v___x_54_; lean_object* v___x_55_; 
v___x_53_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_53_, 0, v_i_51_);
lean_ctor_set(v___x_53_, 1, v_i_x27_52_);
v___x_54_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_54_, 0, v_w_50_);
lean_ctor_set(v___x_54_, 1, v___x_53_);
v___x_55_ = lean_apply_1(v_Wd_49_, v___x_54_);
return v___x_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqW(lean_object* v_S_56_, lean_object* v_dh_57_, lean_object* v_hdh_58_, lean_object* v_m_59_, lean_object* v_Wd_60_, lean_object* v_w_61_, lean_object* v_hw_62_, lean_object* v_i_63_, lean_object* v_i_x27_64_){
_start:
{
lean_object* v___x_65_; 
v___x_65_ = lp_TensorEngine_TensorEngine_Blocks_sqW___redArg(v_Wd_60_, v_w_61_, v_i_63_, v_i_x27_64_);
return v___x_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqW___boxed(lean_object* v_S_66_, lean_object* v_dh_67_, lean_object* v_hdh_68_, lean_object* v_m_69_, lean_object* v_Wd_70_, lean_object* v_w_71_, lean_object* v_hw_72_, lean_object* v_i_73_, lean_object* v_i_x27_74_){
_start:
{
lean_object* v_res_75_; 
v_res_75_ = lp_TensorEngine_TensorEngine_Blocks_sqW(v_S_66_, v_dh_67_, v_hdh_68_, v_m_69_, v_Wd_70_, v_w_71_, v_hw_72_, v_i_73_, v_i_x27_74_);
lean_dec(v_m_69_);
lean_dec(v_dh_67_);
lean_dec(v_S_66_);
return v_res_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqE___redArg(lean_object* v_Wd_76_, lean_object* v_p_77_, lean_object* v_i_78_, lean_object* v_j_x27_79_){
_start:
{
lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___x_82_; 
v___x_80_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_80_, 0, v_i_78_);
lean_ctor_set(v___x_80_, 1, v_j_x27_79_);
v___x_81_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_81_, 0, v_p_77_);
lean_ctor_set(v___x_81_, 1, v___x_80_);
v___x_82_ = lean_apply_1(v_Wd_76_, v___x_81_);
return v___x_82_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqE(lean_object* v_S_83_, lean_object* v_dh_84_, lean_object* v_hdh_85_, lean_object* v_m_86_, lean_object* v_Wd_87_, lean_object* v_p_88_, lean_object* v_i_89_, lean_object* v_j_x27_90_){
_start:
{
lean_object* v___x_91_; 
v___x_91_ = lp_TensorEngine_TensorEngine_Blocks_sqE___redArg(v_Wd_87_, v_p_88_, v_i_89_, v_j_x27_90_);
return v___x_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqE___boxed(lean_object* v_S_92_, lean_object* v_dh_93_, lean_object* v_hdh_94_, lean_object* v_m_95_, lean_object* v_Wd_96_, lean_object* v_p_97_, lean_object* v_i_98_, lean_object* v_j_x27_99_){
_start:
{
lean_object* v_res_100_; 
v_res_100_ = lp_TensorEngine_TensorEngine_Blocks_sqE(v_S_92_, v_dh_93_, v_hdh_94_, v_m_95_, v_Wd_96_, v_p_97_, v_i_98_, v_j_x27_99_);
lean_dec(v_m_95_);
lean_dec(v_dh_93_);
lean_dec(v_S_92_);
return v_res_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_exW0___redArg(lean_object* v_S_101_, lean_object* v_dh_102_, lean_object* v_m_103_, lean_object* v_Wd_104_){
_start:
{
lean_object* v___x_105_; lean_object* v___x_106_; lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___x_112_; lean_object* v___x_113_; lean_object* v___x_114_; lean_object* v___x_115_; 
lean_inc_n(v_Wd_104_, 3);
lean_inc_n(v_m_103_, 3);
lean_inc_n(v_dh_102_, 3);
lean_inc_n(v_S_101_, 4);
v___x_105_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_sqW___boxed), 9, 7);
lean_closure_set(v___x_105_, 0, v_S_101_);
lean_closure_set(v___x_105_, 1, v_dh_102_);
lean_closure_set(v___x_105_, 2, lean_box(0));
lean_closure_set(v___x_105_, 3, v_m_103_);
lean_closure_set(v___x_105_, 4, v_Wd_104_);
lean_closure_set(v___x_105_, 5, v_S_101_);
lean_closure_set(v___x_105_, 6, lean_box(0));
v___x_106_ = lean_unsigned_to_nat(1u);
v___x_107_ = lean_nat_add(v_S_101_, v___x_106_);
v___x_108_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_sqW___boxed), 9, 7);
lean_closure_set(v___x_108_, 0, v_S_101_);
lean_closure_set(v___x_108_, 1, v_dh_102_);
lean_closure_set(v___x_108_, 2, lean_box(0));
lean_closure_set(v___x_108_, 3, v_m_103_);
lean_closure_set(v___x_108_, 4, v_Wd_104_);
lean_closure_set(v___x_108_, 5, v___x_107_);
lean_closure_set(v___x_108_, 6, lean_box(0));
v___x_109_ = lean_unsigned_to_nat(2u);
v___x_110_ = lean_nat_add(v_S_101_, v___x_109_);
v___x_111_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_sqW___boxed), 9, 7);
lean_closure_set(v___x_111_, 0, v_S_101_);
lean_closure_set(v___x_111_, 1, v_dh_102_);
lean_closure_set(v___x_111_, 2, lean_box(0));
lean_closure_set(v___x_111_, 3, v_m_103_);
lean_closure_set(v___x_111_, 4, v_Wd_104_);
lean_closure_set(v___x_111_, 5, v___x_110_);
lean_closure_set(v___x_111_, 6, lean_box(0));
v___x_112_ = lean_unsigned_to_nat(3u);
v___x_113_ = lean_nat_add(v_S_101_, v___x_112_);
v___x_114_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_sqW___boxed), 9, 7);
lean_closure_set(v___x_114_, 0, v_S_101_);
lean_closure_set(v___x_114_, 1, v_dh_102_);
lean_closure_set(v___x_114_, 2, lean_box(0));
lean_closure_set(v___x_114_, 3, v_m_103_);
lean_closure_set(v___x_114_, 4, v_Wd_104_);
lean_closure_set(v___x_114_, 5, v___x_113_);
lean_closure_set(v___x_114_, 6, lean_box(0));
v___x_115_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_115_, 0, v___x_105_);
lean_ctor_set(v___x_115_, 1, v___x_108_);
lean_ctor_set(v___x_115_, 2, v___x_111_);
lean_ctor_set(v___x_115_, 3, v___x_114_);
return v___x_115_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_exW0(lean_object* v_S_116_, lean_object* v_dh_117_, lean_object* v_hdh_118_, lean_object* v_m_119_, lean_object* v_Wd_120_){
_start:
{
lean_object* v___x_121_; 
v___x_121_ = lp_TensorEngine_TensorEngine_Blocks_exW0___redArg(v_S_116_, v_dh_117_, v_m_119_, v_Wd_120_);
return v___x_121_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainExec_0__TensorEngine_Blocks_momSeq_match__1_splitter___redArg(lean_object* v_x_122_, lean_object* v_h__1_123_, lean_object* v_h__2_124_){
_start:
{
lean_object* v_zero_125_; uint8_t v_isZero_126_; 
v_zero_125_ = lean_unsigned_to_nat(0u);
v_isZero_126_ = lean_nat_dec_eq(v_x_122_, v_zero_125_);
if (v_isZero_126_ == 1)
{
lean_object* v___x_127_; lean_object* v___x_128_; 
lean_dec(v_h__2_124_);
v___x_127_ = lean_box(0);
v___x_128_ = lean_apply_1(v_h__1_123_, v___x_127_);
return v___x_128_;
}
else
{
lean_object* v_one_129_; lean_object* v_n_130_; lean_object* v___x_131_; 
lean_dec(v_h__1_123_);
v_one_129_ = lean_unsigned_to_nat(1u);
v_n_130_ = lean_nat_sub(v_x_122_, v_one_129_);
v___x_131_ = lean_apply_1(v_h__2_124_, v_n_130_);
return v___x_131_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainExec_0__TensorEngine_Blocks_momSeq_match__1_splitter___redArg___boxed(lean_object* v_x_132_, lean_object* v_h__1_133_, lean_object* v_h__2_134_){
_start:
{
lean_object* v_res_135_; 
v_res_135_ = lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainExec_0__TensorEngine_Blocks_momSeq_match__1_splitter___redArg(v_x_132_, v_h__1_133_, v_h__2_134_);
lean_dec(v_x_132_);
return v_res_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainExec_0__TensorEngine_Blocks_momSeq_match__1_splitter(lean_object* v_motive_136_, lean_object* v_x_137_, lean_object* v_h__1_138_, lean_object* v_h__2_139_){
_start:
{
lean_object* v_zero_140_; uint8_t v_isZero_141_; 
v_zero_140_ = lean_unsigned_to_nat(0u);
v_isZero_141_ = lean_nat_dec_eq(v_x_137_, v_zero_140_);
if (v_isZero_141_ == 1)
{
lean_object* v___x_142_; lean_object* v___x_143_; 
lean_dec(v_h__2_139_);
v___x_142_ = lean_box(0);
v___x_143_ = lean_apply_1(v_h__1_138_, v___x_142_);
return v___x_143_;
}
else
{
lean_object* v_one_144_; lean_object* v_n_145_; lean_object* v___x_146_; 
lean_dec(v_h__1_138_);
v_one_144_ = lean_unsigned_to_nat(1u);
v_n_145_ = lean_nat_sub(v_x_137_, v_one_144_);
v___x_146_ = lean_apply_1(v_h__2_139_, v_n_145_);
return v___x_146_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainExec_0__TensorEngine_Blocks_momSeq_match__1_splitter___boxed(lean_object* v_motive_147_, lean_object* v_x_148_, lean_object* v_h__1_149_, lean_object* v_h__2_150_){
_start:
{
lean_object* v_res_151_; 
v_res_151_ = lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainExec_0__TensorEngine_Blocks_momSeq_match__1_splitter(v_motive_147_, v_x_148_, v_h__1_149_, v_h__2_150_);
lean_dec(v_x_148_);
return v_res_151_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_tsVec___lam__0(lean_object* v___x_152_, lean_object* v___x_153_, lean_object* v___x_154_, lean_object* v___y_155_){
_start:
{
lean_object* v___x_156_; 
v___x_156_ = l_Fin_addCases___redArg(v___x_152_, v___x_153_, v___x_154_, v___y_155_);
return v___x_156_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_tsVec___lam__0___boxed(lean_object* v___x_157_, lean_object* v___x_158_, lean_object* v___x_159_, lean_object* v___y_160_){
_start:
{
lean_object* v_res_161_; 
v_res_161_ = lp_TensorEngine_TensorEngine_Blocks_tsVec___lam__0(v___x_157_, v___x_158_, v___x_159_, v___y_160_);
lean_dec(v___x_157_);
return v_res_161_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_tsVec___lam__1(lean_object* v___x_162_, lean_object* v___f_163_, lean_object* v___x_164_, lean_object* v___y_165_){
_start:
{
lean_object* v___x_166_; 
v___x_166_ = l_Fin_addCases___redArg(v___x_162_, v___f_163_, v___x_164_, v___y_165_);
return v___x_166_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_tsVec___lam__1___boxed(lean_object* v___x_167_, lean_object* v___f_168_, lean_object* v___x_169_, lean_object* v___y_170_){
_start:
{
lean_object* v_res_171_; 
v_res_171_ = lp_TensorEngine_TensorEngine_Blocks_tsVec___lam__1(v___x_167_, v___f_168_, v___x_169_, v___y_170_);
lean_dec(v___x_167_);
return v_res_171_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_tsVec(lean_object* v_S_172_, lean_object* v_dh_173_, lean_object* v_st_174_, lean_object* v_a_175_){
_start:
{
lean_object* v_q_176_; lean_object* v_k_177_; lean_object* v_vv_178_; lean_object* v_u_179_; lean_object* v___x_180_; lean_object* v___x_181_; lean_object* v___x_182_; lean_object* v___x_183_; lean_object* v___x_184_; lean_object* v___f_185_; lean_object* v___x_186_; lean_object* v___f_187_; lean_object* v___x_188_; 
v_q_176_ = lean_ctor_get(v_st_174_, 0);
lean_inc(v_q_176_);
v_k_177_ = lean_ctor_get(v_st_174_, 1);
lean_inc(v_k_177_);
v_vv_178_ = lean_ctor_get(v_st_174_, 2);
lean_inc(v_vv_178_);
v_u_179_ = lean_ctor_get(v_st_174_, 3);
lean_inc(v_u_179_);
lean_dec_ref(v_st_174_);
v___x_180_ = lean_nat_mul(v_S_172_, v_dh_173_);
v___x_181_ = lean_nat_add(v___x_180_, v___x_180_);
v___x_182_ = lean_nat_add(v___x_181_, v___x_180_);
lean_inc_n(v_S_172_, 2);
lean_inc_n(v_dh_173_, 2);
v___x_183_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_rowsFlat___boxed), 4, 3);
lean_closure_set(v___x_183_, 0, v_dh_173_);
lean_closure_set(v___x_183_, 1, v_S_172_);
lean_closure_set(v___x_183_, 2, v_q_176_);
v___x_184_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_rowsFlat___boxed), 4, 3);
lean_closure_set(v___x_184_, 0, v_dh_173_);
lean_closure_set(v___x_184_, 1, v_S_172_);
lean_closure_set(v___x_184_, 2, v_k_177_);
v___f_185_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_tsVec___lam__0___boxed), 4, 3);
lean_closure_set(v___f_185_, 0, v___x_180_);
lean_closure_set(v___f_185_, 1, v___x_183_);
lean_closure_set(v___f_185_, 2, v___x_184_);
v___x_186_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_rowsFlat___boxed), 4, 3);
lean_closure_set(v___x_186_, 0, v_dh_173_);
lean_closure_set(v___x_186_, 1, v_S_172_);
lean_closure_set(v___x_186_, 2, v_vv_178_);
v___f_187_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_tsVec___lam__1___boxed), 4, 3);
lean_closure_set(v___f_187_, 0, v___x_181_);
lean_closure_set(v___f_187_, 1, v___f_185_);
lean_closure_set(v___f_187_, 2, v___x_186_);
v___x_188_ = l_Fin_addCases___redArg(v___x_182_, v___f_187_, v_u_179_, v_a_175_);
lean_dec(v___x_182_);
return v___x_188_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainWit(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainExec(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainWit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
