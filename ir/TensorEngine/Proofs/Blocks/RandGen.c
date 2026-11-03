// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.RandGen
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import Mathlib.Analysis.Matrix.Order public import TensorEngine.Proofs.Blocks.CondGauss public import TensorEngine.Proofs.Blocks.TrainExec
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
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_rdc(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgMatN(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgMatN___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgMat(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgMat___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgStream___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgStream___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgStream(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgStream___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgArr(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgArr___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkvRows___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkvRows___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkvRows(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkvRows___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandGen_0__TensorEngine_Blocks_rgT_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandGen_0__TensorEngine_Blocks_rgT_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandGen_0__TensorEngine_Blocks_rgT_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixH___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixH___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixH___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixH(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixH___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgMatN(lean_object* v_S_1_, lean_object* v_d_2_, lean_object* v_k_3_){
_start:
{
uint8_t v___x_4_; 
v___x_4_ = lean_nat_dec_lt(v_k_3_, v_d_2_);
if (v___x_4_ == 0)
{
lean_object* v___x_5_; uint8_t v___x_6_; 
v___x_5_ = lean_nat_add(v_d_2_, v_S_1_);
v___x_6_ = lean_nat_dec_lt(v_k_3_, v___x_5_);
lean_dec(v___x_5_);
if (v___x_6_ == 0)
{
lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; uint8_t v___x_10_; 
v___x_7_ = lean_unsigned_to_nat(2u);
v___x_8_ = lean_nat_mul(v___x_7_, v_S_1_);
v___x_9_ = lean_nat_add(v_d_2_, v___x_8_);
lean_dec(v___x_8_);
v___x_10_ = lean_nat_dec_lt(v_k_3_, v___x_9_);
lean_dec(v___x_9_);
if (v___x_10_ == 0)
{
lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; uint8_t v___x_14_; 
v___x_11_ = lean_unsigned_to_nat(3u);
v___x_12_ = lean_nat_mul(v___x_11_, v_S_1_);
v___x_13_ = lean_nat_add(v_d_2_, v___x_12_);
lean_dec(v___x_12_);
v___x_14_ = lean_nat_dec_lt(v_k_3_, v___x_13_);
lean_dec(v___x_13_);
if (v___x_14_ == 0)
{
lean_object* v___x_15_; 
v___x_15_ = lean_nat_add(v_d_2_, v___x_11_);
return v___x_15_;
}
else
{
lean_object* v___x_16_; 
v___x_16_ = lean_nat_add(v_d_2_, v___x_7_);
return v___x_16_;
}
}
else
{
lean_object* v___x_17_; lean_object* v___x_18_; 
v___x_17_ = lean_unsigned_to_nat(1u);
v___x_18_ = lean_nat_add(v_d_2_, v___x_17_);
return v___x_18_;
}
}
else
{
lean_inc(v_d_2_);
return v_d_2_;
}
}
else
{
lean_inc(v_k_3_);
return v_k_3_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgMatN___boxed(lean_object* v_S_19_, lean_object* v_d_20_, lean_object* v_k_21_){
_start:
{
lean_object* v_res_22_; 
v_res_22_ = lp_TensorEngine_TensorEngine_Blocks_rgMatN(v_S_19_, v_d_20_, v_k_21_);
lean_dec(v_k_21_);
lean_dec(v_d_20_);
lean_dec(v_S_19_);
return v_res_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgMat(lean_object* v_S_23_, lean_object* v_d_24_, lean_object* v_k_25_){
_start:
{
lean_object* v___x_26_; 
v___x_26_ = lp_TensorEngine_TensorEngine_Blocks_rgMatN(v_S_23_, v_d_24_, v_k_25_);
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgMat___boxed(lean_object* v_S_27_, lean_object* v_d_28_, lean_object* v_k_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine_TensorEngine_Blocks_rgMat(v_S_27_, v_d_28_, v_k_29_);
lean_dec(v_k_29_);
lean_dec(v_d_28_);
lean_dec(v_S_27_);
return v_res_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgStream___lam__0(lean_object* v_xh_31_, lean_object* v_p_32_, lean_object* v_dh_33_, lean_object* v_k_34_, lean_object* v_u_35_, lean_object* v_b_36_, lean_object* v_c_37_){
_start:
{
lean_object* v___x_38_; lean_object* v___x_39_; lean_object* v___f_40_; 
lean_inc(v_c_37_);
v___x_38_ = lean_apply_2(v_xh_31_, v_p_32_, v_c_37_);
v___x_39_ = lp_TensorEngine_TensorEngine_Blocks_rdc(v_dh_33_, v_k_34_, v_u_35_, v_c_37_, v_b_36_);
v___f_40_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_40_, 0, v___x_38_);
lean_closure_set(v___f_40_, 1, v___x_39_);
return v___f_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgStream___lam__0___boxed(lean_object* v_xh_41_, lean_object* v_p_42_, lean_object* v_dh_43_, lean_object* v_k_44_, lean_object* v_u_45_, lean_object* v_b_46_, lean_object* v_c_47_){
_start:
{
lean_object* v_res_48_; 
v_res_48_ = lp_TensorEngine_TensorEngine_Blocks_rgStream___lam__0(v_xh_41_, v_p_42_, v_dh_43_, v_k_44_, v_u_45_, v_b_46_, v_c_47_);
lean_dec(v_k_44_);
lean_dec(v_dh_43_);
return v_res_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgStream(lean_object* v_k_49_, lean_object* v_S_50_, lean_object* v_d_51_, lean_object* v_dh_52_, lean_object* v_xh_53_, lean_object* v_u_54_, lean_object* v_p_55_, lean_object* v_b_56_){
_start:
{
uint8_t v___x_57_; 
v___x_57_ = lean_nat_dec_lt(v_p_55_, v_S_50_);
if (v___x_57_ == 0)
{
lean_object* v___x_58_; 
lean_dec(v_b_56_);
lean_dec(v_p_55_);
lean_dec(v_u_54_);
lean_dec(v_xh_53_);
lean_dec(v_dh_52_);
lean_dec(v_d_51_);
lean_dec(v_k_49_);
v___x_58_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_58_;
}
else
{
lean_object* v___f_59_; lean_object* v___x_60_; lean_object* v___x_61_; 
v___f_59_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_rgStream___lam__0___boxed), 7, 6);
lean_closure_set(v___f_59_, 0, v_xh_53_);
lean_closure_set(v___f_59_, 1, v_p_55_);
lean_closure_set(v___f_59_, 2, v_dh_52_);
lean_closure_set(v___f_59_, 3, v_k_49_);
lean_closure_set(v___f_59_, 4, v_u_54_);
lean_closure_set(v___f_59_, 5, v_b_56_);
v___x_60_ = l_List_finRange(v_d_51_);
v___x_61_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_60_, v___f_59_);
return v___x_61_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgStream___boxed(lean_object* v_k_62_, lean_object* v_S_63_, lean_object* v_d_64_, lean_object* v_dh_65_, lean_object* v_xh_66_, lean_object* v_u_67_, lean_object* v_p_68_, lean_object* v_b_69_){
_start:
{
lean_object* v_res_70_; 
v_res_70_ = lp_TensorEngine_TensorEngine_Blocks_rgStream(v_k_62_, v_S_63_, v_d_64_, v_dh_65_, v_xh_66_, v_u_67_, v_p_68_, v_b_69_);
lean_dec(v_S_63_);
return v_res_70_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgArr(lean_object* v_k_71_, lean_object* v_S_72_, lean_object* v_d_73_, lean_object* v_dh_74_, lean_object* v_u_75_, lean_object* v_a_76_, lean_object* v_p_77_, lean_object* v_c_78_){
_start:
{
lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___x_82_; 
v___x_79_ = lean_nat_mul(v_a_76_, v_S_72_);
v___x_80_ = lean_nat_add(v_d_73_, v___x_79_);
lean_dec(v___x_79_);
v___x_81_ = lean_nat_add(v___x_80_, v_p_77_);
lean_dec(v___x_80_);
v___x_82_ = lp_TensorEngine_TensorEngine_Blocks_rdc(v_dh_74_, v_k_71_, v_u_75_, v___x_81_, v_c_78_);
return v___x_82_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rgArr___boxed(lean_object* v_k_83_, lean_object* v_S_84_, lean_object* v_d_85_, lean_object* v_dh_86_, lean_object* v_u_87_, lean_object* v_a_88_, lean_object* v_p_89_, lean_object* v_c_90_){
_start:
{
lean_object* v_res_91_; 
v_res_91_ = lp_TensorEngine_TensorEngine_Blocks_rgArr(v_k_83_, v_S_84_, v_d_85_, v_dh_86_, v_u_87_, v_a_88_, v_p_89_, v_c_90_);
lean_dec(v_p_89_);
lean_dec(v_a_88_);
lean_dec(v_dh_86_);
lean_dec(v_d_85_);
lean_dec(v_S_84_);
lean_dec(v_k_83_);
return v_res_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkvRows___redArg(lean_object* v_S_92_, lean_object* v_d_93_, lean_object* v_r_94_, lean_object* v_a_95_, lean_object* v_p_96_, lean_object* v_c_97_){
_start:
{
lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; 
v___x_98_ = lean_nat_mul(v_a_95_, v_S_92_);
v___x_99_ = lean_nat_add(v_d_93_, v___x_98_);
lean_dec(v___x_98_);
v___x_100_ = lean_nat_add(v___x_99_, v_p_96_);
lean_dec(v___x_99_);
v___x_101_ = lean_apply_2(v_r_94_, v___x_100_, v_c_97_);
return v___x_101_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkvRows___redArg___boxed(lean_object* v_S_102_, lean_object* v_d_103_, lean_object* v_r_104_, lean_object* v_a_105_, lean_object* v_p_106_, lean_object* v_c_107_){
_start:
{
lean_object* v_res_108_; 
v_res_108_ = lp_TensorEngine_TensorEngine_Blocks_qkvRows___redArg(v_S_102_, v_d_103_, v_r_104_, v_a_105_, v_p_106_, v_c_107_);
lean_dec(v_p_106_);
lean_dec(v_a_105_);
lean_dec(v_d_103_);
lean_dec(v_S_102_);
return v_res_108_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkvRows(lean_object* v_S_109_, lean_object* v_d_110_, lean_object* v_dh_111_, lean_object* v_r_112_, lean_object* v_a_113_, lean_object* v_p_114_, lean_object* v_c_115_){
_start:
{
lean_object* v___x_116_; 
v___x_116_ = lp_TensorEngine_TensorEngine_Blocks_qkvRows___redArg(v_S_109_, v_d_110_, v_r_112_, v_a_113_, v_p_114_, v_c_115_);
return v___x_116_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_qkvRows___boxed(lean_object* v_S_117_, lean_object* v_d_118_, lean_object* v_dh_119_, lean_object* v_r_120_, lean_object* v_a_121_, lean_object* v_p_122_, lean_object* v_c_123_){
_start:
{
lean_object* v_res_124_; 
v_res_124_ = lp_TensorEngine_TensorEngine_Blocks_qkvRows(v_S_117_, v_d_118_, v_dh_119_, v_r_120_, v_a_121_, v_p_122_, v_c_123_);
lean_dec(v_p_122_);
lean_dec(v_a_121_);
lean_dec(v_dh_119_);
lean_dec(v_d_118_);
lean_dec(v_S_117_);
return v_res_124_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandGen_0__TensorEngine_Blocks_rgT_match__1_splitter___redArg(lean_object* v_x_125_, lean_object* v_h__1_126_, lean_object* v_h__2_127_){
_start:
{
if (lean_obj_tag(v_x_125_) == 0)
{
lean_object* v_val_128_; lean_object* v___x_129_; 
lean_dec(v_h__2_127_);
v_val_128_ = lean_ctor_get(v_x_125_, 0);
lean_inc(v_val_128_);
lean_dec_ref_known(v_x_125_, 1);
v___x_129_ = lean_apply_1(v_h__1_126_, v_val_128_);
return v___x_129_;
}
else
{
lean_object* v_val_130_; lean_object* v___x_131_; 
lean_dec(v_h__1_126_);
v_val_130_ = lean_ctor_get(v_x_125_, 0);
lean_inc(v_val_130_);
lean_dec_ref_known(v_x_125_, 1);
v___x_131_ = lean_apply_1(v_h__2_127_, v_val_130_);
return v___x_131_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandGen_0__TensorEngine_Blocks_rgT_match__1_splitter(lean_object* v_d_132_, lean_object* v_dh_133_, lean_object* v_m_134_, lean_object* v_motive_135_, lean_object* v_x_136_, lean_object* v_h__1_137_, lean_object* v_h__2_138_){
_start:
{
if (lean_obj_tag(v_x_136_) == 0)
{
lean_object* v_val_139_; lean_object* v___x_140_; 
lean_dec(v_h__2_138_);
v_val_139_ = lean_ctor_get(v_x_136_, 0);
lean_inc(v_val_139_);
lean_dec_ref_known(v_x_136_, 1);
v___x_140_ = lean_apply_1(v_h__1_137_, v_val_139_);
return v___x_140_;
}
else
{
lean_object* v_val_141_; lean_object* v___x_142_; 
lean_dec(v_h__1_137_);
v_val_141_ = lean_ctor_get(v_x_136_, 0);
lean_inc(v_val_141_);
lean_dec_ref_known(v_x_136_, 1);
v___x_142_ = lean_apply_1(v_h__2_138_, v_val_141_);
return v___x_142_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandGen_0__TensorEngine_Blocks_rgT_match__1_splitter___boxed(lean_object* v_d_143_, lean_object* v_dh_144_, lean_object* v_m_145_, lean_object* v_motive_146_, lean_object* v_x_147_, lean_object* v_h__1_148_, lean_object* v_h__2_149_){
_start:
{
lean_object* v_res_150_; 
v_res_150_ = lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RandGen_0__TensorEngine_Blocks_rgT_match__1_splitter(v_d_143_, v_dh_144_, v_m_145_, v_motive_146_, v_x_147_, v_h__1_148_, v_h__2_149_);
lean_dec(v_m_145_);
lean_dec(v_dh_144_);
lean_dec(v_d_143_);
return v_res_150_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixH___redArg___lam__0(lean_object* v_xh_151_, lean_object* v_p_152_, lean_object* v_a_153_, lean_object* v_b_154_, lean_object* v_Y_155_, lean_object* v_c_156_){
_start:
{
lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___x_159_; lean_object* v___x_160_; lean_object* v___f_161_; 
lean_inc(v_c_156_);
v___x_157_ = lean_apply_2(v_xh_151_, v_p_152_, v_c_156_);
v___x_158_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_158_, 0, v_a_153_);
lean_ctor_set(v___x_158_, 1, v_b_154_);
v___x_159_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_159_, 0, v___x_158_);
lean_ctor_set(v___x_159_, 1, v_c_156_);
v___x_160_ = lean_apply_1(v_Y_155_, v___x_159_);
v___f_161_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_161_, 0, v___x_157_);
lean_closure_set(v___f_161_, 1, v___x_160_);
return v___f_161_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixH___redArg___lam__1(lean_object* v_xh_162_, lean_object* v_Y_163_, lean_object* v_d_164_, lean_object* v_a_165_, lean_object* v_p_166_, lean_object* v_b_167_){
_start:
{
lean_object* v___f_168_; lean_object* v___x_169_; lean_object* v___x_170_; 
v___f_168_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mixH___redArg___lam__0), 6, 5);
lean_closure_set(v___f_168_, 0, v_xh_162_);
lean_closure_set(v___f_168_, 1, v_p_166_);
lean_closure_set(v___f_168_, 2, v_a_165_);
lean_closure_set(v___f_168_, 3, v_b_167_);
lean_closure_set(v___f_168_, 4, v_Y_163_);
v___x_169_ = l_List_finRange(v_d_164_);
v___x_170_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_169_, v___f_168_);
return v___x_170_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixH___redArg(lean_object* v_d_171_, lean_object* v_xh_172_, lean_object* v_H_173_, lean_object* v_Y_174_){
_start:
{
lean_object* v___f_175_; lean_object* v___x_176_; 
v___f_175_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mixH___redArg___lam__1), 6, 3);
lean_closure_set(v___f_175_, 0, v_xh_172_);
lean_closure_set(v___f_175_, 1, v_Y_174_);
lean_closure_set(v___f_175_, 2, v_d_171_);
v___x_176_ = lean_apply_1(v_H_173_, v___f_175_);
return v___x_176_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixH(lean_object* v_S_177_, lean_object* v_d_178_, lean_object* v_dh_179_, lean_object* v_xh_180_, lean_object* v_H_181_, lean_object* v_Y_182_){
_start:
{
lean_object* v___x_183_; 
v___x_183_ = lp_TensorEngine_TensorEngine_Blocks_mixH___redArg(v_d_178_, v_xh_180_, v_H_181_, v_Y_182_);
return v___x_183_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixH___boxed(lean_object* v_S_184_, lean_object* v_d_185_, lean_object* v_dh_186_, lean_object* v_xh_187_, lean_object* v_H_188_, lean_object* v_Y_189_){
_start:
{
lean_object* v_res_190_; 
v_res_190_ = lp_TensorEngine_TensorEngine_Blocks_mixH(v_S_184_, v_d_185_, v_dh_186_, v_xh_187_, v_H_188_, v_Y_189_);
lean_dec(v_dh_186_);
lean_dec(v_S_184_);
return v_res_190_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Matrix_Order(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_CondGauss(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainExec(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RandGen(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_Matrix_Order(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_CondGauss(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainExec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
