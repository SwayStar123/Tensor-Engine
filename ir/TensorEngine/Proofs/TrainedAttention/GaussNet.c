// Lean compiler output
// Module: TensorEngine.Proofs.TrainedAttention.GaussNet
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.TrainedAttention.Quant public import TensorEngine.Proofs.TrainedRules.WitnessSpace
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lean_nat_sub(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_A___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "width"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_A___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_A___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_A___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_A___closed__0_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_A___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_A___closed__1_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_A = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_A___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_r(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_r___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_V___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_V___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_V(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_V___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_H___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_H___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_H(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_H___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_T___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_T___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_T(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_T___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Ze___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Ze(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Ze___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zq___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zq(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zq___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zk___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zk(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zk___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zv___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zv(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zv___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zo___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zo(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zo___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zu___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zu(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zu___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_qpos___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_qpos___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_qpos(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_qpos___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_r(lean_object* v_x_6_){
_start:
{
lean_object* v___x_7_; 
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_r___boxed(lean_object* v_x_8_){
_start:
{
lean_object* v_res_9_; 
v_res_9_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_r(v_x_8_);
lean_dec_ref(v_x_8_);
return v_res_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_V___redArg(lean_object* v_inst_10_){
_start:
{
lean_object* v_Tn_11_; 
v_Tn_11_ = lean_ctor_get(v_inst_10_, 0);
lean_inc(v_Tn_11_);
return v_Tn_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_V___redArg___boxed(lean_object* v_inst_12_){
_start:
{
lean_object* v_res_13_; 
v_res_13_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_V___redArg(v_inst_12_);
lean_dec_ref(v_inst_12_);
return v_res_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_V(lean_object* v_inst_14_, lean_object* v_x_15_){
_start:
{
lean_object* v_Tn_16_; 
v_Tn_16_ = lean_ctor_get(v_inst_14_, 0);
lean_inc(v_Tn_16_);
return v_Tn_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_V___boxed(lean_object* v_inst_17_, lean_object* v_x_18_){
_start:
{
lean_object* v_res_19_; 
v_res_19_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_V(v_inst_17_, v_x_18_);
lean_dec(v_x_18_);
lean_dec_ref(v_inst_17_);
return v_res_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_H___redArg(lean_object* v_inst_20_){
_start:
{
lean_object* v_Hn_21_; 
v_Hn_21_ = lean_ctor_get(v_inst_20_, 1);
lean_inc(v_Hn_21_);
return v_Hn_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_H___redArg___boxed(lean_object* v_inst_22_){
_start:
{
lean_object* v_res_23_; 
v_res_23_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_H___redArg(v_inst_22_);
lean_dec_ref(v_inst_22_);
return v_res_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_H(lean_object* v_inst_24_, lean_object* v_x_25_){
_start:
{
lean_object* v_Hn_26_; 
v_Hn_26_ = lean_ctor_get(v_inst_24_, 1);
lean_inc(v_Hn_26_);
return v_Hn_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_H___boxed(lean_object* v_inst_27_, lean_object* v_x_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_H(v_inst_27_, v_x_28_);
lean_dec(v_x_28_);
lean_dec_ref(v_inst_27_);
return v_res_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_T___redArg(lean_object* v_inst_30_){
_start:
{
lean_object* v_Tn_31_; 
v_Tn_31_ = lean_ctor_get(v_inst_30_, 0);
lean_inc(v_Tn_31_);
return v_Tn_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_T___redArg___boxed(lean_object* v_inst_32_){
_start:
{
lean_object* v_res_33_; 
v_res_33_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_T___redArg(v_inst_32_);
lean_dec_ref(v_inst_32_);
return v_res_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_T(lean_object* v_inst_34_, lean_object* v_x_35_){
_start:
{
lean_object* v_Tn_36_; 
v_Tn_36_ = lean_ctor_get(v_inst_34_, 0);
lean_inc(v_Tn_36_);
return v_Tn_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_T___boxed(lean_object* v_inst_37_, lean_object* v_x_38_){
_start:
{
lean_object* v_res_39_; 
v_res_39_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_T(v_inst_37_, v_x_38_);
lean_dec(v_x_38_);
lean_dec_ref(v_inst_37_);
return v_res_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Ze___redArg(lean_object* v_i_40_, lean_object* v_j_41_, lean_object* v_00_u03c9_42_){
_start:
{
lean_object* v___x_43_; lean_object* v___x_44_; lean_object* v___x_45_; 
v___x_43_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_43_, 0, v_i_40_);
lean_ctor_set(v___x_43_, 1, v_j_41_);
v___x_44_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_44_, 0, v___x_43_);
v___x_45_ = lean_apply_1(v_00_u03c9_42_, v___x_44_);
return v___x_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Ze(lean_object* v_inst_46_, lean_object* v_N_47_, lean_object* v_i_48_, lean_object* v_j_49_, lean_object* v_00_u03c9_50_){
_start:
{
lean_object* v___x_51_; 
v___x_51_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Ze___redArg(v_i_48_, v_j_49_, v_00_u03c9_50_);
return v___x_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Ze___boxed(lean_object* v_inst_52_, lean_object* v_N_53_, lean_object* v_i_54_, lean_object* v_j_55_, lean_object* v_00_u03c9_56_){
_start:
{
lean_object* v_res_57_; 
v_res_57_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Ze(v_inst_52_, v_N_53_, v_i_54_, v_j_55_, v_00_u03c9_56_);
lean_dec(v_N_53_);
lean_dec_ref(v_inst_52_);
return v_res_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zq___redArg(lean_object* v_i_58_, lean_object* v_j_59_, lean_object* v_00_u03c9_60_){
_start:
{
lean_object* v___x_61_; lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___x_64_; 
v___x_61_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_61_, 0, v_i_58_);
lean_ctor_set(v___x_61_, 1, v_j_59_);
v___x_62_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_62_, 0, v___x_61_);
v___x_63_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_63_, 0, v___x_62_);
v___x_64_ = lean_apply_1(v_00_u03c9_60_, v___x_63_);
return v___x_64_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zq(lean_object* v_inst_65_, lean_object* v_N_66_, lean_object* v_i_67_, lean_object* v_j_68_, lean_object* v_00_u03c9_69_){
_start:
{
lean_object* v___x_70_; 
v___x_70_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zq___redArg(v_i_67_, v_j_68_, v_00_u03c9_69_);
return v___x_70_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zq___boxed(lean_object* v_inst_71_, lean_object* v_N_72_, lean_object* v_i_73_, lean_object* v_j_74_, lean_object* v_00_u03c9_75_){
_start:
{
lean_object* v_res_76_; 
v_res_76_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zq(v_inst_71_, v_N_72_, v_i_73_, v_j_74_, v_00_u03c9_75_);
lean_dec(v_N_72_);
lean_dec_ref(v_inst_71_);
return v_res_76_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zk___redArg(lean_object* v_i_77_, lean_object* v_j_78_, lean_object* v_00_u03c9_79_){
_start:
{
lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___x_82_; lean_object* v___x_83_; lean_object* v___x_84_; 
v___x_80_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_80_, 0, v_i_77_);
lean_ctor_set(v___x_80_, 1, v_j_78_);
v___x_81_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_81_, 0, v___x_80_);
v___x_82_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_82_, 0, v___x_81_);
v___x_83_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_83_, 0, v___x_82_);
v___x_84_ = lean_apply_1(v_00_u03c9_79_, v___x_83_);
return v___x_84_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zk(lean_object* v_inst_85_, lean_object* v_N_86_, lean_object* v_i_87_, lean_object* v_j_88_, lean_object* v_00_u03c9_89_){
_start:
{
lean_object* v___x_90_; 
v___x_90_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zk___redArg(v_i_87_, v_j_88_, v_00_u03c9_89_);
return v___x_90_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zk___boxed(lean_object* v_inst_91_, lean_object* v_N_92_, lean_object* v_i_93_, lean_object* v_j_94_, lean_object* v_00_u03c9_95_){
_start:
{
lean_object* v_res_96_; 
v_res_96_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zk(v_inst_91_, v_N_92_, v_i_93_, v_j_94_, v_00_u03c9_95_);
lean_dec(v_N_92_);
lean_dec_ref(v_inst_91_);
return v_res_96_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zv___redArg(lean_object* v_i_97_, lean_object* v_j_98_, lean_object* v_00_u03c9_99_){
_start:
{
lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; 
v___x_100_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_100_, 0, v_i_97_);
lean_ctor_set(v___x_100_, 1, v_j_98_);
v___x_101_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_101_, 0, v___x_100_);
v___x_102_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_102_, 0, v___x_101_);
v___x_103_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_103_, 0, v___x_102_);
v___x_104_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_104_, 0, v___x_103_);
v___x_105_ = lean_apply_1(v_00_u03c9_99_, v___x_104_);
return v___x_105_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zv(lean_object* v_inst_106_, lean_object* v_N_107_, lean_object* v_i_108_, lean_object* v_j_109_, lean_object* v_00_u03c9_110_){
_start:
{
lean_object* v___x_111_; 
v___x_111_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zv___redArg(v_i_108_, v_j_109_, v_00_u03c9_110_);
return v___x_111_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zv___boxed(lean_object* v_inst_112_, lean_object* v_N_113_, lean_object* v_i_114_, lean_object* v_j_115_, lean_object* v_00_u03c9_116_){
_start:
{
lean_object* v_res_117_; 
v_res_117_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zv(v_inst_112_, v_N_113_, v_i_114_, v_j_115_, v_00_u03c9_116_);
lean_dec(v_N_113_);
lean_dec_ref(v_inst_112_);
return v_res_117_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zo___redArg(lean_object* v_i_118_, lean_object* v_j_119_, lean_object* v_00_u03c9_120_){
_start:
{
lean_object* v___x_121_; lean_object* v___x_122_; lean_object* v___x_123_; lean_object* v___x_124_; lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; 
v___x_121_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_121_, 0, v_i_118_);
lean_ctor_set(v___x_121_, 1, v_j_119_);
v___x_122_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_122_, 0, v___x_121_);
v___x_123_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_123_, 0, v___x_122_);
v___x_124_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_124_, 0, v___x_123_);
v___x_125_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_125_, 0, v___x_124_);
v___x_126_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_126_, 0, v___x_125_);
v___x_127_ = lean_apply_1(v_00_u03c9_120_, v___x_126_);
return v___x_127_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zo(lean_object* v_inst_128_, lean_object* v_N_129_, lean_object* v_i_130_, lean_object* v_j_131_, lean_object* v_00_u03c9_132_){
_start:
{
lean_object* v___x_133_; 
v___x_133_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zo___redArg(v_i_130_, v_j_131_, v_00_u03c9_132_);
return v___x_133_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zo___boxed(lean_object* v_inst_134_, lean_object* v_N_135_, lean_object* v_i_136_, lean_object* v_j_137_, lean_object* v_00_u03c9_138_){
_start:
{
lean_object* v_res_139_; 
v_res_139_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zo(v_inst_134_, v_N_135_, v_i_136_, v_j_137_, v_00_u03c9_138_);
lean_dec(v_N_135_);
lean_dec_ref(v_inst_134_);
return v_res_139_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zu___redArg(lean_object* v_i_140_, lean_object* v_j_141_, lean_object* v_00_u03c9_142_){
_start:
{
lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v___x_147_; lean_object* v___x_148_; lean_object* v___x_149_; 
v___x_143_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_143_, 0, v_i_140_);
lean_ctor_set(v___x_143_, 1, v_j_141_);
v___x_144_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_144_, 0, v___x_143_);
v___x_145_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_145_, 0, v___x_144_);
v___x_146_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_146_, 0, v___x_145_);
v___x_147_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_147_, 0, v___x_146_);
v___x_148_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_148_, 0, v___x_147_);
v___x_149_ = lean_apply_1(v_00_u03c9_142_, v___x_148_);
return v___x_149_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zu(lean_object* v_inst_150_, lean_object* v_N_151_, lean_object* v_i_152_, lean_object* v_j_153_, lean_object* v_00_u03c9_154_){
_start:
{
lean_object* v___x_155_; 
v___x_155_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zu___redArg(v_i_152_, v_j_153_, v_00_u03c9_154_);
return v___x_155_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zu___boxed(lean_object* v_inst_156_, lean_object* v_N_157_, lean_object* v_i_158_, lean_object* v_j_159_, lean_object* v_00_u03c9_160_){
_start:
{
lean_object* v_res_161_; 
v_res_161_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_Zu(v_inst_156_, v_N_157_, v_i_158_, v_j_159_, v_00_u03c9_160_);
lean_dec(v_N_157_);
lean_dec_ref(v_inst_156_);
return v_res_161_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_qpos___redArg(lean_object* v_inst_162_){
_start:
{
lean_object* v_Tn_163_; lean_object* v___x_164_; lean_object* v___x_165_; 
v_Tn_163_ = lean_ctor_get(v_inst_162_, 0);
v___x_164_ = lean_unsigned_to_nat(1u);
v___x_165_ = lean_nat_sub(v_Tn_163_, v___x_164_);
return v___x_165_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_qpos___redArg___boxed(lean_object* v_inst_166_){
_start:
{
lean_object* v_res_167_; 
v_res_167_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_qpos___redArg(v_inst_166_);
lean_dec_ref(v_inst_166_);
return v_res_167_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_qpos(lean_object* v_inst_168_, lean_object* v_N_169_){
_start:
{
lean_object* v___x_170_; 
v___x_170_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_qpos___redArg(v_inst_168_);
return v___x_170_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_qpos___boxed(lean_object* v_inst_171_, lean_object* v_N_172_){
_start:
{
lean_object* v_res_173_; 
v_res_173_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Gw_qpos(v_inst_171_, v_N_172_);
lean_dec(v_N_172_);
lean_dec_ref(v_inst_171_);
return v_res_173_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_Quant(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_WitnessSpace(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_GaussNet(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_Quant(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_WitnessSpace(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
