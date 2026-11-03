// Lean compiler output
// Module: TensorEngine.Proofs.ResidualLimit.Layout
// Imports: public import Init public meta import Init public import Mathlib.Basic.Real.Basic public import Mathlib.Tactic.NormNum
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
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* lean_nat_div(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_bz(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_bz___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posP(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posP___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posF(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posF___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posO(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posO___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posQ(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posQ___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posB(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posB___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iP(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iP___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iF(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iF___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iO(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iO___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iQ(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iQ___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iB(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iB___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_tK(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_tK___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorIdx(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_emb_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_emb_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_vec_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_vec_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_pm_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_pm_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_fw_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_fw_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_out_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_out_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_qm_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_qm_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_bw_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_bw_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_ResNet_instDecidableEqRole_decEq(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_instDecidableEqRole_decEq___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_ResNet_instDecidableEqRole(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_instDecidableEqRole___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_dec(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_dec___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_bz(lean_object* v_L_1_, lean_object* v_T_2_){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; 
v___x_3_ = lean_unsigned_to_nat(2u);
v___x_4_ = lean_unsigned_to_nat(1u);
v___x_5_ = lean_nat_add(v_T_2_, v___x_4_);
v___x_6_ = lean_nat_mul(v_L_1_, v___x_5_);
lean_dec(v___x_5_);
v___x_7_ = lean_nat_mul(v___x_3_, v___x_6_);
lean_dec(v___x_6_);
v___x_8_ = lean_nat_add(v___x_7_, v___x_4_);
lean_dec(v___x_7_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_bz___boxed(lean_object* v_L_9_, lean_object* v_T_10_){
_start:
{
lean_object* v_res_11_; 
v_res_11_ = lp_TensorEngine_TensorEngine_Programs_ResNet_bz(v_L_9_, v_T_10_);
lean_dec(v_T_10_);
lean_dec(v_L_9_);
return v_res_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posP(lean_object* v_T_12_, lean_object* v_l_13_, lean_object* v_r_14_){
_start:
{
lean_object* v___x_15_; lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; 
v___x_15_ = lean_unsigned_to_nat(1u);
v___x_16_ = lean_nat_add(v_T_12_, v___x_15_);
v___x_17_ = lean_nat_mul(v_l_13_, v___x_16_);
lean_dec(v___x_16_);
v___x_18_ = lean_nat_add(v___x_17_, v_r_14_);
lean_dec(v___x_17_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posP___boxed(lean_object* v_T_19_, lean_object* v_l_20_, lean_object* v_r_21_){
_start:
{
lean_object* v_res_22_; 
v_res_22_ = lp_TensorEngine_TensorEngine_Programs_ResNet_posP(v_T_19_, v_l_20_, v_r_21_);
lean_dec(v_r_21_);
lean_dec(v_l_20_);
lean_dec(v_T_19_);
return v_res_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posF(lean_object* v_T_23_, lean_object* v_l_24_){
_start:
{
lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___x_28_; 
v___x_25_ = lean_unsigned_to_nat(1u);
v___x_26_ = lean_nat_add(v_T_23_, v___x_25_);
v___x_27_ = lean_nat_mul(v_l_24_, v___x_26_);
lean_dec(v___x_26_);
v___x_28_ = lean_nat_add(v___x_27_, v_T_23_);
lean_dec(v___x_27_);
return v___x_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posF___boxed(lean_object* v_T_29_, lean_object* v_l_30_){
_start:
{
lean_object* v_res_31_; 
v_res_31_ = lp_TensorEngine_TensorEngine_Programs_ResNet_posF(v_T_29_, v_l_30_);
lean_dec(v_l_30_);
lean_dec(v_T_29_);
return v_res_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posO(lean_object* v_L_32_, lean_object* v_T_33_){
_start:
{
lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_34_ = lean_unsigned_to_nat(1u);
v___x_35_ = lean_nat_add(v_T_33_, v___x_34_);
v___x_36_ = lean_nat_mul(v_L_32_, v___x_35_);
lean_dec(v___x_35_);
return v___x_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posO___boxed(lean_object* v_L_37_, lean_object* v_T_38_){
_start:
{
lean_object* v_res_39_; 
v_res_39_ = lp_TensorEngine_TensorEngine_Programs_ResNet_posO(v_L_37_, v_T_38_);
lean_dec(v_T_38_);
lean_dec(v_L_37_);
return v_res_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posQ(lean_object* v_L_40_, lean_object* v_T_41_, lean_object* v_l_42_, lean_object* v_r_43_){
_start:
{
lean_object* v___x_44_; lean_object* v___x_45_; lean_object* v___x_46_; lean_object* v___x_47_; lean_object* v___x_48_; lean_object* v___x_49_; lean_object* v___x_50_; lean_object* v___x_51_; lean_object* v___x_52_; 
v___x_44_ = lean_unsigned_to_nat(1u);
v___x_45_ = lean_nat_add(v_T_41_, v___x_44_);
v___x_46_ = lean_nat_mul(v_L_40_, v___x_45_);
v___x_47_ = lean_nat_add(v___x_46_, v___x_44_);
lean_dec(v___x_46_);
v___x_48_ = lean_nat_sub(v_L_40_, v___x_44_);
v___x_49_ = lean_nat_sub(v___x_48_, v_l_42_);
lean_dec(v___x_48_);
v___x_50_ = lean_nat_mul(v___x_49_, v___x_45_);
lean_dec(v___x_45_);
lean_dec(v___x_49_);
v___x_51_ = lean_nat_add(v___x_47_, v___x_50_);
lean_dec(v___x_50_);
lean_dec(v___x_47_);
v___x_52_ = lean_nat_add(v___x_51_, v_r_43_);
lean_dec(v___x_51_);
return v___x_52_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posQ___boxed(lean_object* v_L_53_, lean_object* v_T_54_, lean_object* v_l_55_, lean_object* v_r_56_){
_start:
{
lean_object* v_res_57_; 
v_res_57_ = lp_TensorEngine_TensorEngine_Programs_ResNet_posQ(v_L_53_, v_T_54_, v_l_55_, v_r_56_);
lean_dec(v_r_56_);
lean_dec(v_l_55_);
lean_dec(v_T_54_);
lean_dec(v_L_53_);
return v_res_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posB(lean_object* v_L_58_, lean_object* v_T_59_, lean_object* v_l_60_){
_start:
{
lean_object* v___x_61_; lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; 
v___x_61_ = lean_unsigned_to_nat(1u);
v___x_62_ = lean_nat_add(v_T_59_, v___x_61_);
v___x_63_ = lean_nat_mul(v_L_58_, v___x_62_);
v___x_64_ = lean_nat_add(v___x_63_, v___x_61_);
lean_dec(v___x_63_);
v___x_65_ = lean_nat_sub(v_L_58_, v___x_61_);
v___x_66_ = lean_nat_sub(v___x_65_, v_l_60_);
lean_dec(v___x_65_);
v___x_67_ = lean_nat_mul(v___x_66_, v___x_62_);
lean_dec(v___x_62_);
lean_dec(v___x_66_);
v___x_68_ = lean_nat_add(v___x_64_, v___x_67_);
lean_dec(v___x_67_);
lean_dec(v___x_64_);
v___x_69_ = lean_nat_add(v___x_68_, v_T_59_);
lean_dec(v___x_68_);
return v___x_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_posB___boxed(lean_object* v_L_70_, lean_object* v_T_71_, lean_object* v_l_72_){
_start:
{
lean_object* v_res_73_; 
v_res_73_ = lp_TensorEngine_TensorEngine_Programs_ResNet_posB(v_L_70_, v_T_71_, v_l_72_);
lean_dec(v_l_72_);
lean_dec(v_T_71_);
lean_dec(v_L_70_);
return v_res_73_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iP(lean_object* v_L_74_, lean_object* v_T_75_, lean_object* v_l_76_, lean_object* v_r_77_, lean_object* v_t_78_){
_start:
{
lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___x_82_; lean_object* v___x_83_; lean_object* v___x_84_; 
v___x_79_ = lean_unsigned_to_nat(2u);
v___x_80_ = lp_TensorEngine_TensorEngine_Programs_ResNet_posP(v_T_75_, v_l_76_, v_r_77_);
v___x_81_ = lp_TensorEngine_TensorEngine_Programs_ResNet_bz(v_L_74_, v_T_75_);
v___x_82_ = lean_nat_mul(v___x_81_, v_t_78_);
lean_dec(v___x_81_);
v___x_83_ = lean_nat_add(v___x_80_, v___x_82_);
lean_dec(v___x_82_);
lean_dec(v___x_80_);
v___x_84_ = lean_nat_add(v___x_79_, v___x_83_);
lean_dec(v___x_83_);
return v___x_84_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iP___boxed(lean_object* v_L_85_, lean_object* v_T_86_, lean_object* v_l_87_, lean_object* v_r_88_, lean_object* v_t_89_){
_start:
{
lean_object* v_res_90_; 
v_res_90_ = lp_TensorEngine_TensorEngine_Programs_ResNet_iP(v_L_85_, v_T_86_, v_l_87_, v_r_88_, v_t_89_);
lean_dec(v_t_89_);
lean_dec(v_r_88_);
lean_dec(v_l_87_);
lean_dec(v_T_86_);
lean_dec(v_L_85_);
return v_res_90_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iF(lean_object* v_L_91_, lean_object* v_T_92_, lean_object* v_l_93_, lean_object* v_t_94_){
_start:
{
lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; 
v___x_95_ = lean_unsigned_to_nat(2u);
v___x_96_ = lp_TensorEngine_TensorEngine_Programs_ResNet_posF(v_T_92_, v_l_93_);
v___x_97_ = lp_TensorEngine_TensorEngine_Programs_ResNet_bz(v_L_91_, v_T_92_);
v___x_98_ = lean_nat_mul(v___x_97_, v_t_94_);
lean_dec(v___x_97_);
v___x_99_ = lean_nat_add(v___x_96_, v___x_98_);
lean_dec(v___x_98_);
lean_dec(v___x_96_);
v___x_100_ = lean_nat_add(v___x_95_, v___x_99_);
lean_dec(v___x_99_);
return v___x_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iF___boxed(lean_object* v_L_101_, lean_object* v_T_102_, lean_object* v_l_103_, lean_object* v_t_104_){
_start:
{
lean_object* v_res_105_; 
v_res_105_ = lp_TensorEngine_TensorEngine_Programs_ResNet_iF(v_L_101_, v_T_102_, v_l_103_, v_t_104_);
lean_dec(v_t_104_);
lean_dec(v_l_103_);
lean_dec(v_T_102_);
lean_dec(v_L_101_);
return v_res_105_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iO(lean_object* v_L_106_, lean_object* v_T_107_, lean_object* v_t_108_){
_start:
{
lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___x_112_; lean_object* v___x_113_; lean_object* v___x_114_; 
v___x_109_ = lean_unsigned_to_nat(2u);
v___x_110_ = lp_TensorEngine_TensorEngine_Programs_ResNet_posO(v_L_106_, v_T_107_);
v___x_111_ = lp_TensorEngine_TensorEngine_Programs_ResNet_bz(v_L_106_, v_T_107_);
v___x_112_ = lean_nat_mul(v___x_111_, v_t_108_);
lean_dec(v___x_111_);
v___x_113_ = lean_nat_add(v___x_110_, v___x_112_);
lean_dec(v___x_112_);
lean_dec(v___x_110_);
v___x_114_ = lean_nat_add(v___x_109_, v___x_113_);
lean_dec(v___x_113_);
return v___x_114_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iO___boxed(lean_object* v_L_115_, lean_object* v_T_116_, lean_object* v_t_117_){
_start:
{
lean_object* v_res_118_; 
v_res_118_ = lp_TensorEngine_TensorEngine_Programs_ResNet_iO(v_L_115_, v_T_116_, v_t_117_);
lean_dec(v_t_117_);
lean_dec(v_T_116_);
lean_dec(v_L_115_);
return v_res_118_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iQ(lean_object* v_L_119_, lean_object* v_T_120_, lean_object* v_l_121_, lean_object* v_r_122_, lean_object* v_t_123_){
_start:
{
lean_object* v___x_124_; lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; lean_object* v___x_128_; lean_object* v___x_129_; 
v___x_124_ = lean_unsigned_to_nat(2u);
v___x_125_ = lp_TensorEngine_TensorEngine_Programs_ResNet_posQ(v_L_119_, v_T_120_, v_l_121_, v_r_122_);
v___x_126_ = lp_TensorEngine_TensorEngine_Programs_ResNet_bz(v_L_119_, v_T_120_);
v___x_127_ = lean_nat_mul(v___x_126_, v_t_123_);
lean_dec(v___x_126_);
v___x_128_ = lean_nat_add(v___x_125_, v___x_127_);
lean_dec(v___x_127_);
lean_dec(v___x_125_);
v___x_129_ = lean_nat_add(v___x_124_, v___x_128_);
lean_dec(v___x_128_);
return v___x_129_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iQ___boxed(lean_object* v_L_130_, lean_object* v_T_131_, lean_object* v_l_132_, lean_object* v_r_133_, lean_object* v_t_134_){
_start:
{
lean_object* v_res_135_; 
v_res_135_ = lp_TensorEngine_TensorEngine_Programs_ResNet_iQ(v_L_130_, v_T_131_, v_l_132_, v_r_133_, v_t_134_);
lean_dec(v_t_134_);
lean_dec(v_r_133_);
lean_dec(v_l_132_);
lean_dec(v_T_131_);
lean_dec(v_L_130_);
return v_res_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iB(lean_object* v_L_136_, lean_object* v_T_137_, lean_object* v_l_138_, lean_object* v_t_139_){
_start:
{
lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___x_142_; lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; 
v___x_140_ = lean_unsigned_to_nat(2u);
v___x_141_ = lp_TensorEngine_TensorEngine_Programs_ResNet_posB(v_L_136_, v_T_137_, v_l_138_);
v___x_142_ = lp_TensorEngine_TensorEngine_Programs_ResNet_bz(v_L_136_, v_T_137_);
v___x_143_ = lean_nat_mul(v___x_142_, v_t_139_);
lean_dec(v___x_142_);
v___x_144_ = lean_nat_add(v___x_141_, v___x_143_);
lean_dec(v___x_143_);
lean_dec(v___x_141_);
v___x_145_ = lean_nat_add(v___x_140_, v___x_144_);
lean_dec(v___x_144_);
return v___x_145_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iB___boxed(lean_object* v_L_146_, lean_object* v_T_147_, lean_object* v_l_148_, lean_object* v_t_149_){
_start:
{
lean_object* v_res_150_; 
v_res_150_ = lp_TensorEngine_TensorEngine_Programs_ResNet_iB(v_L_146_, v_T_147_, v_l_148_, v_t_149_);
lean_dec(v_t_149_);
lean_dec(v_l_148_);
lean_dec(v_T_147_);
lean_dec(v_L_146_);
return v_res_150_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_tK(lean_object* v_L_151_, lean_object* v_T_152_){
_start:
{
lean_object* v___x_153_; lean_object* v___x_154_; lean_object* v___x_155_; lean_object* v___x_156_; lean_object* v___x_157_; lean_object* v___x_158_; 
v___x_153_ = lean_unsigned_to_nat(2u);
v___x_154_ = lp_TensorEngine_TensorEngine_Programs_ResNet_bz(v_L_151_, v_T_152_);
v___x_155_ = lean_unsigned_to_nat(1u);
v___x_156_ = lean_nat_add(v_T_152_, v___x_155_);
v___x_157_ = lean_nat_mul(v___x_154_, v___x_156_);
lean_dec(v___x_156_);
lean_dec(v___x_154_);
v___x_158_ = lean_nat_add(v___x_153_, v___x_157_);
lean_dec(v___x_157_);
return v___x_158_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_tK___boxed(lean_object* v_L_159_, lean_object* v_T_160_){
_start:
{
lean_object* v_res_161_; 
v_res_161_ = lp_TensorEngine_TensorEngine_Programs_ResNet_tK(v_L_159_, v_T_160_);
lean_dec(v_T_160_);
lean_dec(v_L_159_);
return v_res_161_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorIdx(lean_object* v_x_162_){
_start:
{
switch(lean_obj_tag(v_x_162_))
{
case 0:
{
lean_object* v___x_163_; 
v___x_163_ = lean_unsigned_to_nat(0u);
return v___x_163_;
}
case 1:
{
lean_object* v___x_164_; 
v___x_164_ = lean_unsigned_to_nat(1u);
return v___x_164_;
}
case 2:
{
lean_object* v___x_165_; 
v___x_165_ = lean_unsigned_to_nat(2u);
return v___x_165_;
}
case 3:
{
lean_object* v___x_166_; 
v___x_166_ = lean_unsigned_to_nat(3u);
return v___x_166_;
}
case 4:
{
lean_object* v___x_167_; 
v___x_167_ = lean_unsigned_to_nat(4u);
return v___x_167_;
}
case 5:
{
lean_object* v___x_168_; 
v___x_168_ = lean_unsigned_to_nat(5u);
return v___x_168_;
}
default: 
{
lean_object* v___x_169_; 
v___x_169_ = lean_unsigned_to_nat(6u);
return v___x_169_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorIdx___boxed(lean_object* v_x_170_){
_start:
{
lean_object* v_res_171_; 
v_res_171_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorIdx(v_x_170_);
lean_dec(v_x_170_);
return v_res_171_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(lean_object* v_t_172_, lean_object* v_k_173_){
_start:
{
switch(lean_obj_tag(v_t_172_))
{
case 2:
{
lean_object* v_t_174_; lean_object* v_l_175_; lean_object* v_r_176_; lean_object* v___x_177_; 
v_t_174_ = lean_ctor_get(v_t_172_, 0);
lean_inc(v_t_174_);
v_l_175_ = lean_ctor_get(v_t_172_, 1);
lean_inc(v_l_175_);
v_r_176_ = lean_ctor_get(v_t_172_, 2);
lean_inc(v_r_176_);
lean_dec_ref_known(v_t_172_, 3);
v___x_177_ = lean_apply_3(v_k_173_, v_t_174_, v_l_175_, v_r_176_);
return v___x_177_;
}
case 3:
{
lean_object* v_t_178_; lean_object* v_l_179_; lean_object* v___x_180_; 
v_t_178_ = lean_ctor_get(v_t_172_, 0);
lean_inc(v_t_178_);
v_l_179_ = lean_ctor_get(v_t_172_, 1);
lean_inc(v_l_179_);
lean_dec_ref_known(v_t_172_, 2);
v___x_180_ = lean_apply_2(v_k_173_, v_t_178_, v_l_179_);
return v___x_180_;
}
case 4:
{
lean_object* v_t_181_; lean_object* v___x_182_; 
v_t_181_ = lean_ctor_get(v_t_172_, 0);
lean_inc(v_t_181_);
lean_dec_ref_known(v_t_172_, 1);
v___x_182_ = lean_apply_1(v_k_173_, v_t_181_);
return v___x_182_;
}
case 5:
{
lean_object* v_t_183_; lean_object* v_l_184_; lean_object* v_r_185_; lean_object* v___x_186_; 
v_t_183_ = lean_ctor_get(v_t_172_, 0);
lean_inc(v_t_183_);
v_l_184_ = lean_ctor_get(v_t_172_, 1);
lean_inc(v_l_184_);
v_r_185_ = lean_ctor_get(v_t_172_, 2);
lean_inc(v_r_185_);
lean_dec_ref_known(v_t_172_, 3);
v___x_186_ = lean_apply_3(v_k_173_, v_t_183_, v_l_184_, v_r_185_);
return v___x_186_;
}
case 6:
{
lean_object* v_t_187_; lean_object* v_l_188_; lean_object* v___x_189_; 
v_t_187_ = lean_ctor_get(v_t_172_, 0);
lean_inc(v_t_187_);
v_l_188_ = lean_ctor_get(v_t_172_, 1);
lean_inc(v_l_188_);
lean_dec_ref_known(v_t_172_, 2);
v___x_189_ = lean_apply_2(v_k_173_, v_t_187_, v_l_188_);
return v___x_189_;
}
default: 
{
lean_dec(v_t_172_);
return v_k_173_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim(lean_object* v_motive_190_, lean_object* v_ctorIdx_191_, lean_object* v_t_192_, lean_object* v_h_193_, lean_object* v_k_194_){
_start:
{
lean_object* v___x_195_; 
v___x_195_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(v_t_192_, v_k_194_);
return v___x_195_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___boxed(lean_object* v_motive_196_, lean_object* v_ctorIdx_197_, lean_object* v_t_198_, lean_object* v_h_199_, lean_object* v_k_200_){
_start:
{
lean_object* v_res_201_; 
v_res_201_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim(v_motive_196_, v_ctorIdx_197_, v_t_198_, v_h_199_, v_k_200_);
lean_dec(v_ctorIdx_197_);
return v_res_201_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_emb_elim___redArg(lean_object* v_t_202_, lean_object* v_emb_203_){
_start:
{
lean_object* v___x_204_; 
v___x_204_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(v_t_202_, v_emb_203_);
return v___x_204_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_emb_elim(lean_object* v_motive_205_, lean_object* v_t_206_, lean_object* v_h_207_, lean_object* v_emb_208_){
_start:
{
lean_object* v___x_209_; 
v___x_209_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(v_t_206_, v_emb_208_);
return v___x_209_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_vec_elim___redArg(lean_object* v_t_210_, lean_object* v_vec_211_){
_start:
{
lean_object* v___x_212_; 
v___x_212_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(v_t_210_, v_vec_211_);
return v___x_212_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_vec_elim(lean_object* v_motive_213_, lean_object* v_t_214_, lean_object* v_h_215_, lean_object* v_vec_216_){
_start:
{
lean_object* v___x_217_; 
v___x_217_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(v_t_214_, v_vec_216_);
return v___x_217_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_pm_elim___redArg(lean_object* v_t_218_, lean_object* v_pm_219_){
_start:
{
lean_object* v___x_220_; 
v___x_220_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(v_t_218_, v_pm_219_);
return v___x_220_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_pm_elim(lean_object* v_motive_221_, lean_object* v_t_222_, lean_object* v_h_223_, lean_object* v_pm_224_){
_start:
{
lean_object* v___x_225_; 
v___x_225_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(v_t_222_, v_pm_224_);
return v___x_225_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_fw_elim___redArg(lean_object* v_t_226_, lean_object* v_fw_227_){
_start:
{
lean_object* v___x_228_; 
v___x_228_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(v_t_226_, v_fw_227_);
return v___x_228_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_fw_elim(lean_object* v_motive_229_, lean_object* v_t_230_, lean_object* v_h_231_, lean_object* v_fw_232_){
_start:
{
lean_object* v___x_233_; 
v___x_233_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(v_t_230_, v_fw_232_);
return v___x_233_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_out_elim___redArg(lean_object* v_t_234_, lean_object* v_out_235_){
_start:
{
lean_object* v___x_236_; 
v___x_236_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(v_t_234_, v_out_235_);
return v___x_236_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_out_elim(lean_object* v_motive_237_, lean_object* v_t_238_, lean_object* v_h_239_, lean_object* v_out_240_){
_start:
{
lean_object* v___x_241_; 
v___x_241_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(v_t_238_, v_out_240_);
return v___x_241_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_qm_elim___redArg(lean_object* v_t_242_, lean_object* v_qm_243_){
_start:
{
lean_object* v___x_244_; 
v___x_244_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(v_t_242_, v_qm_243_);
return v___x_244_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_qm_elim(lean_object* v_motive_245_, lean_object* v_t_246_, lean_object* v_h_247_, lean_object* v_qm_248_){
_start:
{
lean_object* v___x_249_; 
v___x_249_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(v_t_246_, v_qm_248_);
return v___x_249_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_bw_elim___redArg(lean_object* v_t_250_, lean_object* v_bw_251_){
_start:
{
lean_object* v___x_252_; 
v___x_252_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(v_t_250_, v_bw_251_);
return v___x_252_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_Role_bw_elim(lean_object* v_motive_253_, lean_object* v_t_254_, lean_object* v_h_255_, lean_object* v_bw_256_){
_start:
{
lean_object* v___x_257_; 
v___x_257_ = lp_TensorEngine_TensorEngine_Programs_ResNet_Role_ctorElim___redArg(v_t_254_, v_bw_256_);
return v___x_257_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_ResNet_instDecidableEqRole_decEq(lean_object* v_x_258_, lean_object* v_x_259_){
_start:
{
switch(lean_obj_tag(v_x_258_))
{
case 0:
{
switch(lean_obj_tag(v_x_259_))
{
case 0:
{
uint8_t v___x_260_; 
v___x_260_ = 1;
return v___x_260_;
}
case 1:
{
uint8_t v___x_261_; 
v___x_261_ = 0;
return v___x_261_;
}
default: 
{
uint8_t v___x_262_; 
v___x_262_ = 0;
return v___x_262_;
}
}
}
case 1:
{
switch(lean_obj_tag(v_x_259_))
{
case 0:
{
uint8_t v___x_263_; 
v___x_263_ = 0;
return v___x_263_;
}
case 1:
{
uint8_t v___x_264_; 
v___x_264_ = 1;
return v___x_264_;
}
default: 
{
uint8_t v___x_265_; 
v___x_265_ = 0;
return v___x_265_;
}
}
}
case 2:
{
lean_object* v_t_266_; lean_object* v_l_267_; lean_object* v_r_268_; uint8_t v___x_269_; 
v_t_266_ = lean_ctor_get(v_x_258_, 0);
v_l_267_ = lean_ctor_get(v_x_258_, 1);
v_r_268_ = lean_ctor_get(v_x_258_, 2);
v___x_269_ = 0;
switch(lean_obj_tag(v_x_259_))
{
case 0:
{
return v___x_269_;
}
case 1:
{
return v___x_269_;
}
case 2:
{
lean_object* v_t_270_; lean_object* v_l_271_; lean_object* v_r_272_; uint8_t v___x_273_; 
v_t_270_ = lean_ctor_get(v_x_259_, 0);
v_l_271_ = lean_ctor_get(v_x_259_, 1);
v_r_272_ = lean_ctor_get(v_x_259_, 2);
v___x_273_ = lean_nat_dec_eq(v_t_266_, v_t_270_);
if (v___x_273_ == 0)
{
return v___x_269_;
}
else
{
uint8_t v___x_274_; 
v___x_274_ = lean_nat_dec_eq(v_l_267_, v_l_271_);
if (v___x_274_ == 0)
{
return v___x_269_;
}
else
{
uint8_t v___x_275_; 
v___x_275_ = lean_nat_dec_eq(v_r_268_, v_r_272_);
if (v___x_275_ == 0)
{
return v___x_269_;
}
else
{
return v___x_275_;
}
}
}
}
default: 
{
return v___x_269_;
}
}
}
case 3:
{
lean_object* v_t_276_; lean_object* v_l_277_; uint8_t v___x_278_; 
v_t_276_ = lean_ctor_get(v_x_258_, 0);
v_l_277_ = lean_ctor_get(v_x_258_, 1);
v___x_278_ = 0;
switch(lean_obj_tag(v_x_259_))
{
case 0:
{
return v___x_278_;
}
case 1:
{
return v___x_278_;
}
case 3:
{
lean_object* v_t_279_; lean_object* v_l_280_; uint8_t v___x_281_; 
v_t_279_ = lean_ctor_get(v_x_259_, 0);
v_l_280_ = lean_ctor_get(v_x_259_, 1);
v___x_281_ = lean_nat_dec_eq(v_t_276_, v_t_279_);
if (v___x_281_ == 0)
{
return v___x_278_;
}
else
{
uint8_t v___x_282_; 
v___x_282_ = lean_nat_dec_eq(v_l_277_, v_l_280_);
if (v___x_282_ == 0)
{
return v___x_278_;
}
else
{
return v___x_282_;
}
}
}
default: 
{
return v___x_278_;
}
}
}
case 4:
{
lean_object* v_t_283_; uint8_t v___x_284_; 
v_t_283_ = lean_ctor_get(v_x_258_, 0);
v___x_284_ = 0;
switch(lean_obj_tag(v_x_259_))
{
case 0:
{
return v___x_284_;
}
case 1:
{
return v___x_284_;
}
case 4:
{
lean_object* v_t_285_; uint8_t v___x_286_; 
v_t_285_ = lean_ctor_get(v_x_259_, 0);
v___x_286_ = lean_nat_dec_eq(v_t_283_, v_t_285_);
if (v___x_286_ == 0)
{
return v___x_284_;
}
else
{
return v___x_286_;
}
}
default: 
{
return v___x_284_;
}
}
}
case 5:
{
lean_object* v_t_287_; lean_object* v_l_288_; lean_object* v_r_289_; uint8_t v___x_290_; 
v_t_287_ = lean_ctor_get(v_x_258_, 0);
v_l_288_ = lean_ctor_get(v_x_258_, 1);
v_r_289_ = lean_ctor_get(v_x_258_, 2);
v___x_290_ = 0;
switch(lean_obj_tag(v_x_259_))
{
case 0:
{
return v___x_290_;
}
case 1:
{
return v___x_290_;
}
case 5:
{
lean_object* v_t_291_; lean_object* v_l_292_; lean_object* v_r_293_; uint8_t v___x_294_; 
v_t_291_ = lean_ctor_get(v_x_259_, 0);
v_l_292_ = lean_ctor_get(v_x_259_, 1);
v_r_293_ = lean_ctor_get(v_x_259_, 2);
v___x_294_ = lean_nat_dec_eq(v_t_287_, v_t_291_);
if (v___x_294_ == 0)
{
return v___x_290_;
}
else
{
uint8_t v___x_295_; 
v___x_295_ = lean_nat_dec_eq(v_l_288_, v_l_292_);
if (v___x_295_ == 0)
{
return v___x_290_;
}
else
{
uint8_t v___x_296_; 
v___x_296_ = lean_nat_dec_eq(v_r_289_, v_r_293_);
if (v___x_296_ == 0)
{
return v___x_290_;
}
else
{
return v___x_296_;
}
}
}
}
default: 
{
return v___x_290_;
}
}
}
default: 
{
lean_object* v_t_297_; lean_object* v_l_298_; uint8_t v___x_299_; 
v_t_297_ = lean_ctor_get(v_x_258_, 0);
v_l_298_ = lean_ctor_get(v_x_258_, 1);
v___x_299_ = 0;
switch(lean_obj_tag(v_x_259_))
{
case 0:
{
return v___x_299_;
}
case 1:
{
return v___x_299_;
}
case 6:
{
lean_object* v_t_300_; lean_object* v_l_301_; uint8_t v___x_302_; 
v_t_300_ = lean_ctor_get(v_x_259_, 0);
v_l_301_ = lean_ctor_get(v_x_259_, 1);
v___x_302_ = lean_nat_dec_eq(v_t_297_, v_t_300_);
if (v___x_302_ == 0)
{
return v___x_299_;
}
else
{
uint8_t v___x_303_; 
v___x_303_ = lean_nat_dec_eq(v_l_298_, v_l_301_);
if (v___x_303_ == 0)
{
return v___x_299_;
}
else
{
return v___x_303_;
}
}
}
default: 
{
return v___x_299_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_instDecidableEqRole_decEq___boxed(lean_object* v_x_304_, lean_object* v_x_305_){
_start:
{
uint8_t v_res_306_; lean_object* v_r_307_; 
v_res_306_ = lp_TensorEngine_TensorEngine_Programs_ResNet_instDecidableEqRole_decEq(v_x_304_, v_x_305_);
lean_dec(v_x_305_);
lean_dec(v_x_304_);
v_r_307_ = lean_box(v_res_306_);
return v_r_307_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_ResNet_instDecidableEqRole(lean_object* v_x_308_, lean_object* v_x_309_){
_start:
{
uint8_t v___x_310_; 
v___x_310_ = lp_TensorEngine_TensorEngine_Programs_ResNet_instDecidableEqRole_decEq(v_x_308_, v_x_309_);
return v___x_310_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_instDecidableEqRole___boxed(lean_object* v_x_311_, lean_object* v_x_312_){
_start:
{
uint8_t v_res_313_; lean_object* v_r_314_; 
v_res_313_ = lp_TensorEngine_TensorEngine_Programs_ResNet_instDecidableEqRole(v_x_311_, v_x_312_);
lean_dec(v_x_312_);
lean_dec(v_x_311_);
v_r_314_ = lean_box(v_res_313_);
return v_r_314_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_dec(lean_object* v_L_315_, lean_object* v_T_316_, lean_object* v_k_317_){
_start:
{
lean_object* v___x_318_; uint8_t v___x_319_; 
v___x_318_ = lean_unsigned_to_nat(0u);
v___x_319_ = lean_nat_dec_eq(v_k_317_, v___x_318_);
if (v___x_319_ == 0)
{
lean_object* v___x_320_; uint8_t v___x_321_; 
v___x_320_ = lean_unsigned_to_nat(1u);
v___x_321_ = lean_nat_dec_eq(v_k_317_, v___x_320_);
if (v___x_321_ == 0)
{
lean_object* v___x_322_; lean_object* v___x_323_; lean_object* v___x_324_; lean_object* v___x_325_; lean_object* v___x_326_; lean_object* v___x_327_; uint8_t v___x_328_; 
v___x_322_ = lean_unsigned_to_nat(2u);
v___x_323_ = lean_nat_sub(v_k_317_, v___x_322_);
v___x_324_ = lp_TensorEngine_TensorEngine_Programs_ResNet_bz(v_L_315_, v_T_316_);
v___x_325_ = lean_nat_mod(v___x_323_, v___x_324_);
v___x_326_ = lean_nat_add(v_T_316_, v___x_320_);
v___x_327_ = lean_nat_mul(v_L_315_, v___x_326_);
v___x_328_ = lean_nat_dec_lt(v___x_325_, v___x_327_);
if (v___x_328_ == 0)
{
uint8_t v___x_329_; 
v___x_329_ = lean_nat_dec_eq(v___x_325_, v___x_327_);
if (v___x_329_ == 0)
{
lean_object* v___x_330_; lean_object* v___x_331_; lean_object* v___x_332_; uint8_t v___x_333_; 
v___x_330_ = lean_nat_sub(v___x_325_, v___x_327_);
lean_dec(v___x_327_);
lean_dec(v___x_325_);
v___x_331_ = lean_nat_sub(v___x_330_, v___x_320_);
lean_dec(v___x_330_);
v___x_332_ = lean_nat_mod(v___x_331_, v___x_326_);
v___x_333_ = lean_nat_dec_lt(v___x_332_, v_T_316_);
if (v___x_333_ == 0)
{
lean_object* v___x_334_; lean_object* v___x_335_; lean_object* v___x_336_; lean_object* v___x_337_; lean_object* v___x_338_; 
lean_dec(v___x_332_);
v___x_334_ = lean_nat_div(v___x_323_, v___x_324_);
lean_dec(v___x_324_);
lean_dec(v___x_323_);
v___x_335_ = lean_nat_sub(v_L_315_, v___x_320_);
v___x_336_ = lean_nat_div(v___x_331_, v___x_326_);
lean_dec(v___x_326_);
lean_dec(v___x_331_);
v___x_337_ = lean_nat_sub(v___x_335_, v___x_336_);
lean_dec(v___x_336_);
lean_dec(v___x_335_);
v___x_338_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_338_, 0, v___x_334_);
lean_ctor_set(v___x_338_, 1, v___x_337_);
return v___x_338_;
}
else
{
lean_object* v___x_339_; lean_object* v___x_340_; lean_object* v___x_341_; lean_object* v___x_342_; lean_object* v___x_343_; 
v___x_339_ = lean_nat_div(v___x_323_, v___x_324_);
lean_dec(v___x_324_);
lean_dec(v___x_323_);
v___x_340_ = lean_nat_sub(v_L_315_, v___x_320_);
v___x_341_ = lean_nat_div(v___x_331_, v___x_326_);
lean_dec(v___x_326_);
lean_dec(v___x_331_);
v___x_342_ = lean_nat_sub(v___x_340_, v___x_341_);
lean_dec(v___x_341_);
lean_dec(v___x_340_);
v___x_343_ = lean_alloc_ctor(5, 3, 0);
lean_ctor_set(v___x_343_, 0, v___x_339_);
lean_ctor_set(v___x_343_, 1, v___x_342_);
lean_ctor_set(v___x_343_, 2, v___x_332_);
return v___x_343_;
}
}
else
{
lean_object* v___x_344_; lean_object* v___x_345_; 
lean_dec(v___x_327_);
lean_dec(v___x_326_);
lean_dec(v___x_325_);
v___x_344_ = lean_nat_div(v___x_323_, v___x_324_);
lean_dec(v___x_324_);
lean_dec(v___x_323_);
v___x_345_ = lean_alloc_ctor(4, 1, 0);
lean_ctor_set(v___x_345_, 0, v___x_344_);
return v___x_345_;
}
}
else
{
lean_object* v___x_346_; uint8_t v___x_347_; 
lean_dec(v___x_327_);
v___x_346_ = lean_nat_mod(v___x_325_, v___x_326_);
v___x_347_ = lean_nat_dec_lt(v___x_346_, v_T_316_);
if (v___x_347_ == 0)
{
lean_object* v___x_348_; lean_object* v___x_349_; lean_object* v___x_350_; 
lean_dec(v___x_346_);
v___x_348_ = lean_nat_div(v___x_323_, v___x_324_);
lean_dec(v___x_324_);
lean_dec(v___x_323_);
v___x_349_ = lean_nat_div(v___x_325_, v___x_326_);
lean_dec(v___x_326_);
lean_dec(v___x_325_);
v___x_350_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_350_, 0, v___x_348_);
lean_ctor_set(v___x_350_, 1, v___x_349_);
return v___x_350_;
}
else
{
lean_object* v___x_351_; lean_object* v___x_352_; lean_object* v___x_353_; 
v___x_351_ = lean_nat_div(v___x_323_, v___x_324_);
lean_dec(v___x_324_);
lean_dec(v___x_323_);
v___x_352_ = lean_nat_div(v___x_325_, v___x_326_);
lean_dec(v___x_326_);
lean_dec(v___x_325_);
v___x_353_ = lean_alloc_ctor(2, 3, 0);
lean_ctor_set(v___x_353_, 0, v___x_351_);
lean_ctor_set(v___x_353_, 1, v___x_352_);
lean_ctor_set(v___x_353_, 2, v___x_346_);
return v___x_353_;
}
}
}
else
{
lean_object* v___x_354_; 
v___x_354_ = lean_box(1);
return v___x_354_;
}
}
else
{
lean_object* v___x_355_; 
v___x_355_ = lean_box(0);
return v___x_355_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_dec___boxed(lean_object* v_L_356_, lean_object* v_T_357_, lean_object* v_k_358_){
_start:
{
lean_object* v_res_359_; 
v_res_359_ = lp_TensorEngine_TensorEngine_Programs_ResNet_dec(v_L_356_, v_T_357_, v_k_358_);
lean_dec(v_k_358_);
lean_dec(v_T_357_);
lean_dec(v_L_356_);
return v_res_359_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Basic_Real_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_NormNum(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Layout(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Basic_Real_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Tactic_NormNum(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
