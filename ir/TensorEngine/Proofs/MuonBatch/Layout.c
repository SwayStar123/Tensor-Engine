// Lean compiler output
// Module: TensorEngine.Proofs.MuonBatch.Layout
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.General.X.Algebra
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
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_div(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bsz(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bsz___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bS(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bS___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_fIdx(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_fIdx___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_outIdx(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_outIdx___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_pIdx(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_pIdx___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_qIdx(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_qIdx___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bIdx(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bIdx___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tK(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tK___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_stepOf(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_stepOf___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_posOf(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_posOf___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_instDecidableIsW(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_instDecidableIsW___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tMat(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tMat___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tTr(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tTr___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bsz(lean_object* v_L_1_){
_start:
{
lean_object* v_S_2_; lean_object* v___x_3_; lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v_S_2_ = lean_ctor_get(v_L_1_, 1);
v___x_3_ = lean_unsigned_to_nat(2u);
v___x_4_ = lean_nat_mul(v___x_3_, v_S_2_);
v___x_5_ = lean_unsigned_to_nat(3u);
v___x_6_ = lean_nat_add(v___x_4_, v___x_5_);
lean_dec(v___x_4_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bsz___boxed(lean_object* v_L_7_){
_start:
{
lean_object* v_res_8_; 
v_res_8_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bsz(v_L_7_);
lean_dec_ref(v_L_7_);
return v_res_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bS(lean_object* v_L_9_, lean_object* v_t_10_){
_start:
{
lean_object* v_e_11_; lean_object* v___x_12_; lean_object* v___x_13_; lean_object* v___x_14_; 
v_e_11_ = lean_ctor_get(v_L_9_, 0);
v___x_12_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bsz(v_L_9_);
v___x_13_ = lean_nat_mul(v___x_12_, v_t_10_);
lean_dec(v___x_12_);
v___x_14_ = lean_nat_add(v_e_11_, v___x_13_);
lean_dec(v___x_13_);
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bS___boxed(lean_object* v_L_15_, lean_object* v_t_16_){
_start:
{
lean_object* v_res_17_; 
v_res_17_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bS(v_L_15_, v_t_16_);
lean_dec(v_t_16_);
lean_dec_ref(v_L_15_);
return v_res_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_fIdx(lean_object* v_L_18_, lean_object* v_t_19_){
_start:
{
lean_object* v_e_20_; lean_object* v_S_21_; lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; 
v_e_20_ = lean_ctor_get(v_L_18_, 0);
v_S_21_ = lean_ctor_get(v_L_18_, 1);
v___x_22_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bsz(v_L_18_);
v___x_23_ = lean_nat_mul(v___x_22_, v_t_19_);
lean_dec(v___x_22_);
v___x_24_ = lean_nat_add(v_S_21_, v___x_23_);
lean_dec(v___x_23_);
v___x_25_ = lean_nat_add(v_e_20_, v___x_24_);
lean_dec(v___x_24_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_fIdx___boxed(lean_object* v_L_26_, lean_object* v_t_27_){
_start:
{
lean_object* v_res_28_; 
v_res_28_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_fIdx(v_L_26_, v_t_27_);
lean_dec(v_t_27_);
lean_dec_ref(v_L_26_);
return v_res_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_outIdx(lean_object* v_L_29_, lean_object* v_t_30_){
_start:
{
lean_object* v_e_31_; lean_object* v_S_32_; lean_object* v___x_33_; lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; lean_object* v___x_37_; lean_object* v___x_38_; 
v_e_31_ = lean_ctor_get(v_L_29_, 0);
v_S_32_ = lean_ctor_get(v_L_29_, 1);
v___x_33_ = lean_unsigned_to_nat(1u);
v___x_34_ = lean_nat_add(v_S_32_, v___x_33_);
v___x_35_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bsz(v_L_29_);
v___x_36_ = lean_nat_mul(v___x_35_, v_t_30_);
lean_dec(v___x_35_);
v___x_37_ = lean_nat_add(v___x_34_, v___x_36_);
lean_dec(v___x_36_);
lean_dec(v___x_34_);
v___x_38_ = lean_nat_add(v_e_31_, v___x_37_);
lean_dec(v___x_37_);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_outIdx___boxed(lean_object* v_L_39_, lean_object* v_t_40_){
_start:
{
lean_object* v_res_41_; 
v_res_41_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_outIdx(v_L_39_, v_t_40_);
lean_dec(v_t_40_);
lean_dec_ref(v_L_39_);
return v_res_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_pIdx(lean_object* v_L_42_, lean_object* v_r_43_, lean_object* v_t_44_){
_start:
{
lean_object* v_e_45_; lean_object* v___x_46_; lean_object* v___x_47_; lean_object* v___x_48_; lean_object* v___x_49_; 
v_e_45_ = lean_ctor_get(v_L_42_, 0);
v___x_46_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bsz(v_L_42_);
v___x_47_ = lean_nat_mul(v___x_46_, v_t_44_);
lean_dec(v___x_46_);
v___x_48_ = lean_nat_add(v_r_43_, v___x_47_);
lean_dec(v___x_47_);
v___x_49_ = lean_nat_add(v_e_45_, v___x_48_);
lean_dec(v___x_48_);
return v___x_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_pIdx___boxed(lean_object* v_L_50_, lean_object* v_r_51_, lean_object* v_t_52_){
_start:
{
lean_object* v_res_53_; 
v_res_53_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_pIdx(v_L_50_, v_r_51_, v_t_52_);
lean_dec(v_t_52_);
lean_dec(v_r_51_);
lean_dec_ref(v_L_50_);
return v_res_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_qIdx(lean_object* v_L_54_, lean_object* v_r_55_, lean_object* v_t_56_){
_start:
{
lean_object* v_e_57_; lean_object* v_S_58_; lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___x_65_; 
v_e_57_ = lean_ctor_get(v_L_54_, 0);
v_S_58_ = lean_ctor_get(v_L_54_, 1);
v___x_59_ = lean_unsigned_to_nat(2u);
v___x_60_ = lean_nat_add(v_S_58_, v___x_59_);
v___x_61_ = lean_nat_add(v___x_60_, v_r_55_);
lean_dec(v___x_60_);
v___x_62_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bsz(v_L_54_);
v___x_63_ = lean_nat_mul(v___x_62_, v_t_56_);
lean_dec(v___x_62_);
v___x_64_ = lean_nat_add(v___x_61_, v___x_63_);
lean_dec(v___x_63_);
lean_dec(v___x_61_);
v___x_65_ = lean_nat_add(v_e_57_, v___x_64_);
lean_dec(v___x_64_);
return v___x_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_qIdx___boxed(lean_object* v_L_66_, lean_object* v_r_67_, lean_object* v_t_68_){
_start:
{
lean_object* v_res_69_; 
v_res_69_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_qIdx(v_L_66_, v_r_67_, v_t_68_);
lean_dec(v_t_68_);
lean_dec(v_r_67_);
lean_dec_ref(v_L_66_);
return v_res_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bIdx(lean_object* v_L_70_, lean_object* v_t_71_){
_start:
{
lean_object* v_e_72_; lean_object* v_S_73_; lean_object* v___x_74_; lean_object* v___x_75_; lean_object* v___x_76_; lean_object* v___x_77_; lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___x_80_; 
v_e_72_ = lean_ctor_get(v_L_70_, 0);
v_S_73_ = lean_ctor_get(v_L_70_, 1);
v___x_74_ = lean_unsigned_to_nat(2u);
v___x_75_ = lean_nat_mul(v___x_74_, v_S_73_);
v___x_76_ = lean_nat_add(v___x_75_, v___x_74_);
lean_dec(v___x_75_);
v___x_77_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bsz(v_L_70_);
v___x_78_ = lean_nat_mul(v___x_77_, v_t_71_);
lean_dec(v___x_77_);
v___x_79_ = lean_nat_add(v___x_76_, v___x_78_);
lean_dec(v___x_78_);
lean_dec(v___x_76_);
v___x_80_ = lean_nat_add(v_e_72_, v___x_79_);
lean_dec(v___x_79_);
return v___x_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bIdx___boxed(lean_object* v_L_81_, lean_object* v_t_82_){
_start:
{
lean_object* v_res_83_; 
v_res_83_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bIdx(v_L_81_, v_t_82_);
lean_dec(v_t_82_);
lean_dec_ref(v_L_81_);
return v_res_83_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tK(lean_object* v_L_84_){
_start:
{
lean_object* v_e_85_; lean_object* v_nb_86_; lean_object* v___x_87_; lean_object* v___x_88_; lean_object* v___x_89_; 
v_e_85_ = lean_ctor_get(v_L_84_, 0);
v_nb_86_ = lean_ctor_get(v_L_84_, 2);
v___x_87_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bsz(v_L_84_);
v___x_88_ = lean_nat_mul(v___x_87_, v_nb_86_);
lean_dec(v___x_87_);
v___x_89_ = lean_nat_add(v_e_85_, v___x_88_);
lean_dec(v___x_88_);
return v___x_89_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tK___boxed(lean_object* v_L_90_){
_start:
{
lean_object* v_res_91_; 
v_res_91_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tK(v_L_90_);
lean_dec_ref(v_L_90_);
return v_res_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_stepOf(lean_object* v_L_92_, lean_object* v_k_93_){
_start:
{
lean_object* v_e_94_; lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; 
v_e_94_ = lean_ctor_get(v_L_92_, 0);
v___x_95_ = lean_nat_sub(v_k_93_, v_e_94_);
v___x_96_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bsz(v_L_92_);
v___x_97_ = lean_nat_div(v___x_95_, v___x_96_);
lean_dec(v___x_96_);
lean_dec(v___x_95_);
return v___x_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_stepOf___boxed(lean_object* v_L_98_, lean_object* v_k_99_){
_start:
{
lean_object* v_res_100_; 
v_res_100_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_stepOf(v_L_98_, v_k_99_);
lean_dec(v_k_99_);
lean_dec_ref(v_L_98_);
return v_res_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_posOf(lean_object* v_L_101_, lean_object* v_k_102_){
_start:
{
lean_object* v_e_103_; lean_object* v___x_104_; lean_object* v___x_105_; lean_object* v___x_106_; 
v_e_103_ = lean_ctor_get(v_L_101_, 0);
v___x_104_ = lean_nat_sub(v_k_102_, v_e_103_);
v___x_105_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_bsz(v_L_101_);
v___x_106_ = lean_nat_mod(v___x_104_, v___x_105_);
lean_dec(v___x_105_);
lean_dec(v___x_104_);
return v___x_106_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_posOf___boxed(lean_object* v_L_107_, lean_object* v_k_108_){
_start:
{
lean_object* v_res_109_; 
v_res_109_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_posOf(v_L_107_, v_k_108_);
lean_dec(v_k_108_);
lean_dec_ref(v_L_107_);
return v_res_109_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_instDecidableIsW(lean_object* v_L_110_, lean_object* v_k_111_){
_start:
{
lean_object* v_e_112_; lean_object* v_S_113_; uint8_t v___x_114_; 
v_e_112_ = lean_ctor_get(v_L_110_, 0);
v_S_113_ = lean_ctor_get(v_L_110_, 1);
v___x_114_ = lean_nat_dec_le(v_e_112_, v_k_111_);
if (v___x_114_ == 0)
{
return v___x_114_;
}
else
{
lean_object* v___x_115_; uint8_t v___x_116_; 
v___x_115_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_posOf(v_L_110_, v_k_111_);
v___x_116_ = lean_nat_dec_eq(v___x_115_, v_S_113_);
if (v___x_116_ == 0)
{
lean_object* v___x_117_; lean_object* v___x_118_; lean_object* v___x_119_; uint8_t v___x_120_; 
v___x_117_ = lean_unsigned_to_nat(2u);
v___x_118_ = lean_nat_mul(v___x_117_, v_S_113_);
v___x_119_ = lean_nat_add(v___x_118_, v___x_117_);
lean_dec(v___x_118_);
v___x_120_ = lean_nat_dec_eq(v___x_115_, v___x_119_);
lean_dec(v___x_119_);
lean_dec(v___x_115_);
if (v___x_120_ == 0)
{
return v___x_120_;
}
else
{
lean_object* v___x_121_; uint8_t v___x_122_; 
v___x_121_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_stepOf(v_L_110_, v_k_111_);
v___x_122_ = lean_nat_dec_lt(v___x_121_, v_S_113_);
lean_dec(v___x_121_);
return v___x_122_;
}
}
else
{
lean_dec(v___x_115_);
return v___x_116_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_instDecidableIsW___boxed(lean_object* v_L_123_, lean_object* v_k_124_){
_start:
{
uint8_t v_res_125_; lean_object* v_r_126_; 
v_res_125_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_instDecidableIsW(v_L_123_, v_k_124_);
lean_dec(v_k_124_);
lean_dec_ref(v_L_123_);
v_r_126_ = lean_box(v_res_125_);
return v_r_126_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tMat(lean_object* v_L_127_, lean_object* v_k_128_){
_start:
{
uint8_t v___x_129_; 
v___x_129_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_instDecidableIsW(v_L_127_, v_k_128_);
if (v___x_129_ == 0)
{
lean_object* v___x_130_; lean_object* v___x_131_; lean_object* v___x_132_; uint8_t v___x_133_; 
v___x_130_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tK(v_L_127_);
v___x_131_ = lean_unsigned_to_nat(1u);
v___x_132_ = lean_nat_add(v_k_128_, v___x_131_);
v___x_133_ = lean_nat_dec_le(v___x_132_, v___x_130_);
if (v___x_133_ == 0)
{
lean_dec(v___x_132_);
return v___x_130_;
}
else
{
lean_dec(v___x_130_);
return v___x_132_;
}
}
else
{
lean_object* v___x_134_; lean_object* v___x_135_; lean_object* v___x_136_; lean_object* v___x_137_; lean_object* v___x_138_; 
v___x_134_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tK(v_L_127_);
v___x_135_ = lean_unsigned_to_nat(1u);
v___x_136_ = lean_nat_add(v___x_134_, v___x_135_);
lean_dec(v___x_134_);
v___x_137_ = lean_unsigned_to_nat(0u);
v___x_138_ = lean_nat_mod(v___x_137_, v___x_136_);
lean_dec(v___x_136_);
return v___x_138_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tMat___boxed(lean_object* v_L_139_, lean_object* v_k_140_){
_start:
{
lean_object* v_res_141_; 
v_res_141_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tMat(v_L_139_, v_k_140_);
lean_dec(v_k_140_);
lean_dec_ref(v_L_139_);
return v_res_141_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tTr(lean_object* v_L_142_, lean_object* v_k_143_){
_start:
{
lean_object* v_e_144_; lean_object* v_S_145_; uint8_t v___x_146_; 
v_e_144_ = lean_ctor_get(v_L_142_, 0);
v_S_145_ = lean_ctor_get(v_L_142_, 1);
v___x_146_ = lean_nat_dec_le(v_e_144_, v_k_143_);
if (v___x_146_ == 0)
{
return v___x_146_;
}
else
{
lean_object* v___x_147_; lean_object* v___x_148_; lean_object* v___x_149_; lean_object* v___x_150_; uint8_t v___x_151_; 
v___x_147_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_posOf(v_L_142_, v_k_143_);
v___x_148_ = lean_unsigned_to_nat(2u);
v___x_149_ = lean_nat_mul(v___x_148_, v_S_145_);
v___x_150_ = lean_nat_add(v___x_149_, v___x_148_);
lean_dec(v___x_149_);
v___x_151_ = lean_nat_dec_eq(v___x_147_, v___x_150_);
lean_dec(v___x_150_);
lean_dec(v___x_147_);
if (v___x_151_ == 0)
{
return v___x_151_;
}
else
{
lean_object* v___x_152_; uint8_t v___x_153_; 
v___x_152_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_stepOf(v_L_142_, v_k_143_);
v___x_153_ = lean_nat_dec_lt(v___x_152_, v_S_145_);
lean_dec(v___x_152_);
return v___x_153_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tTr___boxed(lean_object* v_L_154_, lean_object* v_k_155_){
_start:
{
uint8_t v_res_156_; lean_object* v_r_157_; 
v_res_156_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_tTr(v_L_154_, v_k_155_);
lean_dec(v_k_155_);
lean_dec_ref(v_L_154_);
v_r_157_ = lean_box(v_res_156_);
return v_r_157_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_Algebra(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_Layout(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_Algebra(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
