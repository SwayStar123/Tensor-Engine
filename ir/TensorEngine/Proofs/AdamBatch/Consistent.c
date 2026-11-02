// Lean compiler output
// Module: TensorEngine.Proofs.AdamBatch.Consistent
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamBatch.OuterDefs public import TensorEngine.Proofs.Programs.Adam.OuterRec public import TensorEngine.Proofs.Programs.Adam.ThetaCongr public import TensorEngine.Proofs.Programs.Degenerate.FrozenRows public import TensorEngine.Proofs.Programs.Outer.Basic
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
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lean_nat_mul(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_div(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_embA___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_embA___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_embA(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_embA___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_embB___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_embB___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_embB(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_embB___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_evIdx___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_evIdx___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_evIdx(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_evIdx___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_evDec___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_evDec___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_evDec(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_evDec___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairF___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairF___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairF(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairF___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairG___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairG___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairG(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairG___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_embA___redArg(lean_object* v_c_1_, lean_object* v_t_2_, lean_object* v_a_3_, lean_object* v_e_4_){
_start:
{
lean_object* v_B_5_; lean_object* v___x_6_; uint8_t v___x_7_; 
v_B_5_ = lean_ctor_get(v_c_1_, 0);
v___x_6_ = lean_nat_mul(v_t_2_, v_B_5_);
v___x_7_ = lean_nat_dec_lt(v_e_4_, v___x_6_);
lean_dec(v___x_6_);
if (v___x_7_ == 0)
{
lean_object* v___x_8_; 
lean_dec(v_e_4_);
lean_dec(v_a_3_);
v___x_8_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_8_;
}
else
{
lean_object* v___x_9_; 
v___x_9_ = lean_apply_1(v_a_3_, v_e_4_);
return v___x_9_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_embA___redArg___boxed(lean_object* v_c_10_, lean_object* v_t_11_, lean_object* v_a_12_, lean_object* v_e_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_embA___redArg(v_c_10_, v_t_11_, v_a_12_, v_e_13_);
lean_dec(v_t_11_);
lean_dec_ref(v_c_10_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_embA(lean_object* v_d_15_, lean_object* v_c_16_, lean_object* v_t_17_, lean_object* v_a_18_, lean_object* v_e_19_){
_start:
{
lean_object* v___x_20_; 
v___x_20_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_embA___redArg(v_c_16_, v_t_17_, v_a_18_, v_e_19_);
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_embA___boxed(lean_object* v_d_21_, lean_object* v_c_22_, lean_object* v_t_23_, lean_object* v_a_24_, lean_object* v_e_25_){
_start:
{
lean_object* v_res_26_; 
v_res_26_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_embA(v_d_21_, v_c_22_, v_t_23_, v_a_24_, v_e_25_);
lean_dec(v_t_23_);
lean_dec_ref(v_c_22_);
lean_dec(v_d_21_);
return v_res_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_embB___redArg(lean_object* v_c_27_, lean_object* v_t_28_, lean_object* v_b_29_, lean_object* v_e_30_){
_start:
{
lean_object* v_B_31_; lean_object* v___x_32_; uint8_t v___x_33_; 
v_B_31_ = lean_ctor_get(v_c_27_, 0);
v___x_32_ = lean_nat_mul(v_t_28_, v_B_31_);
v___x_33_ = lean_nat_dec_le(v___x_32_, v_e_30_);
if (v___x_33_ == 0)
{
lean_object* v___x_34_; 
lean_dec(v___x_32_);
lean_dec(v_b_29_);
v___x_34_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_34_;
}
else
{
lean_object* v___x_35_; uint8_t v___x_36_; 
v___x_35_ = lean_nat_add(v___x_32_, v___x_32_);
v___x_36_ = lean_nat_dec_lt(v_e_30_, v___x_35_);
lean_dec(v___x_35_);
if (v___x_36_ == 0)
{
lean_object* v___x_37_; 
lean_dec(v___x_32_);
lean_dec(v_b_29_);
v___x_37_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_37_;
}
else
{
lean_object* v___x_38_; lean_object* v___x_39_; 
v___x_38_ = lean_nat_sub(v_e_30_, v___x_32_);
lean_dec(v___x_32_);
v___x_39_ = lean_apply_1(v_b_29_, v___x_38_);
return v___x_39_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_embB___redArg___boxed(lean_object* v_c_40_, lean_object* v_t_41_, lean_object* v_b_42_, lean_object* v_e_43_){
_start:
{
lean_object* v_res_44_; 
v_res_44_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_embB___redArg(v_c_40_, v_t_41_, v_b_42_, v_e_43_);
lean_dec(v_e_43_);
lean_dec(v_t_41_);
lean_dec_ref(v_c_40_);
return v_res_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_embB(lean_object* v_d_45_, lean_object* v_c_46_, lean_object* v_t_47_, lean_object* v_b_48_, lean_object* v_e_49_){
_start:
{
lean_object* v___x_50_; 
v___x_50_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_embB___redArg(v_c_46_, v_t_47_, v_b_48_, v_e_49_);
return v___x_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_embB___boxed(lean_object* v_d_51_, lean_object* v_c_52_, lean_object* v_t_53_, lean_object* v_b_54_, lean_object* v_e_55_){
_start:
{
lean_object* v_res_56_; 
v_res_56_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_embB(v_d_51_, v_c_52_, v_t_53_, v_b_54_, v_e_55_);
lean_dec(v_e_55_);
lean_dec(v_t_53_);
lean_dec_ref(v_c_52_);
lean_dec(v_d_51_);
return v_res_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_evIdx___redArg(lean_object* v_c_57_, lean_object* v_o_58_, lean_object* v_t_59_){
_start:
{
lean_object* v_B_60_; lean_object* v_fst_61_; lean_object* v_snd_62_; lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; uint8_t v___x_67_; 
v_B_60_ = lean_ctor_get(v_c_57_, 0);
v_fst_61_ = lean_ctor_get(v_o_58_, 0);
v_snd_62_ = lean_ctor_get(v_o_58_, 1);
v___x_63_ = lean_unsigned_to_nat(3u);
v___x_64_ = lean_nat_mul(v_t_59_, v_B_60_);
v___x_65_ = lean_nat_add(v___x_64_, v_snd_62_);
lean_dec(v___x_64_);
v___x_66_ = lean_nat_mul(v___x_63_, v___x_65_);
lean_dec(v___x_65_);
v___x_67_ = lean_unbox(v_fst_61_);
if (v___x_67_ == 0)
{
lean_object* v___x_68_; lean_object* v___x_69_; 
v___x_68_ = lean_unsigned_to_nat(2u);
v___x_69_ = lean_nat_add(v___x_66_, v___x_68_);
lean_dec(v___x_66_);
return v___x_69_;
}
else
{
return v___x_66_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_evIdx___redArg___boxed(lean_object* v_c_70_, lean_object* v_o_71_, lean_object* v_t_72_){
_start:
{
lean_object* v_res_73_; 
v_res_73_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_evIdx___redArg(v_c_70_, v_o_71_, v_t_72_);
lean_dec(v_t_72_);
lean_dec_ref(v_o_71_);
lean_dec_ref(v_c_70_);
return v_res_73_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_evIdx(lean_object* v_d_74_, lean_object* v_c_75_, lean_object* v_o_76_, lean_object* v_t_77_){
_start:
{
lean_object* v___x_78_; 
v___x_78_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_evIdx___redArg(v_c_75_, v_o_76_, v_t_77_);
return v___x_78_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_evIdx___boxed(lean_object* v_d_79_, lean_object* v_c_80_, lean_object* v_o_81_, lean_object* v_t_82_){
_start:
{
lean_object* v_res_83_; 
v_res_83_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_evIdx(v_d_79_, v_c_80_, v_o_81_, v_t_82_);
lean_dec(v_t_82_);
lean_dec_ref(v_o_81_);
lean_dec_ref(v_c_80_);
lean_dec(v_d_79_);
return v_res_83_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_evDec___redArg(lean_object* v_c_84_, lean_object* v_q_85_){
_start:
{
lean_object* v___x_86_; lean_object* v___x_87_; lean_object* v___x_88_; uint8_t v___x_89_; 
v___x_86_ = lean_unsigned_to_nat(3u);
v___x_87_ = lean_nat_mod(v_q_85_, v___x_86_);
v___x_88_ = lean_unsigned_to_nat(1u);
v___x_89_ = lean_nat_dec_eq(v___x_87_, v___x_88_);
if (v___x_89_ == 0)
{
lean_object* v_B_90_; lean_object* v___x_91_; uint8_t v___x_92_; lean_object* v___x_93_; lean_object* v___x_94_; lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; lean_object* v___x_98_; lean_object* v___x_99_; 
v_B_90_ = lean_ctor_get(v_c_84_, 0);
v___x_91_ = lean_unsigned_to_nat(0u);
v___x_92_ = lean_nat_dec_eq(v___x_87_, v___x_91_);
lean_dec(v___x_87_);
v___x_93_ = lean_nat_div(v_q_85_, v___x_86_);
v___x_94_ = lean_nat_mod(v___x_93_, v_B_90_);
v___x_95_ = lean_box(v___x_92_);
v___x_96_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_96_, 0, v___x_95_);
lean_ctor_set(v___x_96_, 1, v___x_94_);
v___x_97_ = lean_nat_div(v___x_93_, v_B_90_);
lean_dec(v___x_93_);
v___x_98_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_98_, 0, v___x_96_);
lean_ctor_set(v___x_98_, 1, v___x_97_);
v___x_99_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_99_, 0, v___x_98_);
return v___x_99_;
}
else
{
lean_object* v___x_100_; 
lean_dec(v___x_87_);
v___x_100_ = lean_box(0);
return v___x_100_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_evDec___redArg___boxed(lean_object* v_c_101_, lean_object* v_q_102_){
_start:
{
lean_object* v_res_103_; 
v_res_103_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_evDec___redArg(v_c_101_, v_q_102_);
lean_dec(v_q_102_);
lean_dec_ref(v_c_101_);
return v_res_103_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_evDec(lean_object* v_d_104_, lean_object* v_c_105_, lean_object* v_q_106_){
_start:
{
lean_object* v___x_107_; 
v___x_107_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_evDec___redArg(v_c_105_, v_q_106_);
return v___x_107_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_evDec___boxed(lean_object* v_d_108_, lean_object* v_c_109_, lean_object* v_q_110_){
_start:
{
lean_object* v_res_111_; 
v_res_111_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_evDec(v_d_108_, v_c_109_, v_q_110_);
lean_dec(v_q_110_);
lean_dec_ref(v_c_109_);
lean_dec(v_d_108_);
return v_res_111_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairF___redArg(lean_object* v_c_112_, lean_object* v_F_113_, lean_object* v_t_114_, lean_object* v_b_115_, lean_object* v_a_116_){
_start:
{
lean_object* v_B_117_; uint8_t v___x_118_; 
v_B_117_ = lean_ctor_get(v_c_112_, 0);
v___x_118_ = lean_nat_dec_lt(v_b_115_, v_B_117_);
if (v___x_118_ == 0)
{
lean_object* v___x_119_; 
lean_dec(v_a_116_);
lean_dec(v_b_115_);
lean_dec(v_t_114_);
lean_dec(v_F_113_);
v___x_119_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_119_;
}
else
{
lean_object* v___x_120_; lean_object* v___x_121_; lean_object* v___x_122_; 
v___x_120_ = lean_box(v___x_118_);
v___x_121_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_121_, 0, v___x_120_);
lean_ctor_set(v___x_121_, 1, v_b_115_);
v___x_122_ = lean_apply_3(v_F_113_, v___x_121_, v_t_114_, v_a_116_);
return v___x_122_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairF___redArg___boxed(lean_object* v_c_123_, lean_object* v_F_124_, lean_object* v_t_125_, lean_object* v_b_126_, lean_object* v_a_127_){
_start:
{
lean_object* v_res_128_; 
v_res_128_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairF___redArg(v_c_123_, v_F_124_, v_t_125_, v_b_126_, v_a_127_);
lean_dec_ref(v_c_123_);
return v_res_128_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairF(lean_object* v_d_129_, lean_object* v_c_130_, lean_object* v_F_131_, lean_object* v_t_132_, lean_object* v_b_133_, lean_object* v_a_134_){
_start:
{
lean_object* v___x_135_; 
v___x_135_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairF___redArg(v_c_130_, v_F_131_, v_t_132_, v_b_133_, v_a_134_);
return v___x_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairF___boxed(lean_object* v_d_136_, lean_object* v_c_137_, lean_object* v_F_138_, lean_object* v_t_139_, lean_object* v_b_140_, lean_object* v_a_141_){
_start:
{
lean_object* v_res_142_; 
v_res_142_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairF(v_d_136_, v_c_137_, v_F_138_, v_t_139_, v_b_140_, v_a_141_);
lean_dec_ref(v_c_137_);
lean_dec(v_d_136_);
return v_res_142_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairG___redArg(lean_object* v_c_143_, lean_object* v_F_144_, lean_object* v_t_145_, lean_object* v_b_146_, lean_object* v_a_147_){
_start:
{
lean_object* v_B_148_; uint8_t v___x_149_; 
v_B_148_ = lean_ctor_get(v_c_143_, 0);
v___x_149_ = lean_nat_dec_lt(v_b_146_, v_B_148_);
if (v___x_149_ == 0)
{
lean_object* v___x_150_; 
lean_dec(v_a_147_);
lean_dec(v_b_146_);
lean_dec(v_t_145_);
lean_dec(v_F_144_);
v___x_150_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_150_;
}
else
{
uint8_t v___x_151_; lean_object* v___x_152_; lean_object* v___x_153_; lean_object* v___x_154_; 
v___x_151_ = 0;
v___x_152_ = lean_box(v___x_151_);
v___x_153_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_153_, 0, v___x_152_);
lean_ctor_set(v___x_153_, 1, v_b_146_);
v___x_154_ = lean_apply_3(v_F_144_, v___x_153_, v_t_145_, v_a_147_);
return v___x_154_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairG___redArg___boxed(lean_object* v_c_155_, lean_object* v_F_156_, lean_object* v_t_157_, lean_object* v_b_158_, lean_object* v_a_159_){
_start:
{
lean_object* v_res_160_; 
v_res_160_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairG___redArg(v_c_155_, v_F_156_, v_t_157_, v_b_158_, v_a_159_);
lean_dec_ref(v_c_155_);
return v_res_160_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairG(lean_object* v_d_161_, lean_object* v_c_162_, lean_object* v_F_163_, lean_object* v_t_164_, lean_object* v_b_165_, lean_object* v_a_166_){
_start:
{
lean_object* v___x_167_; 
v___x_167_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairG___redArg(v_c_162_, v_F_163_, v_t_164_, v_b_165_, v_a_166_);
return v___x_167_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairG___boxed(lean_object* v_d_168_, lean_object* v_c_169_, lean_object* v_F_170_, lean_object* v_t_171_, lean_object* v_b_172_, lean_object* v_a_173_){
_start:
{
lean_object* v_res_174_; 
v_res_174_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_pairG(v_d_168_, v_c_169_, v_F_170_, v_t_171_, v_b_172_, v_a_173_);
lean_dec_ref(v_c_169_);
lean_dec(v_d_168_);
return v_res_174_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_OuterDefs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_OuterRec(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_ThetaCongr(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenRows(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Outer_Basic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_Consistent(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_OuterDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_OuterRec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_ThetaCongr(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenRows(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Outer_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
