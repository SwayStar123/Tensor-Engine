// Lean compiler output
// Module: TensorEngine.Ops.Norm
// Imports: public import Init public meta import Init public import TensorEngine.Ops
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
lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_meanSquare___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_dot___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumSq___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumSq___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumSq(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2norm___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2norm(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normGain___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normGain(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormVjp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormGainVjp___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormGainVjp___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormGainVjp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normVjp___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normVjp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normGainVjp___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normGainVjp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumSq___redArg___lam__0(lean_object* v_x_1_, lean_object* v_inst_2_, lean_object* v_j_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_4_ = lean_apply_1(v_x_1_, v_j_3_);
lean_inc(v___x_4_);
v___x_5_ = lean_apply_2(v_inst_2_, v___x_4_, v___x_4_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumSq___redArg(lean_object* v_inst_6_, lean_object* v_inst_7_, lean_object* v_inst_8_, lean_object* v_n_9_, lean_object* v_x_10_){
_start:
{
lean_object* v___f_11_; lean_object* v___x_12_; 
v___f_11_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_sumSq___redArg___lam__0), 3, 2);
lean_closure_set(v___f_11_, 0, v_x_10_);
lean_closure_set(v___f_11_, 1, v_inst_8_);
v___x_12_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_6_, v_inst_7_, v_n_9_, v___f_11_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumSq(lean_object* v_00_u03b1_13_, lean_object* v_inst_14_, lean_object* v_inst_15_, lean_object* v_inst_16_, lean_object* v_n_17_, lean_object* v_x_18_){
_start:
{
lean_object* v___x_19_; 
v___x_19_ = lp_TensorEngine_TensorEngine_Ops_sumSq___redArg(v_inst_14_, v_inst_15_, v_inst_16_, v_n_17_, v_x_18_);
return v___x_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2norm___redArg(lean_object* v_inst_20_, lean_object* v_inst_21_, lean_object* v_inst_22_, lean_object* v_inst_23_, lean_object* v_inst_24_, lean_object* v_inst_25_, lean_object* v_n_26_, lean_object* v_eps_27_, lean_object* v_x_28_, lean_object* v_i_29_){
_start:
{
lean_object* v_sqrt_30_; lean_object* v___x_31_; lean_object* v___x_32_; lean_object* v___x_33_; lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; 
v_sqrt_30_ = lean_ctor_get(v_inst_25_, 1);
lean_inc(v_sqrt_30_);
lean_dec_ref(v_inst_25_);
lean_inc(v_x_28_);
v___x_31_ = lean_apply_1(v_x_28_, v_i_29_);
lean_inc(v_inst_23_);
lean_inc(v_inst_22_);
v___x_32_ = lp_TensorEngine_TensorEngine_Ops_sumSq___redArg(v_inst_20_, v_inst_22_, v_inst_23_, v_n_26_, v_x_28_);
v___x_33_ = lean_apply_2(v_inst_22_, v___x_32_, v_eps_27_);
v___x_34_ = lean_apply_1(v_sqrt_30_, v___x_33_);
v___x_35_ = lean_apply_2(v_inst_24_, v_inst_21_, v___x_34_);
v___x_36_ = lean_apply_2(v_inst_23_, v___x_31_, v___x_35_);
return v___x_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2norm(lean_object* v_00_u03b1_37_, lean_object* v_inst_38_, lean_object* v_inst_39_, lean_object* v_inst_40_, lean_object* v_inst_41_, lean_object* v_inst_42_, lean_object* v_inst_43_, lean_object* v_n_44_, lean_object* v_eps_45_, lean_object* v_x_46_, lean_object* v_i_47_){
_start:
{
lean_object* v___x_48_; 
v___x_48_ = lp_TensorEngine_TensorEngine_Ops_l2norm___redArg(v_inst_38_, v_inst_39_, v_inst_40_, v_inst_41_, v_inst_42_, v_inst_43_, v_n_44_, v_eps_45_, v_x_46_, v_i_47_);
return v___x_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normGain___redArg(lean_object* v_inst_49_, lean_object* v_inst_50_, lean_object* v_inst_51_, lean_object* v_inst_52_, lean_object* v_inst_53_, lean_object* v_inst_54_, lean_object* v_n_55_, lean_object* v_eps_56_, lean_object* v_g_57_, lean_object* v_x_58_, lean_object* v_i_59_){
_start:
{
lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; 
lean_inc(v_i_59_);
lean_inc(v_inst_52_);
v___x_60_ = lp_TensorEngine_TensorEngine_Ops_l2norm___redArg(v_inst_49_, v_inst_50_, v_inst_51_, v_inst_52_, v_inst_53_, v_inst_54_, v_n_55_, v_eps_56_, v_x_58_, v_i_59_);
v___x_61_ = lean_apply_1(v_g_57_, v_i_59_);
v___x_62_ = lean_apply_2(v_inst_52_, v___x_60_, v___x_61_);
return v___x_62_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normGain(lean_object* v_00_u03b1_63_, lean_object* v_inst_64_, lean_object* v_inst_65_, lean_object* v_inst_66_, lean_object* v_inst_67_, lean_object* v_inst_68_, lean_object* v_inst_69_, lean_object* v_n_70_, lean_object* v_eps_71_, lean_object* v_g_72_, lean_object* v_x_73_, lean_object* v_i_74_){
_start:
{
lean_object* v___x_75_; 
v___x_75_ = lp_TensorEngine_TensorEngine_Ops_l2normGain___redArg(v_inst_64_, v_inst_65_, v_inst_66_, v_inst_67_, v_inst_68_, v_inst_69_, v_n_70_, v_eps_71_, v_g_72_, v_x_73_, v_i_74_);
return v___x_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___redArg(lean_object* v_inst_76_, lean_object* v_inst_77_, lean_object* v_inst_78_, lean_object* v_inst_79_, lean_object* v_inst_80_, lean_object* v_inst_81_, lean_object* v_inst_82_, lean_object* v_n_83_, lean_object* v_eps_84_, lean_object* v_u_85_, lean_object* v_x_86_, lean_object* v_i_87_){
_start:
{
lean_object* v_ofNat_88_; lean_object* v_sqrt_89_; lean_object* v___x_90_; lean_object* v___x_91_; lean_object* v_r_92_; lean_object* v___x_93_; lean_object* v___x_94_; lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___x_103_; lean_object* v___x_104_; 
v_ofNat_88_ = lean_ctor_get(v_inst_82_, 0);
lean_inc(v_ofNat_88_);
v_sqrt_89_ = lean_ctor_get(v_inst_82_, 1);
lean_inc(v_sqrt_89_);
lean_inc_n(v_x_86_, 2);
lean_inc_n(v_n_83_, 2);
lean_inc_n(v_inst_81_, 2);
lean_inc_n(v_inst_80_, 6);
lean_inc_n(v_inst_78_, 2);
lean_inc(v_inst_76_);
v___x_90_ = lp_TensorEngine_TensorEngine_Ops_meanSquare___redArg(v_inst_76_, v_inst_78_, v_inst_80_, v_inst_81_, v_inst_82_, v_n_83_, v_x_86_);
v___x_91_ = lean_apply_2(v_inst_78_, v___x_90_, v_eps_84_);
v_r_92_ = lean_apply_1(v_sqrt_89_, v___x_91_);
lean_inc(v_u_85_);
lean_inc(v_i_87_);
v___x_93_ = lean_apply_1(v_u_85_, v_i_87_);
lean_inc_n(v_r_92_, 3);
v___x_94_ = lean_apply_2(v_inst_81_, v_inst_77_, v_r_92_);
v___x_95_ = lean_apply_2(v_inst_80_, v___x_93_, v___x_94_);
v___x_96_ = lean_apply_1(v_x_86_, v_i_87_);
v___x_97_ = lp_TensorEngine_TensorEngine_Ops_dot___redArg(v_inst_76_, v_inst_78_, v_inst_80_, v_n_83_, v_u_85_, v_x_86_);
v___x_98_ = lean_apply_1(v_ofNat_88_, v_n_83_);
v___x_99_ = lean_apply_2(v_inst_80_, v_r_92_, v_r_92_);
v___x_100_ = lean_apply_2(v_inst_80_, v___x_99_, v_r_92_);
v___x_101_ = lean_apply_2(v_inst_80_, v___x_98_, v___x_100_);
v___x_102_ = lean_apply_2(v_inst_81_, v___x_97_, v___x_101_);
v___x_103_ = lean_apply_2(v_inst_80_, v___x_96_, v___x_102_);
v___x_104_ = lean_apply_2(v_inst_79_, v___x_95_, v___x_103_);
return v___x_104_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormVjp(lean_object* v_00_u03b1_105_, lean_object* v_inst_106_, lean_object* v_inst_107_, lean_object* v_inst_108_, lean_object* v_inst_109_, lean_object* v_inst_110_, lean_object* v_inst_111_, lean_object* v_inst_112_, lean_object* v_n_113_, lean_object* v_eps_114_, lean_object* v_u_115_, lean_object* v_x_116_, lean_object* v_i_117_){
_start:
{
lean_object* v___x_118_; 
v___x_118_ = lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___redArg(v_inst_106_, v_inst_107_, v_inst_108_, v_inst_109_, v_inst_110_, v_inst_111_, v_inst_112_, v_n_113_, v_eps_114_, v_u_115_, v_x_116_, v_i_117_);
return v___x_118_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormGainVjp___redArg___lam__0(lean_object* v_dy_119_, lean_object* v_g_120_, lean_object* v_inst_121_, lean_object* v_i_122_){
_start:
{
lean_object* v___x_123_; lean_object* v___x_124_; lean_object* v___x_125_; 
lean_inc(v_i_122_);
v___x_123_ = lean_apply_1(v_dy_119_, v_i_122_);
v___x_124_ = lean_apply_1(v_g_120_, v_i_122_);
v___x_125_ = lean_apply_2(v_inst_121_, v___x_123_, v___x_124_);
return v___x_125_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormGainVjp___redArg(lean_object* v_inst_126_, lean_object* v_inst_127_, lean_object* v_inst_128_, lean_object* v_inst_129_, lean_object* v_inst_130_, lean_object* v_inst_131_, lean_object* v_inst_132_, lean_object* v_n_133_, lean_object* v_eps_134_, lean_object* v_g_135_, lean_object* v_dy_136_, lean_object* v_x_137_, lean_object* v_a_138_){
_start:
{
lean_object* v___f_139_; lean_object* v___x_140_; 
lean_inc(v_inst_130_);
v___f_139_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_rmsnormGainVjp___redArg___lam__0), 4, 3);
lean_closure_set(v___f_139_, 0, v_dy_136_);
lean_closure_set(v___f_139_, 1, v_g_135_);
lean_closure_set(v___f_139_, 2, v_inst_130_);
v___x_140_ = lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___redArg(v_inst_126_, v_inst_127_, v_inst_128_, v_inst_129_, v_inst_130_, v_inst_131_, v_inst_132_, v_n_133_, v_eps_134_, v___f_139_, v_x_137_, v_a_138_);
return v___x_140_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormGainVjp(lean_object* v_00_u03b1_141_, lean_object* v_inst_142_, lean_object* v_inst_143_, lean_object* v_inst_144_, lean_object* v_inst_145_, lean_object* v_inst_146_, lean_object* v_inst_147_, lean_object* v_inst_148_, lean_object* v_n_149_, lean_object* v_eps_150_, lean_object* v_g_151_, lean_object* v_dy_152_, lean_object* v_x_153_, lean_object* v_a_154_){
_start:
{
lean_object* v___x_155_; 
v___x_155_ = lp_TensorEngine_TensorEngine_Ops_rmsnormGainVjp___redArg(v_inst_142_, v_inst_143_, v_inst_144_, v_inst_145_, v_inst_146_, v_inst_147_, v_inst_148_, v_n_149_, v_eps_150_, v_g_151_, v_dy_152_, v_x_153_, v_a_154_);
return v___x_155_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normVjp___redArg(lean_object* v_inst_156_, lean_object* v_inst_157_, lean_object* v_inst_158_, lean_object* v_inst_159_, lean_object* v_inst_160_, lean_object* v_inst_161_, lean_object* v_inst_162_, lean_object* v_n_163_, lean_object* v_eps_164_, lean_object* v_u_165_, lean_object* v_x_166_, lean_object* v_i_167_){
_start:
{
lean_object* v_sqrt_168_; lean_object* v___x_169_; lean_object* v___x_170_; lean_object* v_r_171_; lean_object* v___x_172_; lean_object* v___x_173_; lean_object* v___x_174_; lean_object* v___x_175_; lean_object* v___x_176_; lean_object* v___x_177_; lean_object* v___x_178_; lean_object* v___x_179_; lean_object* v___x_180_; lean_object* v___x_181_; 
v_sqrt_168_ = lean_ctor_get(v_inst_162_, 1);
lean_inc(v_sqrt_168_);
lean_dec_ref(v_inst_162_);
lean_inc_n(v_x_166_, 2);
lean_inc(v_n_163_);
lean_inc_n(v_inst_160_, 5);
lean_inc_n(v_inst_158_, 2);
lean_inc(v_inst_156_);
v___x_169_ = lp_TensorEngine_TensorEngine_Ops_sumSq___redArg(v_inst_156_, v_inst_158_, v_inst_160_, v_n_163_, v_x_166_);
v___x_170_ = lean_apply_2(v_inst_158_, v___x_169_, v_eps_164_);
v_r_171_ = lean_apply_1(v_sqrt_168_, v___x_170_);
lean_inc(v_u_165_);
lean_inc(v_i_167_);
v___x_172_ = lean_apply_1(v_u_165_, v_i_167_);
lean_inc(v_inst_161_);
lean_inc_n(v_r_171_, 3);
v___x_173_ = lean_apply_2(v_inst_161_, v_inst_157_, v_r_171_);
v___x_174_ = lean_apply_2(v_inst_160_, v___x_172_, v___x_173_);
v___x_175_ = lean_apply_1(v_x_166_, v_i_167_);
v___x_176_ = lp_TensorEngine_TensorEngine_Ops_dot___redArg(v_inst_156_, v_inst_158_, v_inst_160_, v_n_163_, v_u_165_, v_x_166_);
v___x_177_ = lean_apply_2(v_inst_160_, v_r_171_, v_r_171_);
v___x_178_ = lean_apply_2(v_inst_160_, v___x_177_, v_r_171_);
v___x_179_ = lean_apply_2(v_inst_161_, v___x_176_, v___x_178_);
v___x_180_ = lean_apply_2(v_inst_160_, v___x_175_, v___x_179_);
v___x_181_ = lean_apply_2(v_inst_159_, v___x_174_, v___x_180_);
return v___x_181_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normVjp(lean_object* v_00_u03b1_182_, lean_object* v_inst_183_, lean_object* v_inst_184_, lean_object* v_inst_185_, lean_object* v_inst_186_, lean_object* v_inst_187_, lean_object* v_inst_188_, lean_object* v_inst_189_, lean_object* v_n_190_, lean_object* v_eps_191_, lean_object* v_u_192_, lean_object* v_x_193_, lean_object* v_i_194_){
_start:
{
lean_object* v___x_195_; 
v___x_195_ = lp_TensorEngine_TensorEngine_Ops_l2normVjp___redArg(v_inst_183_, v_inst_184_, v_inst_185_, v_inst_186_, v_inst_187_, v_inst_188_, v_inst_189_, v_n_190_, v_eps_191_, v_u_192_, v_x_193_, v_i_194_);
return v___x_195_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normGainVjp___redArg(lean_object* v_inst_196_, lean_object* v_inst_197_, lean_object* v_inst_198_, lean_object* v_inst_199_, lean_object* v_inst_200_, lean_object* v_inst_201_, lean_object* v_inst_202_, lean_object* v_n_203_, lean_object* v_eps_204_, lean_object* v_g_205_, lean_object* v_dy_206_, lean_object* v_x_207_, lean_object* v_a_208_){
_start:
{
lean_object* v___f_209_; lean_object* v___x_210_; 
lean_inc(v_inst_200_);
v___f_209_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_rmsnormGainVjp___redArg___lam__0), 4, 3);
lean_closure_set(v___f_209_, 0, v_dy_206_);
lean_closure_set(v___f_209_, 1, v_g_205_);
lean_closure_set(v___f_209_, 2, v_inst_200_);
v___x_210_ = lp_TensorEngine_TensorEngine_Ops_l2normVjp___redArg(v_inst_196_, v_inst_197_, v_inst_198_, v_inst_199_, v_inst_200_, v_inst_201_, v_inst_202_, v_n_203_, v_eps_204_, v___f_209_, v_x_207_, v_a_208_);
return v___x_210_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_l2normGainVjp(lean_object* v_00_u03b1_211_, lean_object* v_inst_212_, lean_object* v_inst_213_, lean_object* v_inst_214_, lean_object* v_inst_215_, lean_object* v_inst_216_, lean_object* v_inst_217_, lean_object* v_inst_218_, lean_object* v_n_219_, lean_object* v_eps_220_, lean_object* v_g_221_, lean_object* v_dy_222_, lean_object* v_x_223_, lean_object* v_a_224_){
_start:
{
lean_object* v___x_225_; 
v___x_225_ = lp_TensorEngine_TensorEngine_Ops_l2normGainVjp___redArg(v_inst_212_, v_inst_213_, v_inst_214_, v_inst_215_, v_inst_216_, v_inst_217_, v_inst_218_, v_n_219_, v_eps_220_, v_g_221_, v_dy_222_, v_x_223_, v_a_224_);
return v___x_225_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Ops_Norm(uint8_t builtin) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
lean_initialize_runtime_module();
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
