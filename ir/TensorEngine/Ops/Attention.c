// Lean compiler output
// Module: TensorEngine.Ops.Attention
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
lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___redArg___lam__0(lean_object* v_dS_1_, lean_object* v_q_2_, lean_object* v_inst_3_, lean_object* v_factor_4_, lean_object* v_b_5_, lean_object* v_c_6_, lean_object* v_k_7_){
_start:
{
lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; 
lean_inc(v_k_7_);
v___x_8_ = lean_apply_2(v_dS_1_, v_q_2_, v_k_7_);
lean_inc(v_inst_3_);
v___x_9_ = lean_apply_2(v_inst_3_, v___x_8_, v_factor_4_);
v___x_10_ = lean_apply_2(v_b_5_, v_k_7_, v_c_6_);
v___x_11_ = lean_apply_2(v_inst_3_, v___x_9_, v___x_10_);
return v___x_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___redArg(lean_object* v_inst_12_, lean_object* v_inst_13_, lean_object* v_inst_14_, lean_object* v_Tk_15_, lean_object* v_factor_16_, lean_object* v_dS_17_, lean_object* v_b_18_, lean_object* v_q_19_, lean_object* v_c_20_){
_start:
{
lean_object* v___f_21_; lean_object* v___x_22_; 
v___f_21_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_contractBackA___redArg___lam__0), 7, 6);
lean_closure_set(v___f_21_, 0, v_dS_17_);
lean_closure_set(v___f_21_, 1, v_q_19_);
lean_closure_set(v___f_21_, 2, v_inst_14_);
lean_closure_set(v___f_21_, 3, v_factor_16_);
lean_closure_set(v___f_21_, 4, v_b_18_);
lean_closure_set(v___f_21_, 5, v_c_20_);
v___x_22_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_12_, v_inst_13_, v_Tk_15_, v___f_21_);
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA(lean_object* v_00_u03b1_23_, lean_object* v_inst_24_, lean_object* v_inst_25_, lean_object* v_inst_26_, lean_object* v_Tq_27_, lean_object* v_Tk_28_, lean_object* v_d_29_, lean_object* v_factor_30_, lean_object* v_dS_31_, lean_object* v_b_32_, lean_object* v_q_33_, lean_object* v_c_34_){
_start:
{
lean_object* v___x_35_; 
v___x_35_ = lp_TensorEngine_TensorEngine_Ops_contractBackA___redArg(v_inst_24_, v_inst_25_, v_inst_26_, v_Tk_28_, v_factor_30_, v_dS_31_, v_b_32_, v_q_33_, v_c_34_);
return v___x_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackA___boxed(lean_object* v_00_u03b1_36_, lean_object* v_inst_37_, lean_object* v_inst_38_, lean_object* v_inst_39_, lean_object* v_Tq_40_, lean_object* v_Tk_41_, lean_object* v_d_42_, lean_object* v_factor_43_, lean_object* v_dS_44_, lean_object* v_b_45_, lean_object* v_q_46_, lean_object* v_c_47_){
_start:
{
lean_object* v_res_48_; 
v_res_48_ = lp_TensorEngine_TensorEngine_Ops_contractBackA(v_00_u03b1_36_, v_inst_37_, v_inst_38_, v_inst_39_, v_Tq_40_, v_Tk_41_, v_d_42_, v_factor_43_, v_dS_44_, v_b_45_, v_q_46_, v_c_47_);
lean_dec(v_d_42_);
lean_dec(v_Tq_40_);
return v_res_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___redArg___lam__0(lean_object* v_dS_49_, lean_object* v_k_50_, lean_object* v_inst_51_, lean_object* v_factor_52_, lean_object* v_a_53_, lean_object* v_c_54_, lean_object* v_q_55_){
_start:
{
lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; 
lean_inc(v_q_55_);
v___x_56_ = lean_apply_2(v_dS_49_, v_q_55_, v_k_50_);
lean_inc(v_inst_51_);
v___x_57_ = lean_apply_2(v_inst_51_, v___x_56_, v_factor_52_);
v___x_58_ = lean_apply_2(v_a_53_, v_q_55_, v_c_54_);
v___x_59_ = lean_apply_2(v_inst_51_, v___x_57_, v___x_58_);
return v___x_59_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___redArg(lean_object* v_inst_60_, lean_object* v_inst_61_, lean_object* v_inst_62_, lean_object* v_Tq_63_, lean_object* v_factor_64_, lean_object* v_dS_65_, lean_object* v_a_66_, lean_object* v_k_67_, lean_object* v_c_68_){
_start:
{
lean_object* v___f_69_; lean_object* v___x_70_; 
v___f_69_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_contractBackB___redArg___lam__0), 7, 6);
lean_closure_set(v___f_69_, 0, v_dS_65_);
lean_closure_set(v___f_69_, 1, v_k_67_);
lean_closure_set(v___f_69_, 2, v_inst_62_);
lean_closure_set(v___f_69_, 3, v_factor_64_);
lean_closure_set(v___f_69_, 4, v_a_66_);
lean_closure_set(v___f_69_, 5, v_c_68_);
v___x_70_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_60_, v_inst_61_, v_Tq_63_, v___f_69_);
return v___x_70_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB(lean_object* v_00_u03b1_71_, lean_object* v_inst_72_, lean_object* v_inst_73_, lean_object* v_inst_74_, lean_object* v_Tq_75_, lean_object* v_Tk_76_, lean_object* v_d_77_, lean_object* v_factor_78_, lean_object* v_dS_79_, lean_object* v_a_80_, lean_object* v_k_81_, lean_object* v_c_82_){
_start:
{
lean_object* v___x_83_; 
v___x_83_ = lp_TensorEngine_TensorEngine_Ops_contractBackB___redArg(v_inst_72_, v_inst_73_, v_inst_74_, v_Tq_75_, v_factor_78_, v_dS_79_, v_a_80_, v_k_81_, v_c_82_);
return v___x_83_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_contractBackB___boxed(lean_object* v_00_u03b1_84_, lean_object* v_inst_85_, lean_object* v_inst_86_, lean_object* v_inst_87_, lean_object* v_Tq_88_, lean_object* v_Tk_89_, lean_object* v_d_90_, lean_object* v_factor_91_, lean_object* v_dS_92_, lean_object* v_a_93_, lean_object* v_k_94_, lean_object* v_c_95_){
_start:
{
lean_object* v_res_96_; 
v_res_96_ = lp_TensorEngine_TensorEngine_Ops_contractBackB(v_00_u03b1_84_, v_inst_85_, v_inst_86_, v_inst_87_, v_Tq_88_, v_Tk_89_, v_d_90_, v_factor_91_, v_dS_92_, v_a_93_, v_k_94_, v_c_95_);
lean_dec(v_d_90_);
lean_dec(v_Tk_89_);
return v_res_96_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___redArg___lam__0(lean_object* v_dP_97_, lean_object* v_inst_98_, lean_object* v_inst_99_, lean_object* v_inst_100_, lean_object* v_inst_101_, lean_object* v_inst_102_, lean_object* v_inst_103_, lean_object* v_T_104_, lean_object* v_q_105_, lean_object* v_s_106_, lean_object* v_inst_107_, lean_object* v_j_108_){
_start:
{
lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___x_111_; 
lean_inc(v_j_108_);
v___x_109_ = lean_apply_1(v_dP_97_, v_j_108_);
v___x_110_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___redArg(v_inst_98_, v_inst_99_, v_inst_100_, v_inst_101_, v_inst_102_, v_inst_103_, v_T_104_, v_q_105_, v_s_106_, v_j_108_);
v___x_111_ = lean_apply_2(v_inst_107_, v___x_109_, v___x_110_);
return v___x_111_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___redArg(lean_object* v_inst_112_, lean_object* v_inst_113_, lean_object* v_inst_114_, lean_object* v_inst_115_, lean_object* v_inst_116_, lean_object* v_inst_117_, lean_object* v_inst_118_, lean_object* v_T_119_, lean_object* v_q_120_, lean_object* v_s_121_, lean_object* v_dP_122_, lean_object* v_k_123_){
_start:
{
lean_object* v___f_124_; lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; lean_object* v___x_128_; lean_object* v___x_129_; 
lean_inc(v_inst_115_);
lean_inc(v_s_121_);
lean_inc(v_q_120_);
lean_inc_n(v_T_119_, 2);
lean_inc_ref(v_inst_118_);
lean_inc(v_inst_117_);
lean_inc(v_inst_116_);
lean_inc_n(v_inst_114_, 2);
lean_inc_n(v_inst_113_, 2);
lean_inc_n(v_inst_112_, 2);
lean_inc(v_dP_122_);
v___f_124_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___redArg___lam__0), 12, 11);
lean_closure_set(v___f_124_, 0, v_dP_122_);
lean_closure_set(v___f_124_, 1, v_inst_112_);
lean_closure_set(v___f_124_, 2, v_inst_113_);
lean_closure_set(v___f_124_, 3, v_inst_114_);
lean_closure_set(v___f_124_, 4, v_inst_116_);
lean_closure_set(v___f_124_, 5, v_inst_117_);
lean_closure_set(v___f_124_, 6, v_inst_118_);
lean_closure_set(v___f_124_, 7, v_T_119_);
lean_closure_set(v___f_124_, 8, v_q_120_);
lean_closure_set(v___f_124_, 9, v_s_121_);
lean_closure_set(v___f_124_, 10, v_inst_115_);
lean_inc(v_k_123_);
v___x_125_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxRow___redArg(v_inst_112_, v_inst_113_, v_inst_114_, v_inst_116_, v_inst_117_, v_inst_118_, v_T_119_, v_q_120_, v_s_121_, v_k_123_);
v___x_126_ = lean_apply_1(v_dP_122_, v_k_123_);
v___x_127_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_112_, v_inst_113_, v_T_119_, v___f_124_);
v___x_128_ = lean_apply_2(v_inst_114_, v___x_126_, v___x_127_);
v___x_129_ = lean_apply_2(v_inst_115_, v___x_125_, v___x_128_);
return v___x_129_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow(lean_object* v_00_u03b1_130_, lean_object* v_inst_131_, lean_object* v_inst_132_, lean_object* v_inst_133_, lean_object* v_inst_134_, lean_object* v_inst_135_, lean_object* v_inst_136_, lean_object* v_inst_137_, lean_object* v_T_138_, lean_object* v_q_139_, lean_object* v_s_140_, lean_object* v_dP_141_, lean_object* v_k_142_){
_start:
{
lean_object* v___x_143_; 
v___x_143_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___redArg(v_inst_131_, v_inst_132_, v_inst_133_, v_inst_134_, v_inst_135_, v_inst_136_, v_inst_137_, v_T_138_, v_q_139_, v_s_140_, v_dP_141_, v_k_142_);
return v___x_143_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___redArg(lean_object* v_inst_144_, lean_object* v_inst_145_, lean_object* v_inst_146_, lean_object* v_inst_147_, lean_object* v_inst_148_, lean_object* v_inst_149_, lean_object* v_inst_150_, lean_object* v_T_151_, lean_object* v_s_152_, lean_object* v_dP_153_, lean_object* v_q_154_, lean_object* v_a_155_){
_start:
{
lean_object* v___x_156_; lean_object* v___x_157_; lean_object* v___x_158_; 
lean_inc_n(v_q_154_, 2);
v___x_156_ = lean_apply_1(v_s_152_, v_q_154_);
v___x_157_ = lean_apply_1(v_dP_153_, v_q_154_);
v___x_158_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBackRow___redArg(v_inst_144_, v_inst_145_, v_inst_146_, v_inst_147_, v_inst_148_, v_inst_149_, v_inst_150_, v_T_151_, v_q_154_, v___x_156_, v___x_157_, v_a_155_);
return v___x_158_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack(lean_object* v_00_u03b1_159_, lean_object* v_inst_160_, lean_object* v_inst_161_, lean_object* v_inst_162_, lean_object* v_inst_163_, lean_object* v_inst_164_, lean_object* v_inst_165_, lean_object* v_inst_166_, lean_object* v_T_167_, lean_object* v_s_168_, lean_object* v_dP_169_, lean_object* v_q_170_, lean_object* v_a_171_){
_start:
{
lean_object* v___x_172_; 
v___x_172_ = lp_TensorEngine_TensorEngine_Ops_causalSoftmaxBack___redArg(v_inst_160_, v_inst_161_, v_inst_162_, v_inst_163_, v_inst_164_, v_inst_165_, v_inst_166_, v_T_167_, v_s_168_, v_dP_169_, v_q_170_, v_a_171_);
return v___x_172_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___redArg___lam__0(lean_object* v_g_173_, lean_object* v_q_174_, lean_object* v_v_175_, lean_object* v_k_176_, lean_object* v_inst_177_, lean_object* v_c_178_){
_start:
{
lean_object* v___x_179_; lean_object* v___x_180_; lean_object* v___x_181_; 
lean_inc(v_c_178_);
v___x_179_ = lean_apply_2(v_g_173_, v_q_174_, v_c_178_);
v___x_180_ = lean_apply_2(v_v_175_, v_k_176_, v_c_178_);
v___x_181_ = lean_apply_2(v_inst_177_, v___x_179_, v___x_180_);
return v___x_181_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___redArg(lean_object* v_inst_182_, lean_object* v_inst_183_, lean_object* v_inst_184_, lean_object* v_d_185_, lean_object* v_g_186_, lean_object* v_v_187_, lean_object* v_q_188_, lean_object* v_k_189_){
_start:
{
lean_object* v___f_190_; lean_object* v___x_191_; 
v___f_190_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_attendBackP___redArg___lam__0), 6, 5);
lean_closure_set(v___f_190_, 0, v_g_186_);
lean_closure_set(v___f_190_, 1, v_q_188_);
lean_closure_set(v___f_190_, 2, v_v_187_);
lean_closure_set(v___f_190_, 3, v_k_189_);
lean_closure_set(v___f_190_, 4, v_inst_184_);
v___x_191_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_182_, v_inst_183_, v_d_185_, v___f_190_);
return v___x_191_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP(lean_object* v_00_u03b1_192_, lean_object* v_inst_193_, lean_object* v_inst_194_, lean_object* v_inst_195_, lean_object* v_Tq_196_, lean_object* v_Tk_197_, lean_object* v_d_198_, lean_object* v_g_199_, lean_object* v_v_200_, lean_object* v_q_201_, lean_object* v_k_202_){
_start:
{
lean_object* v___x_203_; 
v___x_203_ = lp_TensorEngine_TensorEngine_Ops_attendBackP___redArg(v_inst_193_, v_inst_194_, v_inst_195_, v_d_198_, v_g_199_, v_v_200_, v_q_201_, v_k_202_);
return v___x_203_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackP___boxed(lean_object* v_00_u03b1_204_, lean_object* v_inst_205_, lean_object* v_inst_206_, lean_object* v_inst_207_, lean_object* v_Tq_208_, lean_object* v_Tk_209_, lean_object* v_d_210_, lean_object* v_g_211_, lean_object* v_v_212_, lean_object* v_q_213_, lean_object* v_k_214_){
_start:
{
lean_object* v_res_215_; 
v_res_215_ = lp_TensorEngine_TensorEngine_Ops_attendBackP(v_00_u03b1_204_, v_inst_205_, v_inst_206_, v_inst_207_, v_Tq_208_, v_Tk_209_, v_d_210_, v_g_211_, v_v_212_, v_q_213_, v_k_214_);
lean_dec(v_Tk_209_);
lean_dec(v_Tq_208_);
return v_res_215_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___redArg___lam__0(lean_object* v_g_216_, lean_object* v_c_217_, lean_object* v_p_218_, lean_object* v_k_219_, lean_object* v_inst_220_, lean_object* v_q_221_){
_start:
{
lean_object* v___x_222_; lean_object* v___x_223_; lean_object* v___x_224_; 
lean_inc(v_q_221_);
v___x_222_ = lean_apply_2(v_g_216_, v_q_221_, v_c_217_);
v___x_223_ = lean_apply_2(v_p_218_, v_q_221_, v_k_219_);
v___x_224_ = lean_apply_2(v_inst_220_, v___x_222_, v___x_223_);
return v___x_224_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___redArg(lean_object* v_inst_225_, lean_object* v_inst_226_, lean_object* v_inst_227_, lean_object* v_Tq_228_, lean_object* v_p_229_, lean_object* v_g_230_, lean_object* v_k_231_, lean_object* v_c_232_){
_start:
{
lean_object* v___f_233_; lean_object* v___x_234_; 
v___f_233_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_attendBackV___redArg___lam__0), 6, 5);
lean_closure_set(v___f_233_, 0, v_g_230_);
lean_closure_set(v___f_233_, 1, v_c_232_);
lean_closure_set(v___f_233_, 2, v_p_229_);
lean_closure_set(v___f_233_, 3, v_k_231_);
lean_closure_set(v___f_233_, 4, v_inst_227_);
v___x_234_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_225_, v_inst_226_, v_Tq_228_, v___f_233_);
return v___x_234_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV(lean_object* v_00_u03b1_235_, lean_object* v_inst_236_, lean_object* v_inst_237_, lean_object* v_inst_238_, lean_object* v_Tq_239_, lean_object* v_Tk_240_, lean_object* v_d_241_, lean_object* v_p_242_, lean_object* v_g_243_, lean_object* v_k_244_, lean_object* v_c_245_){
_start:
{
lean_object* v___x_246_; 
v___x_246_ = lp_TensorEngine_TensorEngine_Ops_attendBackV___redArg(v_inst_236_, v_inst_237_, v_inst_238_, v_Tq_239_, v_p_242_, v_g_243_, v_k_244_, v_c_245_);
return v___x_246_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_attendBackV___boxed(lean_object* v_00_u03b1_247_, lean_object* v_inst_248_, lean_object* v_inst_249_, lean_object* v_inst_250_, lean_object* v_Tq_251_, lean_object* v_Tk_252_, lean_object* v_d_253_, lean_object* v_p_254_, lean_object* v_g_255_, lean_object* v_k_256_, lean_object* v_c_257_){
_start:
{
lean_object* v_res_258_; 
v_res_258_ = lp_TensorEngine_TensorEngine_Ops_attendBackV(v_00_u03b1_247_, v_inst_248_, v_inst_249_, v_inst_250_, v_Tq_251_, v_Tk_252_, v_d_253_, v_p_254_, v_g_255_, v_k_256_, v_c_257_);
lean_dec(v_d_253_);
lean_dec(v_Tk_252_);
return v_res_258_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Ops_Attention(uint8_t builtin) {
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
