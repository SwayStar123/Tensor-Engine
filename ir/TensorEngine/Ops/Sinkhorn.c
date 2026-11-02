// Lean compiler output
// Module: TensorEngine.Ops.Sinkhorn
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
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* l_List_foldl___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_maxFin___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_maxFin___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_maxFin___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_maxFin(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_maxFin___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_softmaxRow___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_softmaxRow___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_softmaxRow(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornSoftmax___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornSoftmax(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornRows___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornRows(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornCols___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornCols___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornCols(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornRounds___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornRounds(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhorn___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhorn___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhorn(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhorn___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_maxFin___redArg___lam__0(lean_object* v_x_1_, lean_object* v_inst_2_, lean_object* v_acc_3_, lean_object* v_j_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_5_ = lean_apply_1(v_x_1_, v_j_4_);
v___x_6_ = lean_apply_2(v_inst_2_, v_acc_3_, v___x_5_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_maxFin___redArg(lean_object* v_inst_7_, lean_object* v_inst_8_, lean_object* v_n_9_, lean_object* v_x_10_){
_start:
{
lean_object* v___x_11_; 
v___x_11_ = l_List_finRange(v_n_9_);
if (lean_obj_tag(v___x_11_) == 0)
{
lean_dec(v_x_10_);
lean_dec(v_inst_8_);
lean_inc(v_inst_7_);
return v_inst_7_;
}
else
{
lean_object* v_head_12_; lean_object* v_tail_13_; lean_object* v___f_14_; lean_object* v___x_15_; lean_object* v___x_16_; 
v_head_12_ = lean_ctor_get(v___x_11_, 0);
lean_inc(v_head_12_);
v_tail_13_ = lean_ctor_get(v___x_11_, 1);
lean_inc(v_tail_13_);
lean_dec_ref_known(v___x_11_, 2);
lean_inc(v_x_10_);
v___f_14_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_maxFin___redArg___lam__0), 4, 2);
lean_closure_set(v___f_14_, 0, v_x_10_);
lean_closure_set(v___f_14_, 1, v_inst_8_);
v___x_15_ = lean_apply_1(v_x_10_, v_head_12_);
v___x_16_ = l_List_foldl___redArg(v___f_14_, v___x_15_, v_tail_13_);
return v___x_16_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_maxFin___redArg___boxed(lean_object* v_inst_17_, lean_object* v_inst_18_, lean_object* v_n_19_, lean_object* v_x_20_){
_start:
{
lean_object* v_res_21_; 
v_res_21_ = lp_TensorEngine_TensorEngine_Ops_maxFin___redArg(v_inst_17_, v_inst_18_, v_n_19_, v_x_20_);
lean_dec(v_inst_17_);
return v_res_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_maxFin(lean_object* v_00_u03b1_22_, lean_object* v_inst_23_, lean_object* v_inst_24_, lean_object* v_n_25_, lean_object* v_x_26_){
_start:
{
lean_object* v___x_27_; 
v___x_27_ = lp_TensorEngine_TensorEngine_Ops_maxFin___redArg(v_inst_23_, v_inst_24_, v_n_25_, v_x_26_);
return v___x_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_maxFin___boxed(lean_object* v_00_u03b1_28_, lean_object* v_inst_29_, lean_object* v_inst_30_, lean_object* v_n_31_, lean_object* v_x_32_){
_start:
{
lean_object* v_res_33_; 
v_res_33_ = lp_TensorEngine_TensorEngine_Ops_maxFin(v_00_u03b1_28_, v_inst_29_, v_inst_30_, v_n_31_, v_x_32_);
lean_dec(v_inst_29_);
return v_res_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_softmaxRow___redArg___lam__0(lean_object* v_x_34_, lean_object* v_inst_35_, lean_object* v___x_36_, lean_object* v_exp_37_, lean_object* v_k_38_){
_start:
{
lean_object* v___x_39_; lean_object* v___x_40_; lean_object* v___x_41_; 
v___x_39_ = lean_apply_1(v_x_34_, v_k_38_);
v___x_40_ = lean_apply_2(v_inst_35_, v___x_39_, v___x_36_);
v___x_41_ = lean_apply_1(v_exp_37_, v___x_40_);
return v___x_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_softmaxRow___redArg(lean_object* v_inst_42_, lean_object* v_inst_43_, lean_object* v_inst_44_, lean_object* v_inst_45_, lean_object* v_inst_46_, lean_object* v_inst_47_, lean_object* v_n_48_, lean_object* v_x_49_, lean_object* v_j_50_){
_start:
{
lean_object* v_exp_51_; lean_object* v___x_52_; lean_object* v___x_53_; lean_object* v___f_54_; lean_object* v___x_55_; lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; 
v_exp_51_ = lean_ctor_get(v_inst_47_, 2);
lean_inc_n(v_exp_51_, 2);
lean_dec_ref(v_inst_47_);
lean_inc_n(v_x_49_, 2);
v___x_52_ = lean_apply_1(v_x_49_, v_j_50_);
lean_inc(v_n_48_);
v___x_53_ = lp_TensorEngine_TensorEngine_Ops_maxFin___redArg(v_inst_42_, v_inst_46_, v_n_48_, v_x_49_);
lean_inc(v___x_53_);
lean_inc(v_inst_44_);
v___f_54_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_softmaxRow___redArg___lam__0), 5, 4);
lean_closure_set(v___f_54_, 0, v_x_49_);
lean_closure_set(v___f_54_, 1, v_inst_44_);
lean_closure_set(v___f_54_, 2, v___x_53_);
lean_closure_set(v___f_54_, 3, v_exp_51_);
v___x_55_ = lean_apply_2(v_inst_44_, v___x_52_, v___x_53_);
v___x_56_ = lean_apply_1(v_exp_51_, v___x_55_);
v___x_57_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_42_, v_inst_43_, v_n_48_, v___f_54_);
v___x_58_ = lean_apply_2(v_inst_45_, v___x_56_, v___x_57_);
return v___x_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_softmaxRow(lean_object* v_00_u03b1_59_, lean_object* v_inst_60_, lean_object* v_inst_61_, lean_object* v_inst_62_, lean_object* v_inst_63_, lean_object* v_inst_64_, lean_object* v_inst_65_, lean_object* v_n_66_, lean_object* v_x_67_, lean_object* v_j_68_){
_start:
{
lean_object* v___x_69_; 
v___x_69_ = lp_TensorEngine_TensorEngine_Ops_softmaxRow___redArg(v_inst_60_, v_inst_61_, v_inst_62_, v_inst_63_, v_inst_64_, v_inst_65_, v_n_66_, v_x_67_, v_j_68_);
return v___x_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornSoftmax___redArg(lean_object* v_inst_70_, lean_object* v_inst_71_, lean_object* v_inst_72_, lean_object* v_inst_73_, lean_object* v_inst_74_, lean_object* v_inst_75_, lean_object* v_n_76_, lean_object* v_eps_77_, lean_object* v_x_78_, lean_object* v_i_79_, lean_object* v_j_80_){
_start:
{
lean_object* v___x_81_; lean_object* v___x_82_; lean_object* v___x_83_; 
v___x_81_ = lean_apply_1(v_x_78_, v_i_79_);
lean_inc(v_inst_71_);
v___x_82_ = lp_TensorEngine_TensorEngine_Ops_softmaxRow___redArg(v_inst_70_, v_inst_71_, v_inst_72_, v_inst_73_, v_inst_74_, v_inst_75_, v_n_76_, v___x_81_, v_j_80_);
v___x_83_ = lean_apply_2(v_inst_71_, v___x_82_, v_eps_77_);
return v___x_83_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornSoftmax(lean_object* v_00_u03b1_84_, lean_object* v_inst_85_, lean_object* v_inst_86_, lean_object* v_inst_87_, lean_object* v_inst_88_, lean_object* v_inst_89_, lean_object* v_inst_90_, lean_object* v_n_91_, lean_object* v_eps_92_, lean_object* v_x_93_, lean_object* v_i_94_, lean_object* v_j_95_){
_start:
{
lean_object* v___x_96_; 
v___x_96_ = lp_TensorEngine_TensorEngine_Ops_sinkhornSoftmax___redArg(v_inst_85_, v_inst_86_, v_inst_87_, v_inst_88_, v_inst_89_, v_inst_90_, v_n_91_, v_eps_92_, v_x_93_, v_i_94_, v_j_95_);
return v___x_96_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornRows___redArg(lean_object* v_inst_97_, lean_object* v_inst_98_, lean_object* v_inst_99_, lean_object* v_n_100_, lean_object* v_eps_101_, lean_object* v_x_102_, lean_object* v_i_103_, lean_object* v_j_104_){
_start:
{
lean_object* v___x_105_; lean_object* v___x_106_; lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___x_109_; 
lean_inc(v_x_102_);
lean_inc(v_i_103_);
v___x_105_ = lean_apply_2(v_x_102_, v_i_103_, v_j_104_);
v___x_106_ = lean_apply_1(v_x_102_, v_i_103_);
lean_inc(v_inst_98_);
v___x_107_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_97_, v_inst_98_, v_n_100_, v___x_106_);
v___x_108_ = lean_apply_2(v_inst_98_, v___x_107_, v_eps_101_);
v___x_109_ = lean_apply_2(v_inst_99_, v___x_105_, v___x_108_);
return v___x_109_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornRows(lean_object* v_00_u03b1_110_, lean_object* v_inst_111_, lean_object* v_inst_112_, lean_object* v_inst_113_, lean_object* v_n_114_, lean_object* v_eps_115_, lean_object* v_x_116_, lean_object* v_i_117_, lean_object* v_j_118_){
_start:
{
lean_object* v___x_119_; 
v___x_119_ = lp_TensorEngine_TensorEngine_Ops_sinkhornRows___redArg(v_inst_111_, v_inst_112_, v_inst_113_, v_n_114_, v_eps_115_, v_x_116_, v_i_117_, v_j_118_);
return v___x_119_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornCols___redArg___lam__0(lean_object* v_x_120_, lean_object* v_j_121_, lean_object* v_k_122_){
_start:
{
lean_object* v___x_123_; 
v___x_123_ = lean_apply_2(v_x_120_, v_k_122_, v_j_121_);
return v___x_123_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornCols___redArg(lean_object* v_inst_124_, lean_object* v_inst_125_, lean_object* v_inst_126_, lean_object* v_n_127_, lean_object* v_eps_128_, lean_object* v_x_129_, lean_object* v_i_130_, lean_object* v_j_131_){
_start:
{
lean_object* v___f_132_; lean_object* v___x_133_; lean_object* v___x_134_; lean_object* v___x_135_; lean_object* v___x_136_; 
lean_inc(v_j_131_);
lean_inc(v_x_129_);
v___f_132_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_sinkhornCols___redArg___lam__0), 3, 2);
lean_closure_set(v___f_132_, 0, v_x_129_);
lean_closure_set(v___f_132_, 1, v_j_131_);
v___x_133_ = lean_apply_2(v_x_129_, v_i_130_, v_j_131_);
lean_inc(v_inst_125_);
v___x_134_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_124_, v_inst_125_, v_n_127_, v___f_132_);
v___x_135_ = lean_apply_2(v_inst_125_, v___x_134_, v_eps_128_);
v___x_136_ = lean_apply_2(v_inst_126_, v___x_133_, v___x_135_);
return v___x_136_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornCols(lean_object* v_00_u03b1_137_, lean_object* v_inst_138_, lean_object* v_inst_139_, lean_object* v_inst_140_, lean_object* v_n_141_, lean_object* v_eps_142_, lean_object* v_x_143_, lean_object* v_i_144_, lean_object* v_j_145_){
_start:
{
lean_object* v___x_146_; 
v___x_146_ = lp_TensorEngine_TensorEngine_Ops_sinkhornCols___redArg(v_inst_138_, v_inst_139_, v_inst_140_, v_n_141_, v_eps_142_, v_x_143_, v_i_144_, v_j_145_);
return v___x_146_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornRounds___redArg(lean_object* v_inst_147_, lean_object* v_inst_148_, lean_object* v_inst_149_, lean_object* v_n_150_, lean_object* v_eps_151_, lean_object* v_x_152_, lean_object* v_x_153_, lean_object* v_a_154_, lean_object* v_a_155_){
_start:
{
lean_object* v_zero_156_; uint8_t v_isZero_157_; 
v_zero_156_ = lean_unsigned_to_nat(0u);
v_isZero_157_ = lean_nat_dec_eq(v_x_152_, v_zero_156_);
if (v_isZero_157_ == 1)
{
lean_object* v___x_158_; 
lean_dec(v_x_152_);
lean_dec(v_eps_151_);
lean_dec(v_n_150_);
lean_dec(v_inst_149_);
lean_dec(v_inst_148_);
lean_dec(v_inst_147_);
v___x_158_ = lean_apply_2(v_x_153_, v_a_154_, v_a_155_);
return v___x_158_;
}
else
{
lean_object* v_one_159_; lean_object* v_n_160_; lean_object* v___x_161_; lean_object* v___x_162_; 
v_one_159_ = lean_unsigned_to_nat(1u);
v_n_160_ = lean_nat_sub(v_x_152_, v_one_159_);
lean_dec(v_x_152_);
lean_inc_n(v_eps_151_, 2);
lean_inc_n(v_n_150_, 2);
lean_inc_n(v_inst_149_, 2);
lean_inc_n(v_inst_148_, 2);
lean_inc_n(v_inst_147_, 2);
v___x_161_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_sinkhornRows), 9, 7);
lean_closure_set(v___x_161_, 0, lean_box(0));
lean_closure_set(v___x_161_, 1, v_inst_147_);
lean_closure_set(v___x_161_, 2, v_inst_148_);
lean_closure_set(v___x_161_, 3, v_inst_149_);
lean_closure_set(v___x_161_, 4, v_n_150_);
lean_closure_set(v___x_161_, 5, v_eps_151_);
lean_closure_set(v___x_161_, 6, v_x_153_);
v___x_162_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_sinkhornCols), 9, 7);
lean_closure_set(v___x_162_, 0, lean_box(0));
lean_closure_set(v___x_162_, 1, v_inst_147_);
lean_closure_set(v___x_162_, 2, v_inst_148_);
lean_closure_set(v___x_162_, 3, v_inst_149_);
lean_closure_set(v___x_162_, 4, v_n_150_);
lean_closure_set(v___x_162_, 5, v_eps_151_);
lean_closure_set(v___x_162_, 6, v___x_161_);
v_x_152_ = v_n_160_;
v_x_153_ = v___x_162_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornRounds(lean_object* v_00_u03b1_164_, lean_object* v_inst_165_, lean_object* v_inst_166_, lean_object* v_inst_167_, lean_object* v_n_168_, lean_object* v_eps_169_, lean_object* v_x_170_, lean_object* v_x_171_, lean_object* v_a_172_, lean_object* v_a_173_){
_start:
{
lean_object* v___x_174_; 
v___x_174_ = lp_TensorEngine_TensorEngine_Ops_sinkhornRounds___redArg(v_inst_165_, v_inst_166_, v_inst_167_, v_n_168_, v_eps_169_, v_x_170_, v_x_171_, v_a_172_, v_a_173_);
return v___x_174_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhorn___redArg(lean_object* v_inst_175_, lean_object* v_inst_176_, lean_object* v_inst_177_, lean_object* v_inst_178_, lean_object* v_inst_179_, lean_object* v_inst_180_, lean_object* v_n_181_, lean_object* v_iters_182_, lean_object* v_eps_183_, lean_object* v_logits_184_, lean_object* v_a_185_, lean_object* v_a_186_){
_start:
{
lean_object* v___x_187_; lean_object* v___x_188_; lean_object* v___x_189_; lean_object* v___x_190_; lean_object* v___x_191_; 
v___x_187_ = lean_unsigned_to_nat(1u);
v___x_188_ = lean_nat_sub(v_iters_182_, v___x_187_);
lean_inc_n(v_eps_183_, 2);
lean_inc_n(v_n_181_, 2);
lean_inc_n(v_inst_178_, 2);
lean_inc_n(v_inst_176_, 2);
lean_inc_n(v_inst_175_, 2);
v___x_189_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_sinkhornSoftmax), 12, 10);
lean_closure_set(v___x_189_, 0, lean_box(0));
lean_closure_set(v___x_189_, 1, v_inst_175_);
lean_closure_set(v___x_189_, 2, v_inst_176_);
lean_closure_set(v___x_189_, 3, v_inst_177_);
lean_closure_set(v___x_189_, 4, v_inst_178_);
lean_closure_set(v___x_189_, 5, v_inst_179_);
lean_closure_set(v___x_189_, 6, v_inst_180_);
lean_closure_set(v___x_189_, 7, v_n_181_);
lean_closure_set(v___x_189_, 8, v_eps_183_);
lean_closure_set(v___x_189_, 9, v_logits_184_);
v___x_190_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_sinkhornCols), 9, 7);
lean_closure_set(v___x_190_, 0, lean_box(0));
lean_closure_set(v___x_190_, 1, v_inst_175_);
lean_closure_set(v___x_190_, 2, v_inst_176_);
lean_closure_set(v___x_190_, 3, v_inst_178_);
lean_closure_set(v___x_190_, 4, v_n_181_);
lean_closure_set(v___x_190_, 5, v_eps_183_);
lean_closure_set(v___x_190_, 6, v___x_189_);
v___x_191_ = lp_TensorEngine_TensorEngine_Ops_sinkhornRounds___redArg(v_inst_175_, v_inst_176_, v_inst_178_, v_n_181_, v_eps_183_, v___x_188_, v___x_190_, v_a_185_, v_a_186_);
return v___x_191_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhorn___redArg___boxed(lean_object* v_inst_192_, lean_object* v_inst_193_, lean_object* v_inst_194_, lean_object* v_inst_195_, lean_object* v_inst_196_, lean_object* v_inst_197_, lean_object* v_n_198_, lean_object* v_iters_199_, lean_object* v_eps_200_, lean_object* v_logits_201_, lean_object* v_a_202_, lean_object* v_a_203_){
_start:
{
lean_object* v_res_204_; 
v_res_204_ = lp_TensorEngine_TensorEngine_Ops_sinkhorn___redArg(v_inst_192_, v_inst_193_, v_inst_194_, v_inst_195_, v_inst_196_, v_inst_197_, v_n_198_, v_iters_199_, v_eps_200_, v_logits_201_, v_a_202_, v_a_203_);
lean_dec(v_iters_199_);
return v_res_204_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhorn(lean_object* v_00_u03b1_205_, lean_object* v_inst_206_, lean_object* v_inst_207_, lean_object* v_inst_208_, lean_object* v_inst_209_, lean_object* v_inst_210_, lean_object* v_inst_211_, lean_object* v_n_212_, lean_object* v_iters_213_, lean_object* v_eps_214_, lean_object* v_logits_215_, lean_object* v_a_216_, lean_object* v_a_217_){
_start:
{
lean_object* v___x_218_; 
v___x_218_ = lp_TensorEngine_TensorEngine_Ops_sinkhorn___redArg(v_inst_206_, v_inst_207_, v_inst_208_, v_inst_209_, v_inst_210_, v_inst_211_, v_n_212_, v_iters_213_, v_eps_214_, v_logits_215_, v_a_216_, v_a_217_);
return v___x_218_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhorn___boxed(lean_object* v_00_u03b1_219_, lean_object* v_inst_220_, lean_object* v_inst_221_, lean_object* v_inst_222_, lean_object* v_inst_223_, lean_object* v_inst_224_, lean_object* v_inst_225_, lean_object* v_n_226_, lean_object* v_iters_227_, lean_object* v_eps_228_, lean_object* v_logits_229_, lean_object* v_a_230_, lean_object* v_a_231_){
_start:
{
lean_object* v_res_232_; 
v_res_232_ = lp_TensorEngine_TensorEngine_Ops_sinkhorn(v_00_u03b1_219_, v_inst_220_, v_inst_221_, v_inst_222_, v_inst_223_, v_inst_224_, v_inst_225_, v_n_226_, v_iters_227_, v_eps_228_, v_logits_229_, v_a_230_, v_a_231_);
lean_dec(v_iters_227_);
return v_res_232_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Ops_Sinkhorn(uint8_t builtin) {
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
