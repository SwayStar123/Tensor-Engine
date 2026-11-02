// Lean compiler output
// Module: TensorEngine.Ops.Recurrence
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
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* l___private_Init_Data_List_Impl_0__List_takeTR_go___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_List_foldl___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, uint8_t, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__2___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__2___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__2___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg___lam__0(lean_object* v_decay_1_, lean_object* v_state_2_, lean_object* v_inst_3_, lean_object* v_i_4_, lean_object* v_j_5_){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; 
lean_inc(v_i_4_);
v___x_6_ = lean_apply_1(v_decay_1_, v_i_4_);
v___x_7_ = lean_apply_2(v_state_2_, v_i_4_, v_j_5_);
v___x_8_ = lean_apply_2(v_inst_3_, v___x_6_, v___x_7_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg___lam__1(lean_object* v_k_9_, lean_object* v_inst_10_, lean_object* v_beta_11_, lean_object* v_i_12_){
_start:
{
lean_object* v___x_13_; lean_object* v___x_14_; 
v___x_13_ = lean_apply_1(v_k_9_, v_i_12_);
v___x_14_ = lean_apply_2(v_inst_10_, v_beta_11_, v___x_13_);
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg___lam__2(lean_object* v_k_15_, lean_object* v_decayed_16_, lean_object* v_j_17_, lean_object* v_inst_18_, lean_object* v_c_19_){
_start:
{
lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___x_22_; 
lean_inc(v_c_19_);
v___x_20_ = lean_apply_1(v_k_15_, v_c_19_);
v___x_21_ = lean_apply_2(v_decayed_16_, v_c_19_, v_j_17_);
v___x_22_ = lean_apply_2(v_inst_18_, v___x_20_, v___x_21_);
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg(lean_object* v_inst_23_, lean_object* v_inst_24_, lean_object* v_inst_25_, lean_object* v_inst_26_, lean_object* v_dk_27_, uint8_t v_erase_28_, lean_object* v_k_29_, lean_object* v_v_30_, lean_object* v_decay_31_, lean_object* v_beta_32_, lean_object* v_state_33_, lean_object* v_i_34_, lean_object* v_j_35_){
_start:
{
lean_object* v_decayed_36_; lean_object* v___y_38_; 
lean_inc(v_inst_26_);
lean_inc(v_state_33_);
lean_inc(v_decay_31_);
v_decayed_36_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg___lam__0), 5, 3);
lean_closure_set(v_decayed_36_, 0, v_decay_31_);
lean_closure_set(v_decayed_36_, 1, v_state_33_);
lean_closure_set(v_decayed_36_, 2, v_inst_26_);
if (v_erase_28_ == 0)
{
lean_object* v___x_43_; 
lean_dec_ref(v_decayed_36_);
lean_dec(v_dk_27_);
lean_dec(v_inst_25_);
lean_dec(v_inst_23_);
lean_inc(v_j_35_);
lean_inc(v_i_34_);
lean_inc(v_inst_26_);
v___x_43_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg___lam__0(v_decay_31_, v_state_33_, v_inst_26_, v_i_34_, v_j_35_);
v___y_38_ = v___x_43_;
goto v___jp_37_;
}
else
{
lean_object* v___f_44_; lean_object* v___x_45_; lean_object* v___x_46_; lean_object* v___x_47_; lean_object* v___x_48_; lean_object* v___x_49_; 
lean_inc_n(v_inst_26_, 4);
lean_inc_n(v_j_35_, 2);
lean_inc_n(v_k_29_, 2);
v___f_44_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg___lam__2), 5, 4);
lean_closure_set(v___f_44_, 0, v_k_29_);
lean_closure_set(v___f_44_, 1, v_decayed_36_);
lean_closure_set(v___f_44_, 2, v_j_35_);
lean_closure_set(v___f_44_, 3, v_inst_26_);
lean_inc_n(v_i_34_, 2);
v___x_45_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg___lam__0(v_decay_31_, v_state_33_, v_inst_26_, v_i_34_, v_j_35_);
lean_inc(v_beta_32_);
v___x_46_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg___lam__1(v_k_29_, v_inst_26_, v_beta_32_, v_i_34_);
lean_inc(v_inst_24_);
v___x_47_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_23_, v_inst_24_, v_dk_27_, v___f_44_);
v___x_48_ = lean_apply_2(v_inst_26_, v___x_46_, v___x_47_);
v___x_49_ = lean_apply_2(v_inst_25_, v___x_45_, v___x_48_);
v___y_38_ = v___x_49_;
goto v___jp_37_;
}
v___jp_37_:
{
lean_object* v___x_39_; lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; 
lean_inc(v_inst_26_);
v___x_39_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg___lam__1(v_k_29_, v_inst_26_, v_beta_32_, v_i_34_);
v___x_40_ = lean_apply_1(v_v_30_, v_j_35_);
v___x_41_ = lean_apply_2(v_inst_26_, v___x_39_, v___x_40_);
v___x_42_ = lean_apply_2(v_inst_24_, v___y_38_, v___x_41_);
return v___x_42_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg___boxed(lean_object* v_inst_50_, lean_object* v_inst_51_, lean_object* v_inst_52_, lean_object* v_inst_53_, lean_object* v_dk_54_, lean_object* v_erase_55_, lean_object* v_k_56_, lean_object* v_v_57_, lean_object* v_decay_58_, lean_object* v_beta_59_, lean_object* v_state_60_, lean_object* v_i_61_, lean_object* v_j_62_){
_start:
{
uint8_t v_erase_boxed_63_; lean_object* v_res_64_; 
v_erase_boxed_63_ = lean_unbox(v_erase_55_);
v_res_64_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg(v_inst_50_, v_inst_51_, v_inst_52_, v_inst_53_, v_dk_54_, v_erase_boxed_63_, v_k_56_, v_v_57_, v_decay_58_, v_beta_59_, v_state_60_, v_i_61_, v_j_62_);
return v_res_64_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep(lean_object* v_00_u03b1_65_, lean_object* v_inst_66_, lean_object* v_inst_67_, lean_object* v_inst_68_, lean_object* v_inst_69_, lean_object* v_dk_70_, lean_object* v_dv_71_, uint8_t v_erase_72_, lean_object* v_k_73_, lean_object* v_v_74_, lean_object* v_decay_75_, lean_object* v_beta_76_, lean_object* v_state_77_, lean_object* v_i_78_, lean_object* v_j_79_){
_start:
{
lean_object* v___x_80_; 
v___x_80_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg(v_inst_66_, v_inst_67_, v_inst_68_, v_inst_69_, v_dk_70_, v_erase_72_, v_k_73_, v_v_74_, v_decay_75_, v_beta_76_, v_state_77_, v_i_78_, v_j_79_);
return v___x_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___boxed(lean_object* v_00_u03b1_81_, lean_object* v_inst_82_, lean_object* v_inst_83_, lean_object* v_inst_84_, lean_object* v_inst_85_, lean_object* v_dk_86_, lean_object* v_dv_87_, lean_object* v_erase_88_, lean_object* v_k_89_, lean_object* v_v_90_, lean_object* v_decay_91_, lean_object* v_beta_92_, lean_object* v_state_93_, lean_object* v_i_94_, lean_object* v_j_95_){
_start:
{
uint8_t v_erase_boxed_96_; lean_object* v_res_97_; 
v_erase_boxed_96_ = lean_unbox(v_erase_88_);
v_res_97_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep(v_00_u03b1_81_, v_inst_82_, v_inst_83_, v_inst_84_, v_inst_85_, v_dk_86_, v_dv_87_, v_erase_boxed_96_, v_k_89_, v_v_90_, v_decay_91_, v_beta_92_, v_state_93_, v_i_94_, v_j_95_);
lean_dec(v_dv_87_);
return v_res_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__0(lean_object* v_inst_98_, lean_object* v_x_99_, lean_object* v_x_100_){
_start:
{
lean_inc(v_inst_98_);
return v_inst_98_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__0___boxed(lean_object* v_inst_101_, lean_object* v_x_102_, lean_object* v_x_103_){
_start:
{
lean_object* v_res_104_; 
v_res_104_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__0(v_inst_101_, v_x_102_, v_x_103_);
lean_dec(v_x_103_);
lean_dec(v_x_102_);
lean_dec(v_inst_101_);
return v_res_104_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__1(lean_object* v_k_105_, lean_object* v_v_106_, lean_object* v_decay_107_, lean_object* v_beta_108_, lean_object* v_inst_109_, lean_object* v_inst_110_, lean_object* v_inst_111_, lean_object* v_inst_112_, lean_object* v_dk_113_, uint8_t v_erase_114_, lean_object* v_state_115_, lean_object* v_p_116_, lean_object* v___y_117_, lean_object* v___y_118_){
_start:
{
lean_object* v___x_119_; lean_object* v___x_120_; lean_object* v___x_121_; lean_object* v___x_122_; lean_object* v___x_123_; 
lean_inc_n(v_p_116_, 3);
v___x_119_ = lean_apply_1(v_k_105_, v_p_116_);
v___x_120_ = lean_apply_1(v_v_106_, v_p_116_);
v___x_121_ = lean_apply_1(v_decay_107_, v_p_116_);
v___x_122_ = lean_apply_1(v_beta_108_, v_p_116_);
v___x_123_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleStep___redArg(v_inst_109_, v_inst_110_, v_inst_111_, v_inst_112_, v_dk_113_, v_erase_114_, v___x_119_, v___x_120_, v___x_121_, v___x_122_, v_state_115_, v___y_117_, v___y_118_);
return v___x_123_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__1___boxed(lean_object* v_k_124_, lean_object* v_v_125_, lean_object* v_decay_126_, lean_object* v_beta_127_, lean_object* v_inst_128_, lean_object* v_inst_129_, lean_object* v_inst_130_, lean_object* v_inst_131_, lean_object* v_dk_132_, lean_object* v_erase_133_, lean_object* v_state_134_, lean_object* v_p_135_, lean_object* v___y_136_, lean_object* v___y_137_){
_start:
{
uint8_t v_erase_boxed_138_; lean_object* v_res_139_; 
v_erase_boxed_138_ = lean_unbox(v_erase_133_);
v_res_139_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__1(v_k_124_, v_v_125_, v_decay_126_, v_beta_127_, v_inst_128_, v_inst_129_, v_inst_130_, v_inst_131_, v_dk_132_, v_erase_boxed_138_, v_state_134_, v_p_135_, v___y_136_, v___y_137_);
return v_res_139_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__2(lean_object* v_q_142_, lean_object* v_t_143_, lean_object* v_T_144_, lean_object* v___f_145_, lean_object* v_initial_146_, lean_object* v_j_147_, lean_object* v_inst_148_, lean_object* v_i_149_){
_start:
{
lean_object* v___x_150_; lean_object* v___x_151_; lean_object* v___x_152_; lean_object* v___x_153_; lean_object* v___x_154_; lean_object* v___x_155_; lean_object* v___x_115__overap_156_; lean_object* v___x_157_; lean_object* v___x_158_; 
lean_inc(v_i_149_);
lean_inc(v_t_143_);
v___x_150_ = lean_apply_2(v_q_142_, v_t_143_, v_i_149_);
v___x_151_ = lean_unsigned_to_nat(1u);
v___x_152_ = lean_nat_add(v_t_143_, v___x_151_);
lean_dec(v_t_143_);
v___x_153_ = l_List_finRange(v_T_144_);
v___x_154_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__2___closed__0));
lean_inc(v___x_153_);
v___x_155_ = l___private_Init_Data_List_Impl_0__List_takeTR_go___redArg(v___x_153_, v___x_153_, v___x_152_, v___x_154_);
lean_dec(v___x_153_);
v___x_115__overap_156_ = l_List_foldl___redArg(v___f_145_, v_initial_146_, v___x_155_);
v___x_157_ = lean_apply_2(v___x_115__overap_156_, v_i_149_, v_j_147_);
v___x_158_ = lean_apply_2(v_inst_148_, v___x_150_, v___x_157_);
return v___x_158_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg(lean_object* v_inst_159_, lean_object* v_inst_160_, lean_object* v_inst_161_, lean_object* v_inst_162_, lean_object* v_T_163_, lean_object* v_dk_164_, uint8_t v_erase_165_, lean_object* v_q_166_, lean_object* v_k_167_, lean_object* v_v_168_, lean_object* v_decay_169_, lean_object* v_beta_170_, lean_object* v_t_171_, lean_object* v_j_172_){
_start:
{
lean_object* v_initial_173_; lean_object* v___x_174_; lean_object* v___f_175_; lean_object* v___f_176_; lean_object* v___x_177_; 
lean_inc_n(v_inst_159_, 2);
v_initial_173_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__0___boxed), 3, 1);
lean_closure_set(v_initial_173_, 0, v_inst_159_);
v___x_174_ = lean_box(v_erase_165_);
lean_inc(v_dk_164_);
lean_inc(v_inst_162_);
lean_inc(v_inst_160_);
v___f_175_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__1___boxed), 14, 10);
lean_closure_set(v___f_175_, 0, v_k_167_);
lean_closure_set(v___f_175_, 1, v_v_168_);
lean_closure_set(v___f_175_, 2, v_decay_169_);
lean_closure_set(v___f_175_, 3, v_beta_170_);
lean_closure_set(v___f_175_, 4, v_inst_159_);
lean_closure_set(v___f_175_, 5, v_inst_160_);
lean_closure_set(v___f_175_, 6, v_inst_161_);
lean_closure_set(v___f_175_, 7, v_inst_162_);
lean_closure_set(v___f_175_, 8, v_dk_164_);
lean_closure_set(v___f_175_, 9, v___x_174_);
v___f_176_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___lam__2), 8, 7);
lean_closure_set(v___f_176_, 0, v_q_166_);
lean_closure_set(v___f_176_, 1, v_t_171_);
lean_closure_set(v___f_176_, 2, v_T_163_);
lean_closure_set(v___f_176_, 3, v___f_175_);
lean_closure_set(v___f_176_, 4, v_initial_173_);
lean_closure_set(v___f_176_, 5, v_j_172_);
lean_closure_set(v___f_176_, 6, v_inst_162_);
v___x_177_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_159_, v_inst_160_, v_dk_164_, v___f_176_);
return v___x_177_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg___boxed(lean_object* v_inst_178_, lean_object* v_inst_179_, lean_object* v_inst_180_, lean_object* v_inst_181_, lean_object* v_T_182_, lean_object* v_dk_183_, lean_object* v_erase_184_, lean_object* v_q_185_, lean_object* v_k_186_, lean_object* v_v_187_, lean_object* v_decay_188_, lean_object* v_beta_189_, lean_object* v_t_190_, lean_object* v_j_191_){
_start:
{
uint8_t v_erase_boxed_192_; lean_object* v_res_193_; 
v_erase_boxed_192_ = lean_unbox(v_erase_184_);
v_res_193_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg(v_inst_178_, v_inst_179_, v_inst_180_, v_inst_181_, v_T_182_, v_dk_183_, v_erase_boxed_192_, v_q_185_, v_k_186_, v_v_187_, v_decay_188_, v_beta_189_, v_t_190_, v_j_191_);
return v_res_193_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan(lean_object* v_00_u03b1_194_, lean_object* v_inst_195_, lean_object* v_inst_196_, lean_object* v_inst_197_, lean_object* v_inst_198_, lean_object* v_T_199_, lean_object* v_dk_200_, lean_object* v_dv_201_, uint8_t v_erase_202_, lean_object* v_q_203_, lean_object* v_k_204_, lean_object* v_v_205_, lean_object* v_decay_206_, lean_object* v_beta_207_, lean_object* v_t_208_, lean_object* v_j_209_){
_start:
{
lean_object* v___x_210_; 
v___x_210_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___redArg(v_inst_195_, v_inst_196_, v_inst_197_, v_inst_198_, v_T_199_, v_dk_200_, v_erase_202_, v_q_203_, v_k_204_, v_v_205_, v_decay_206_, v_beta_207_, v_t_208_, v_j_209_);
return v___x_210_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_deltaRuleScan___boxed(lean_object* v_00_u03b1_211_, lean_object* v_inst_212_, lean_object* v_inst_213_, lean_object* v_inst_214_, lean_object* v_inst_215_, lean_object* v_T_216_, lean_object* v_dk_217_, lean_object* v_dv_218_, lean_object* v_erase_219_, lean_object* v_q_220_, lean_object* v_k_221_, lean_object* v_v_222_, lean_object* v_decay_223_, lean_object* v_beta_224_, lean_object* v_t_225_, lean_object* v_j_226_){
_start:
{
uint8_t v_erase_boxed_227_; lean_object* v_res_228_; 
v_erase_boxed_227_ = lean_unbox(v_erase_219_);
v_res_228_ = lp_TensorEngine_TensorEngine_Ops_deltaRuleScan(v_00_u03b1_211_, v_inst_212_, v_inst_213_, v_inst_214_, v_inst_215_, v_T_216_, v_dk_217_, v_dv_218_, v_erase_boxed_227_, v_q_220_, v_k_221_, v_v_222_, v_decay_223_, v_beta_224_, v_t_225_, v_j_226_);
lean_dec(v_dv_218_);
return v_res_228_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Ops_Recurrence(uint8_t builtin) {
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
