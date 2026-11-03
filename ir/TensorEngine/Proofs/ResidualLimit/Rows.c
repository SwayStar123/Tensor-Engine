// Lean compiler output
// Module: TensorEngine.Proofs.ResidualLimit.Rows
// Imports: public import Init public meta import Init public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.ResidualLimit.Layout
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
lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iQ(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iB(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Multiset_map___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_foldrTR___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iO(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iP(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iF(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_val_spec__0_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_val_spec__0_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_val_spec__0_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_val_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_val_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_val(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_val_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_val_spec__0_spec__0(lean_object* v_s_2_){
_start:
{
lean_object* v___f_3_; lean_object* v___x_4_; lean_object* v___x_5_; 
v___f_3_ = ((lean_object*)(lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_val_spec__0_spec__0___closed__0));
v___x_4_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_5_ = l_List_foldrTR___redArg(v___f_3_, v___x_4_, v_s_2_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_val_spec__0___redArg(lean_object* v_s_6_, lean_object* v_f_7_){
_start:
{
lean_object* v___x_8_; lean_object* v___x_9_; 
v___x_8_ = lp_mathlib_Multiset_map___redArg(v_f_7_, v_s_6_);
v___x_9_ = lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_ResNet_val_spec__0_spec__0(v___x_8_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__0(lean_object* v_L_10_, lean_object* v_T_11_, lean_object* v___x_12_, lean_object* v_t_13_, lean_object* v_m_14_, lean_object* v_act_15_, lean_object* v_dact_16_, lean_object* v_dl_17_, lean_object* v_c_18_, lean_object* v_00_u03b7u_19_, lean_object* v_00_u03b7W_20_, lean_object* v_00_u03b7v_21_, lean_object* v_u_22_, lean_object* v_r_23_){
_start:
{
lean_object* v___x_24_; lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___f_28_; 
v___x_24_ = lp_TensorEngine_TensorEngine_Programs_ResNet_iQ(v_L_10_, v_T_11_, v___x_12_, v_r_23_, v_t_13_);
lean_inc(v_m_14_);
v___x_25_ = lean_apply_1(v_m_14_, v___x_24_);
lean_inc(v_act_15_);
v___x_26_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val(v_act_15_, v_dact_16_, v_dl_17_, v_c_18_, v_00_u03b7u_19_, v_00_u03b7W_20_, v_00_u03b7v_21_, v_L_10_, v_T_11_, v_u_22_, v_m_14_, v_r_23_, v___x_12_);
v___x_27_ = lean_apply_1(v_act_15_, v___x_26_);
v___f_28_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_28_, 0, v___x_25_);
lean_closure_set(v___f_28_, 1, v___x_27_);
return v___f_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__0___boxed(lean_object* v_L_29_, lean_object* v_T_30_, lean_object* v___x_31_, lean_object* v_t_32_, lean_object* v_m_33_, lean_object* v_act_34_, lean_object* v_dact_35_, lean_object* v_dl_36_, lean_object* v_c_37_, lean_object* v_00_u03b7u_38_, lean_object* v_00_u03b7W_39_, lean_object* v_00_u03b7v_40_, lean_object* v_u_41_, lean_object* v_r_42_){
_start:
{
lean_object* v_res_43_; 
v_res_43_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__0(v_L_29_, v_T_30_, v___x_31_, v_t_32_, v_m_33_, v_act_34_, v_dact_35_, v_dl_36_, v_c_37_, v_00_u03b7u_38_, v_00_u03b7W_39_, v_00_u03b7v_40_, v_u_41_, v_r_42_);
lean_dec(v_t_32_);
return v_res_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__1(lean_object* v_L_44_, lean_object* v_T_45_, lean_object* v_m_46_, lean_object* v_dl_47_, lean_object* v_act_48_, lean_object* v_dact_49_, lean_object* v_c_50_, lean_object* v_00_u03b7u_51_, lean_object* v_00_u03b7W_52_, lean_object* v_00_u03b7v_53_, lean_object* v_u_54_, lean_object* v_r_55_){
_start:
{
lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; lean_object* v___f_60_; 
v___x_56_ = lp_TensorEngine_TensorEngine_Programs_ResNet_iO(v_L_44_, v_T_45_, v_r_55_);
lean_inc(v_m_46_);
v___x_57_ = lean_apply_1(v_m_46_, v___x_56_);
lean_inc(v_dl_47_);
v___x_58_ = lean_apply_1(v_dl_47_, v___x_57_);
lean_inc(v_L_44_);
v___x_59_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val(v_act_48_, v_dact_49_, v_dl_47_, v_c_50_, v_00_u03b7u_51_, v_00_u03b7W_52_, v_00_u03b7v_53_, v_L_44_, v_T_45_, v_u_54_, v_m_46_, v_r_55_, v_L_44_);
v___f_60_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_60_, 0, v___x_58_);
lean_closure_set(v___f_60_, 1, v___x_59_);
return v___f_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__2(lean_object* v_L_61_, lean_object* v_T_62_, lean_object* v___x_63_, lean_object* v_t_64_, lean_object* v_m_65_, lean_object* v_s_66_, lean_object* v_act_67_, lean_object* v_dact_68_, lean_object* v_dl_69_, lean_object* v_c_70_, lean_object* v_00_u03b7u_71_, lean_object* v_00_u03b7W_72_, lean_object* v_00_u03b7v_73_, lean_object* v_u_74_, lean_object* v_r_75_){
_start:
{
lean_object* v___x_76_; lean_object* v___x_77_; lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___x_82_; lean_object* v___f_83_; 
v___x_76_ = lp_TensorEngine_TensorEngine_Programs_ResNet_iP(v_L_61_, v_T_62_, v___x_63_, v_r_75_, v_t_64_);
lean_inc(v_m_65_);
v___x_77_ = lean_apply_1(v_m_65_, v___x_76_);
v___x_78_ = lean_unsigned_to_nat(2u);
v___x_79_ = lean_nat_mul(v___x_78_, v_L_61_);
v___x_80_ = lean_nat_add(v___x_79_, v___x_78_);
lean_dec(v___x_79_);
v___x_81_ = lean_nat_sub(v___x_80_, v_s_66_);
lean_dec(v___x_80_);
v___x_82_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val(v_act_67_, v_dact_68_, v_dl_69_, v_c_70_, v_00_u03b7u_71_, v_00_u03b7W_72_, v_00_u03b7v_73_, v_L_61_, v_T_62_, v_u_74_, v_m_65_, v_r_75_, v___x_81_);
v___f_83_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_83_, 0, v___x_77_);
lean_closure_set(v___f_83_, 1, v___x_82_);
return v___f_83_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__2___boxed(lean_object* v_L_84_, lean_object* v_T_85_, lean_object* v___x_86_, lean_object* v_t_87_, lean_object* v_m_88_, lean_object* v_s_89_, lean_object* v_act_90_, lean_object* v_dact_91_, lean_object* v_dl_92_, lean_object* v_c_93_, lean_object* v_00_u03b7u_94_, lean_object* v_00_u03b7W_95_, lean_object* v_00_u03b7v_96_, lean_object* v_u_97_, lean_object* v_r_98_){
_start:
{
lean_object* v_res_99_; 
v_res_99_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__2(v_L_84_, v_T_85_, v___x_86_, v_t_87_, v_m_88_, v_s_89_, v_act_90_, v_dact_91_, v_dl_92_, v_c_93_, v_00_u03b7u_94_, v_00_u03b7W_95_, v_00_u03b7v_96_, v_u_97_, v_r_98_);
lean_dec(v_s_89_);
lean_dec(v_t_87_);
lean_dec(v___x_86_);
return v_res_99_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_val(lean_object* v_act_100_, lean_object* v_dact_101_, lean_object* v_dl_102_, lean_object* v_c_103_, lean_object* v_00_u03b7u_104_, lean_object* v_00_u03b7W_105_, lean_object* v_00_u03b7v_106_, lean_object* v_L_107_, lean_object* v_T_108_, lean_object* v_u_109_, lean_object* v_m_110_, lean_object* v_t_111_, lean_object* v_s_112_){
_start:
{
lean_object* v___x_113_; uint8_t v___x_114_; 
v___x_113_ = lean_unsigned_to_nat(0u);
v___x_114_ = lean_nat_dec_eq(v_s_112_, v___x_113_);
if (v___x_114_ == 0)
{
uint8_t v___x_115_; 
v___x_115_ = lean_nat_dec_le(v_s_112_, v_L_107_);
if (v___x_115_ == 0)
{
lean_object* v___x_116_; lean_object* v___x_117_; uint8_t v___x_118_; 
v___x_116_ = lean_unsigned_to_nat(1u);
v___x_117_ = lean_nat_add(v_L_107_, v___x_116_);
v___x_118_ = lean_nat_dec_eq(v_s_112_, v___x_117_);
if (v___x_118_ == 0)
{
lean_object* v___x_119_; lean_object* v___x_120_; uint8_t v___x_121_; 
v___x_119_ = lean_unsigned_to_nat(2u);
v___x_120_ = lean_nat_add(v_L_107_, v___x_119_);
v___x_121_ = lean_nat_dec_eq(v_s_112_, v___x_120_);
lean_dec(v___x_120_);
if (v___x_121_ == 0)
{
lean_object* v___x_122_; lean_object* v___x_123_; lean_object* v___x_124_; lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___f_127_; lean_object* v___x_128_; lean_object* v___x_129_; lean_object* v___f_130_; lean_object* v___x_131_; lean_object* v___x_132_; lean_object* v___f_133_; lean_object* v___x_134_; lean_object* v___x_135_; lean_object* v___f_136_; lean_object* v___f_137_; lean_object* v___f_138_; lean_object* v___f_139_; lean_object* v___f_140_; 
lean_dec(v___x_117_);
v___x_122_ = lean_nat_sub(v_s_112_, v___x_116_);
lean_inc_n(v_t_111_, 3);
lean_inc_n(v_m_110_, 2);
lean_inc_n(v_u_109_, 3);
lean_inc_n(v_T_108_, 3);
lean_inc_n(v_L_107_, 3);
lean_inc_n(v_00_u03b7v_106_, 2);
lean_inc_n(v_00_u03b7W_105_, 3);
lean_inc_n(v_00_u03b7u_104_, 2);
lean_inc_n(v_c_103_, 4);
lean_inc_n(v_dl_102_, 2);
lean_inc_n(v_dact_101_, 3);
lean_inc_n(v_act_100_, 2);
v___x_123_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val(v_act_100_, v_dact_101_, v_dl_102_, v_c_103_, v_00_u03b7u_104_, v_00_u03b7W_105_, v_00_u03b7v_106_, v_L_107_, v_T_108_, v_u_109_, v_m_110_, v_t_111_, v___x_122_);
v___x_124_ = lean_nat_mul(v___x_119_, v_L_107_);
v___x_125_ = lean_nat_add(v___x_124_, v___x_119_);
lean_dec(v___x_124_);
v___x_126_ = lean_nat_sub(v___x_125_, v_s_112_);
lean_dec(v_s_112_);
lean_dec(v___x_125_);
lean_inc_n(v___x_126_, 2);
v___f_127_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__0___boxed), 14, 13);
lean_closure_set(v___f_127_, 0, v_L_107_);
lean_closure_set(v___f_127_, 1, v_T_108_);
lean_closure_set(v___f_127_, 2, v___x_126_);
lean_closure_set(v___f_127_, 3, v_t_111_);
lean_closure_set(v___f_127_, 4, v_m_110_);
lean_closure_set(v___f_127_, 5, v_act_100_);
lean_closure_set(v___f_127_, 6, v_dact_101_);
lean_closure_set(v___f_127_, 7, v_dl_102_);
lean_closure_set(v___f_127_, 8, v_c_103_);
lean_closure_set(v___f_127_, 9, v_00_u03b7u_104_);
lean_closure_set(v___f_127_, 10, v_00_u03b7W_105_);
lean_closure_set(v___f_127_, 11, v_00_u03b7v_106_);
lean_closure_set(v___f_127_, 12, v_u_109_);
v___x_128_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val(v_act_100_, v_dact_101_, v_dl_102_, v_c_103_, v_00_u03b7u_104_, v_00_u03b7W_105_, v_00_u03b7v_106_, v_L_107_, v_T_108_, v_u_109_, v_m_110_, v_t_111_, v___x_126_);
v___x_129_ = lean_apply_1(v_dact_101_, v___x_128_);
v___f_130_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_130_, 0, v_c_103_);
lean_closure_set(v___f_130_, 1, v___x_129_);
v___x_131_ = lp_TensorEngine_TensorEngine_Programs_ResNet_iB(v_L_107_, v_T_108_, v___x_126_, v_t_111_);
lean_dec(v___x_126_);
lean_dec(v_T_108_);
lean_dec(v_L_107_);
v___x_132_ = lean_apply_1(v_u_109_, v___x_131_);
v___f_133_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_133_, 0, v_00_u03b7W_105_);
lean_closure_set(v___f_133_, 1, v_c_103_);
v___x_134_ = l_List_finRange(v_t_111_);
v___x_135_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_val_spec__0___redArg(v___x_134_, v___f_127_);
v___f_136_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_136_, 0, v___f_133_);
lean_closure_set(v___f_136_, 1, v___x_135_);
v___f_137_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_137_, 0, v___f_136_);
v___f_138_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_138_, 0, v___x_132_);
lean_closure_set(v___f_138_, 1, v___f_137_);
v___f_139_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_139_, 0, v___f_130_);
lean_closure_set(v___f_139_, 1, v___f_138_);
v___f_140_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_140_, 0, v___x_123_);
lean_closure_set(v___f_140_, 1, v___f_139_);
return v___f_140_;
}
else
{
lean_object* v___x_141_; lean_object* v___x_142_; lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___f_145_; 
lean_dec(v_s_112_);
v___x_141_ = lp_TensorEngine_TensorEngine_Programs_ResNet_iO(v_L_107_, v_T_108_, v_t_111_);
lean_inc(v_m_110_);
v___x_142_ = lean_apply_1(v_m_110_, v___x_141_);
lean_inc(v_dl_102_);
v___x_143_ = lean_apply_1(v_dl_102_, v___x_142_);
v___x_144_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val(v_act_100_, v_dact_101_, v_dl_102_, v_c_103_, v_00_u03b7u_104_, v_00_u03b7W_105_, v_00_u03b7v_106_, v_L_107_, v_T_108_, v_u_109_, v_m_110_, v_t_111_, v___x_117_);
v___f_145_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_145_, 0, v___x_143_);
lean_closure_set(v___f_145_, 1, v___x_144_);
return v___f_145_;
}
}
else
{
lean_object* v___f_146_; lean_object* v___x_147_; lean_object* v___x_148_; lean_object* v___x_149_; lean_object* v___f_150_; lean_object* v___f_151_; lean_object* v___f_152_; 
lean_dec(v___x_117_);
lean_dec(v_s_112_);
lean_inc(v_u_109_);
lean_inc(v_00_u03b7v_106_);
v___f_146_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__1), 12, 11);
lean_closure_set(v___f_146_, 0, v_L_107_);
lean_closure_set(v___f_146_, 1, v_T_108_);
lean_closure_set(v___f_146_, 2, v_m_110_);
lean_closure_set(v___f_146_, 3, v_dl_102_);
lean_closure_set(v___f_146_, 4, v_act_100_);
lean_closure_set(v___f_146_, 5, v_dact_101_);
lean_closure_set(v___f_146_, 6, v_c_103_);
lean_closure_set(v___f_146_, 7, v_00_u03b7u_104_);
lean_closure_set(v___f_146_, 8, v_00_u03b7W_105_);
lean_closure_set(v___f_146_, 9, v_00_u03b7v_106_);
lean_closure_set(v___f_146_, 10, v_u_109_);
v___x_147_ = lean_apply_1(v_u_109_, v___x_116_);
v___x_148_ = l_List_finRange(v_t_111_);
v___x_149_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_val_spec__0___redArg(v___x_148_, v___f_146_);
v___f_150_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_150_, 0, v_00_u03b7v_106_);
lean_closure_set(v___f_150_, 1, v___x_149_);
v___f_151_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_151_, 0, v___f_150_);
v___f_152_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_152_, 0, v___x_147_);
lean_closure_set(v___f_152_, 1, v___f_151_);
return v___f_152_;
}
}
else
{
lean_object* v___x_153_; lean_object* v___x_154_; lean_object* v___f_155_; lean_object* v___x_156_; lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___f_159_; lean_object* v___x_160_; lean_object* v___x_161_; lean_object* v___f_162_; lean_object* v___f_163_; lean_object* v___f_164_; lean_object* v___f_165_; lean_object* v___f_166_; 
v___x_153_ = lean_unsigned_to_nat(1u);
v___x_154_ = lean_nat_sub(v_s_112_, v___x_153_);
lean_inc_n(v_u_109_, 2);
lean_inc(v_00_u03b7v_106_);
lean_inc_n(v_00_u03b7W_105_, 2);
lean_inc(v_00_u03b7u_104_);
lean_inc_n(v_c_103_, 3);
lean_inc(v_dl_102_);
lean_inc(v_dact_101_);
lean_inc(v_act_100_);
lean_inc(v_m_110_);
lean_inc_n(v_t_111_, 2);
lean_inc_n(v___x_154_, 2);
lean_inc_n(v_T_108_, 2);
lean_inc_n(v_L_107_, 2);
v___f_155_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__2___boxed), 15, 14);
lean_closure_set(v___f_155_, 0, v_L_107_);
lean_closure_set(v___f_155_, 1, v_T_108_);
lean_closure_set(v___f_155_, 2, v___x_154_);
lean_closure_set(v___f_155_, 3, v_t_111_);
lean_closure_set(v___f_155_, 4, v_m_110_);
lean_closure_set(v___f_155_, 5, v_s_112_);
lean_closure_set(v___f_155_, 6, v_act_100_);
lean_closure_set(v___f_155_, 7, v_dact_101_);
lean_closure_set(v___f_155_, 8, v_dl_102_);
lean_closure_set(v___f_155_, 9, v_c_103_);
lean_closure_set(v___f_155_, 10, v_00_u03b7u_104_);
lean_closure_set(v___f_155_, 11, v_00_u03b7W_105_);
lean_closure_set(v___f_155_, 12, v_00_u03b7v_106_);
lean_closure_set(v___f_155_, 13, v_u_109_);
v___x_156_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val(v_act_100_, v_dact_101_, v_dl_102_, v_c_103_, v_00_u03b7u_104_, v_00_u03b7W_105_, v_00_u03b7v_106_, v_L_107_, v_T_108_, v_u_109_, v_m_110_, v_t_111_, v___x_154_);
v___x_157_ = lp_TensorEngine_TensorEngine_Programs_ResNet_iF(v_L_107_, v_T_108_, v___x_154_, v_t_111_);
lean_dec(v___x_154_);
lean_dec(v_T_108_);
lean_dec(v_L_107_);
v___x_158_ = lean_apply_1(v_u_109_, v___x_157_);
v___f_159_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_159_, 0, v_00_u03b7W_105_);
lean_closure_set(v___f_159_, 1, v_c_103_);
v___x_160_ = l_List_finRange(v_t_111_);
v___x_161_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_val_spec__0___redArg(v___x_160_, v___f_155_);
v___f_162_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_162_, 0, v___f_159_);
lean_closure_set(v___f_162_, 1, v___x_161_);
v___f_163_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_163_, 0, v___f_162_);
v___f_164_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_164_, 0, v___x_158_);
lean_closure_set(v___f_164_, 1, v___f_163_);
v___f_165_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_165_, 0, v_c_103_);
lean_closure_set(v___f_165_, 1, v___f_164_);
v___f_166_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_166_, 0, v___x_156_);
lean_closure_set(v___f_166_, 1, v___f_165_);
return v___f_166_;
}
}
else
{
lean_object* v___f_167_; lean_object* v___x_168_; lean_object* v___x_169_; lean_object* v___x_170_; lean_object* v___f_171_; lean_object* v___f_172_; lean_object* v___f_173_; 
lean_dec(v_s_112_);
lean_inc(v_u_109_);
lean_inc(v_00_u03b7u_104_);
v___f_167_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__3), 12, 11);
lean_closure_set(v___f_167_, 0, v_L_107_);
lean_closure_set(v___f_167_, 1, v_act_100_);
lean_closure_set(v___f_167_, 2, v_dact_101_);
lean_closure_set(v___f_167_, 3, v_dl_102_);
lean_closure_set(v___f_167_, 4, v_c_103_);
lean_closure_set(v___f_167_, 5, v_00_u03b7u_104_);
lean_closure_set(v___f_167_, 6, v_00_u03b7W_105_);
lean_closure_set(v___f_167_, 7, v_00_u03b7v_106_);
lean_closure_set(v___f_167_, 8, v_T_108_);
lean_closure_set(v___f_167_, 9, v_u_109_);
lean_closure_set(v___f_167_, 10, v_m_110_);
v___x_168_ = lean_apply_1(v_u_109_, v___x_113_);
v___x_169_ = l_List_finRange(v_t_111_);
v___x_170_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_val_spec__0___redArg(v___x_169_, v___f_167_);
v___f_171_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_171_, 0, v_00_u03b7u_104_);
lean_closure_set(v___f_171_, 1, v___x_170_);
v___f_172_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_172_, 0, v___f_171_);
v___f_173_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_173_, 0, v___x_168_);
lean_closure_set(v___f_173_, 1, v___f_172_);
return v___f_173_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_val___lam__3(lean_object* v_L_174_, lean_object* v_act_175_, lean_object* v_dact_176_, lean_object* v_dl_177_, lean_object* v_c_178_, lean_object* v_00_u03b7u_179_, lean_object* v_00_u03b7W_180_, lean_object* v_00_u03b7v_181_, lean_object* v_T_182_, lean_object* v_u_183_, lean_object* v_m_184_, lean_object* v_r_185_){
_start:
{
lean_object* v___x_186_; lean_object* v___x_187_; lean_object* v___x_188_; lean_object* v___x_189_; 
v___x_186_ = lean_unsigned_to_nat(2u);
v___x_187_ = lean_nat_mul(v___x_186_, v_L_174_);
v___x_188_ = lean_nat_add(v___x_187_, v___x_186_);
lean_dec(v___x_187_);
v___x_189_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val(v_act_175_, v_dact_176_, v_dl_177_, v_c_178_, v_00_u03b7u_179_, v_00_u03b7W_180_, v_00_u03b7v_181_, v_L_174_, v_T_182_, v_u_183_, v_m_184_, v_r_185_, v___x_188_);
return v___x_189_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_val_spec__0(lean_object* v_00_u03b9_190_, lean_object* v_s_191_, lean_object* v_f_192_){
_start:
{
lean_object* v___x_193_; 
v___x_193_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_ResNet_val_spec__0___redArg(v_s_191_, v_f_192_);
return v___x_193_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Layout(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Rows(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Layout(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
