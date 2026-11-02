// Lean compiler output
// Module: TensorEngine.Proofs.PreNormLimit.Prog
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.PreNormLimit.Rows public import TensorEngine.Proofs.Programs.General.Defs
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
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_dec(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_eg___boxed(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_val(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_iM(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_wRow(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_useBlk(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_useBlk___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_rMat(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_rMat___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_PreNorm_rTr(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_rTr___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_rSig(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_rSig___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_zRow(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_rPhi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_rPsi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_useBlk(lean_object* v_L_1_, lean_object* v_T_2_, lean_object* v_k_3_){
_start:
{
lean_object* v___x_4_; 
v___x_4_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_dec(v_L_1_, v_T_2_, v_k_3_);
switch(lean_obj_tag(v___x_4_))
{
case 4:
{
lean_object* v_l_5_; lean_object* v___x_6_; 
v_l_5_ = lean_ctor_get(v___x_4_, 1);
lean_inc(v_l_5_);
lean_dec_ref_known(v___x_4_, 2);
v___x_6_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_6_, 0, v_l_5_);
return v___x_6_;
}
case 7:
{
lean_object* v_l_7_; lean_object* v___x_8_; 
v_l_7_ = lean_ctor_get(v___x_4_, 1);
lean_inc(v_l_7_);
lean_dec_ref_known(v___x_4_, 2);
v___x_8_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_8_, 0, v_l_7_);
return v___x_8_;
}
default: 
{
lean_object* v___x_9_; 
lean_dec(v___x_4_);
v___x_9_ = lean_box(0);
return v___x_9_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_useBlk___boxed(lean_object* v_L_10_, lean_object* v_T_11_, lean_object* v_k_12_){
_start:
{
lean_object* v_res_13_; 
v_res_13_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_useBlk(v_L_10_, v_T_11_, v_k_12_);
lean_dec(v_k_12_);
lean_dec(v_T_11_);
lean_dec(v_L_10_);
return v_res_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_rMat(lean_object* v_L_14_, lean_object* v_T_15_, lean_object* v_k_16_){
_start:
{
lean_object* v___x_17_; 
v___x_17_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_useBlk(v_L_14_, v_T_15_, v_k_16_);
if (lean_obj_tag(v___x_17_) == 0)
{
lean_object* v___x_18_; uint8_t v___x_19_; 
v___x_18_ = lean_unsigned_to_nat(0u);
v___x_19_ = lean_nat_dec_eq(v_k_16_, v___x_18_);
if (v___x_19_ == 0)
{
lean_object* v___x_20_; uint8_t v___x_21_; 
v___x_20_ = lean_unsigned_to_nat(1u);
v___x_21_ = lean_nat_dec_eq(v_k_16_, v___x_20_);
if (v___x_21_ == 0)
{
lean_object* v___x_22_; lean_object* v___x_23_; 
v___x_22_ = lean_unsigned_to_nat(2u);
v___x_23_ = lean_nat_add(v_L_14_, v___x_22_);
return v___x_23_;
}
else
{
lean_object* v___x_24_; 
v___x_24_ = lean_nat_add(v_L_14_, v___x_20_);
return v___x_24_;
}
}
else
{
lean_inc(v_L_14_);
return v_L_14_;
}
}
else
{
lean_object* v_val_25_; uint8_t v___x_26_; 
v_val_25_ = lean_ctor_get(v___x_17_, 0);
lean_inc(v_val_25_);
lean_dec_ref_known(v___x_17_, 1);
v___x_26_ = lean_nat_dec_le(v_val_25_, v_L_14_);
if (v___x_26_ == 0)
{
lean_dec(v_val_25_);
lean_inc(v_L_14_);
return v_L_14_;
}
else
{
return v_val_25_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_rMat___boxed(lean_object* v_L_27_, lean_object* v_T_28_, lean_object* v_k_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_rMat(v_L_27_, v_T_28_, v_k_29_);
lean_dec(v_k_29_);
lean_dec(v_T_28_);
lean_dec(v_L_27_);
return v_res_30_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_PreNorm_rTr(lean_object* v_L_31_, lean_object* v_T_32_, lean_object* v_k_33_){
_start:
{
lean_object* v___x_34_; 
v___x_34_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_dec(v_L_31_, v_T_32_, v_k_33_);
if (lean_obj_tag(v___x_34_) == 7)
{
uint8_t v___x_35_; 
lean_dec_ref_known(v___x_34_, 2);
v___x_35_ = 1;
return v___x_35_;
}
else
{
uint8_t v___x_36_; 
lean_dec(v___x_34_);
v___x_36_ = 0;
return v___x_36_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_rTr___boxed(lean_object* v_L_37_, lean_object* v_T_38_, lean_object* v_k_39_){
_start:
{
uint8_t v_res_40_; lean_object* v_r_41_; 
v_res_40_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_rTr(v_L_37_, v_T_38_, v_k_39_);
lean_dec(v_k_39_);
lean_dec(v_T_38_);
lean_dec(v_L_37_);
v_r_41_ = lean_box(v_res_40_);
return v_r_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_rSig(lean_object* v_s0_42_, lean_object* v_00_u03c3v_43_, lean_object* v_k_44_){
_start:
{
lean_object* v___x_45_; uint8_t v___x_46_; 
v___x_45_ = lean_unsigned_to_nat(0u);
v___x_46_ = lean_nat_dec_eq(v_k_44_, v___x_45_);
if (v___x_46_ == 0)
{
lean_object* v___x_47_; uint8_t v___x_48_; 
v___x_47_ = lean_unsigned_to_nat(1u);
v___x_48_ = lean_nat_dec_eq(v_k_44_, v___x_47_);
if (v___x_48_ == 0)
{
lean_object* v___x_49_; 
v___x_49_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_49_;
}
else
{
lean_inc(v_00_u03c3v_43_);
return v_00_u03c3v_43_;
}
}
else
{
lean_inc(v_s0_42_);
return v_s0_42_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_rSig___boxed(lean_object* v_s0_50_, lean_object* v_00_u03c3v_51_, lean_object* v_k_52_){
_start:
{
lean_object* v_res_53_; 
v_res_53_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_rSig(v_s0_50_, v_00_u03c3v_51_, v_k_52_);
lean_dec(v_k_52_);
lean_dec(v_00_u03c3v_51_);
lean_dec(v_s0_50_);
return v_res_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_zRow(lean_object* v_act_54_, lean_object* v_dact_55_, lean_object* v_dl_56_, lean_object* v_sc_57_, lean_object* v_c_58_, lean_object* v_00_u03b7u_59_, lean_object* v_00_u03b7W_60_, lean_object* v_00_u03b7v_61_, lean_object* v_00_u03b3_62_, lean_object* v_L_63_, lean_object* v_T_64_, lean_object* v_u_65_, lean_object* v_m_66_, lean_object* v_t_67_, lean_object* v_l_68_){
_start:
{
lean_object* v___x_69_; lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___f_72_; lean_object* v___x_73_; lean_object* v___f_74_; lean_object* v___x_75_; 
v___x_69_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_iM(v_L_63_, v_T_64_, v_l_68_, v_t_67_);
lean_inc(v_m_66_);
v___x_70_ = lean_apply_1(v_m_66_, v___x_69_);
lean_inc(v_sc_57_);
v___x_71_ = lean_apply_1(v_sc_57_, v___x_70_);
lean_inc(v_00_u03b3_62_);
v___f_72_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_72_, 0, v_00_u03b3_62_);
lean_closure_set(v___f_72_, 1, v___x_71_);
lean_inc(v_act_54_);
v___x_73_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_val(v_act_54_, v_dact_55_, v_dl_56_, v_sc_57_, v_c_58_, v_00_u03b7u_59_, v_00_u03b7W_60_, v_00_u03b7v_61_, v_00_u03b3_62_, v_L_63_, v_T_64_, v_u_65_, v_m_66_, v_t_67_, v_l_68_);
v___f_74_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_74_, 0, v___f_72_);
lean_closure_set(v___f_74_, 1, v___x_73_);
v___x_75_ = lean_apply_1(v_act_54_, v___f_74_);
return v___x_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_rPhi(lean_object* v_act_76_, lean_object* v_dact_77_, lean_object* v_dl_78_, lean_object* v_sc_79_, lean_object* v_c_80_, lean_object* v_00_u03b7u_81_, lean_object* v_00_u03b7W_82_, lean_object* v_00_u03b7v_83_, lean_object* v_00_u03b3_84_, lean_object* v_L_85_, lean_object* v_T_86_, lean_object* v_k_87_, lean_object* v_m_88_, lean_object* v_u_89_){
_start:
{
lean_object* v___x_90_; 
v___x_90_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_dec(v_L_85_, v_T_86_, v_k_87_);
switch(lean_obj_tag(v___x_90_))
{
case 4:
{
lean_object* v_t_91_; lean_object* v_l_92_; lean_object* v___x_93_; lean_object* v___x_94_; lean_object* v___x_95_; 
v_t_91_ = lean_ctor_get(v___x_90_, 0);
lean_inc(v_t_91_);
v_l_92_ = lean_ctor_get(v___x_90_, 1);
lean_inc(v_l_92_);
lean_dec_ref_known(v___x_90_, 2);
lean_inc(v_k_87_);
v___x_93_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_93_, 0, v_k_87_);
lean_closure_set(v___x_93_, 1, v_u_89_);
v___x_94_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_94_, 0, v_k_87_);
lean_closure_set(v___x_94_, 1, v_m_88_);
v___x_95_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_zRow(v_act_76_, v_dact_77_, v_dl_78_, v_sc_79_, v_c_80_, v_00_u03b7u_81_, v_00_u03b7W_82_, v_00_u03b7v_83_, v_00_u03b3_84_, v_L_85_, v_T_86_, v___x_93_, v___x_94_, v_t_91_, v_l_92_);
return v___x_95_;
}
case 7:
{
lean_object* v_t_96_; lean_object* v_l_97_; lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; lean_object* v___x_106_; 
v_t_96_ = lean_ctor_get(v___x_90_, 0);
lean_inc(v_t_96_);
v_l_97_ = lean_ctor_get(v___x_90_, 1);
lean_inc(v_l_97_);
lean_dec_ref_known(v___x_90_, 2);
lean_inc(v_k_87_);
v___x_98_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_98_, 0, v_k_87_);
lean_closure_set(v___x_98_, 1, v_u_89_);
v___x_99_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_99_, 0, v_k_87_);
lean_closure_set(v___x_99_, 1, v_m_88_);
v___x_100_ = lean_unsigned_to_nat(2u);
v___x_101_ = lean_nat_mul(v___x_100_, v_L_85_);
v___x_102_ = lean_nat_add(v___x_101_, v___x_100_);
lean_dec(v___x_101_);
v___x_103_ = lean_unsigned_to_nat(1u);
v___x_104_ = lean_nat_add(v_l_97_, v___x_103_);
lean_dec(v_l_97_);
v___x_105_ = lean_nat_sub(v___x_102_, v___x_104_);
lean_dec(v___x_104_);
lean_dec(v___x_102_);
v___x_106_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_val(v_act_76_, v_dact_77_, v_dl_78_, v_sc_79_, v_c_80_, v_00_u03b7u_81_, v_00_u03b7W_82_, v_00_u03b7v_83_, v_00_u03b3_84_, v_L_85_, v_T_86_, v___x_98_, v___x_99_, v_t_96_, v___x_105_);
return v___x_106_;
}
default: 
{
lean_object* v___x_107_; 
lean_dec(v___x_90_);
lean_dec(v_u_89_);
lean_dec(v_m_88_);
lean_dec(v_k_87_);
lean_dec(v_T_86_);
lean_dec(v_L_85_);
lean_dec(v_00_u03b3_84_);
lean_dec(v_00_u03b7v_83_);
lean_dec(v_00_u03b7W_82_);
lean_dec(v_00_u03b7u_81_);
lean_dec(v_c_80_);
lean_dec(v_sc_79_);
lean_dec(v_dl_78_);
lean_dec(v_dact_77_);
lean_dec(v_act_76_);
v___x_107_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_107_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_rPsi(lean_object* v_act_108_, lean_object* v_dact_109_, lean_object* v_dl_110_, lean_object* v_sc_111_, lean_object* v_c_112_, lean_object* v_00_u03b7u_113_, lean_object* v_00_u03b7W_114_, lean_object* v_00_u03b7v_115_, lean_object* v_00_u03b3_116_, lean_object* v_L_117_, lean_object* v_T_118_, lean_object* v_k_119_, lean_object* v_m_120_, lean_object* v_u_121_){
_start:
{
lean_object* v___x_122_; 
v___x_122_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_dec(v_L_117_, v_T_118_, v_k_119_);
switch(lean_obj_tag(v___x_122_))
{
case 2:
{
lean_object* v_t_123_; lean_object* v_l_124_; lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; lean_object* v___f_128_; 
v_t_123_ = lean_ctor_get(v___x_122_, 0);
lean_inc(v_t_123_);
v_l_124_ = lean_ctor_get(v___x_122_, 1);
lean_inc(v_l_124_);
lean_dec_ref_known(v___x_122_, 2);
lean_inc(v_k_119_);
v___x_125_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_125_, 0, v_k_119_);
lean_closure_set(v___x_125_, 1, v_u_121_);
v___x_126_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_126_, 0, v_k_119_);
lean_closure_set(v___x_126_, 1, v_m_120_);
v___x_127_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_val(v_act_108_, v_dact_109_, v_dl_110_, v_sc_111_, v_c_112_, v_00_u03b7u_113_, v_00_u03b7W_114_, v_00_u03b7v_115_, v_00_u03b3_116_, v_L_117_, v_T_118_, v___x_125_, v___x_126_, v_t_123_, v_l_124_);
lean_inc(v___x_127_);
v___f_128_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_128_, 0, v___x_127_);
lean_closure_set(v___f_128_, 1, v___x_127_);
return v___f_128_;
}
case 3:
{
lean_object* v_t_129_; lean_object* v_l_130_; lean_object* v_r_131_; uint8_t v___x_132_; 
v_t_129_ = lean_ctor_get(v___x_122_, 0);
lean_inc(v_t_129_);
v_l_130_ = lean_ctor_get(v___x_122_, 1);
lean_inc(v_l_130_);
v_r_131_ = lean_ctor_get(v___x_122_, 2);
lean_inc(v_r_131_);
lean_dec_ref_known(v___x_122_, 3);
v___x_132_ = lean_nat_dec_lt(v_r_131_, v_t_129_);
if (v___x_132_ == 0)
{
lean_object* v___x_133_; 
lean_dec(v_r_131_);
lean_dec(v_l_130_);
lean_dec(v_t_129_);
lean_dec(v_u_121_);
lean_dec(v_m_120_);
lean_dec(v_k_119_);
lean_dec(v_T_118_);
lean_dec(v_L_117_);
lean_dec(v_00_u03b3_116_);
lean_dec(v_00_u03b7v_115_);
lean_dec(v_00_u03b7W_114_);
lean_dec(v_00_u03b7u_113_);
lean_dec(v_c_112_);
lean_dec(v_sc_111_);
lean_dec(v_dl_110_);
lean_dec(v_dact_109_);
lean_dec(v_act_108_);
v___x_133_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_133_;
}
else
{
lean_object* v___x_134_; lean_object* v___x_135_; lean_object* v___x_136_; lean_object* v___x_137_; lean_object* v___f_138_; 
lean_inc(v_k_119_);
v___x_134_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_134_, 0, v_k_119_);
lean_closure_set(v___x_134_, 1, v_u_121_);
v___x_135_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_135_, 0, v_k_119_);
lean_closure_set(v___x_135_, 1, v_m_120_);
lean_inc(v_l_130_);
lean_inc_ref(v___x_135_);
lean_inc_ref(v___x_134_);
lean_inc(v_T_118_);
lean_inc(v_L_117_);
lean_inc(v_00_u03b3_116_);
lean_inc(v_00_u03b7v_115_);
lean_inc(v_00_u03b7W_114_);
lean_inc(v_00_u03b7u_113_);
lean_inc(v_c_112_);
lean_inc(v_sc_111_);
lean_inc(v_dl_110_);
lean_inc(v_dact_109_);
lean_inc(v_act_108_);
v___x_136_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_zRow(v_act_108_, v_dact_109_, v_dl_110_, v_sc_111_, v_c_112_, v_00_u03b7u_113_, v_00_u03b7W_114_, v_00_u03b7v_115_, v_00_u03b3_116_, v_L_117_, v_T_118_, v___x_134_, v___x_135_, v_r_131_, v_l_130_);
v___x_137_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_zRow(v_act_108_, v_dact_109_, v_dl_110_, v_sc_111_, v_c_112_, v_00_u03b7u_113_, v_00_u03b7W_114_, v_00_u03b7v_115_, v_00_u03b3_116_, v_L_117_, v_T_118_, v___x_134_, v___x_135_, v_t_129_, v_l_130_);
v___f_138_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_138_, 0, v___x_136_);
lean_closure_set(v___f_138_, 1, v___x_137_);
return v___f_138_;
}
}
case 5:
{
lean_object* v_t_139_; lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___x_142_; lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; lean_object* v___f_146_; 
v_t_139_ = lean_ctor_get(v___x_122_, 0);
lean_inc_n(v_t_139_, 2);
lean_dec_ref_known(v___x_122_, 1);
lean_inc(v_k_119_);
v___x_140_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_140_, 0, v_k_119_);
lean_closure_set(v___x_140_, 1, v_u_121_);
v___x_141_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_141_, 0, v_k_119_);
lean_closure_set(v___x_141_, 1, v_m_120_);
v___x_142_ = lean_unsigned_to_nat(1u);
v___x_143_ = lean_nat_add(v_L_117_, v___x_142_);
lean_inc_ref(v___x_141_);
lean_inc_ref(v___x_140_);
lean_inc(v_T_118_);
lean_inc_n(v_L_117_, 2);
lean_inc(v_00_u03b3_116_);
lean_inc(v_00_u03b7v_115_);
lean_inc(v_00_u03b7W_114_);
lean_inc(v_00_u03b7u_113_);
lean_inc(v_c_112_);
lean_inc(v_sc_111_);
lean_inc(v_dl_110_);
lean_inc(v_dact_109_);
lean_inc(v_act_108_);
v___x_144_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_val(v_act_108_, v_dact_109_, v_dl_110_, v_sc_111_, v_c_112_, v_00_u03b7u_113_, v_00_u03b7W_114_, v_00_u03b7v_115_, v_00_u03b3_116_, v_L_117_, v_T_118_, v___x_140_, v___x_141_, v_t_139_, v___x_143_);
v___x_145_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_val(v_act_108_, v_dact_109_, v_dl_110_, v_sc_111_, v_c_112_, v_00_u03b7u_113_, v_00_u03b7W_114_, v_00_u03b7v_115_, v_00_u03b3_116_, v_L_117_, v_T_118_, v___x_140_, v___x_141_, v_t_139_, v_L_117_);
v___f_146_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_146_, 0, v___x_144_);
lean_closure_set(v___f_146_, 1, v___x_145_);
return v___f_146_;
}
case 6:
{
lean_object* v_t_147_; lean_object* v_l_148_; lean_object* v_r_149_; uint8_t v___x_150_; 
v_t_147_ = lean_ctor_get(v___x_122_, 0);
lean_inc(v_t_147_);
v_l_148_ = lean_ctor_get(v___x_122_, 1);
lean_inc(v_l_148_);
v_r_149_ = lean_ctor_get(v___x_122_, 2);
lean_inc(v_r_149_);
lean_dec_ref_known(v___x_122_, 3);
v___x_150_ = lean_nat_dec_lt(v_r_149_, v_t_147_);
if (v___x_150_ == 0)
{
lean_object* v___x_151_; 
lean_dec(v_r_149_);
lean_dec(v_l_148_);
lean_dec(v_t_147_);
lean_dec(v_u_121_);
lean_dec(v_m_120_);
lean_dec(v_k_119_);
lean_dec(v_T_118_);
lean_dec(v_L_117_);
lean_dec(v_00_u03b3_116_);
lean_dec(v_00_u03b7v_115_);
lean_dec(v_00_u03b7W_114_);
lean_dec(v_00_u03b7u_113_);
lean_dec(v_c_112_);
lean_dec(v_sc_111_);
lean_dec(v_dl_110_);
lean_dec(v_dact_109_);
lean_dec(v_act_108_);
v___x_151_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_151_;
}
else
{
lean_object* v___x_152_; lean_object* v___x_153_; lean_object* v___x_154_; lean_object* v___x_155_; lean_object* v___x_156_; lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___x_159_; lean_object* v___x_160_; lean_object* v___x_161_; lean_object* v___f_162_; 
lean_inc(v_k_119_);
v___x_152_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_152_, 0, v_k_119_);
lean_closure_set(v___x_152_, 1, v_u_121_);
v___x_153_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_153_, 0, v_k_119_);
lean_closure_set(v___x_153_, 1, v_m_120_);
v___x_154_ = lean_unsigned_to_nat(2u);
v___x_155_ = lean_nat_mul(v___x_154_, v_L_117_);
v___x_156_ = lean_nat_add(v___x_155_, v___x_154_);
lean_dec(v___x_155_);
v___x_157_ = lean_unsigned_to_nat(1u);
v___x_158_ = lean_nat_add(v_l_148_, v___x_157_);
lean_dec(v_l_148_);
v___x_159_ = lean_nat_sub(v___x_156_, v___x_158_);
lean_dec(v___x_158_);
lean_dec(v___x_156_);
lean_inc(v___x_159_);
lean_inc_ref(v___x_153_);
lean_inc_ref(v___x_152_);
lean_inc(v_T_118_);
lean_inc(v_L_117_);
lean_inc(v_00_u03b3_116_);
lean_inc(v_00_u03b7v_115_);
lean_inc(v_00_u03b7W_114_);
lean_inc(v_00_u03b7u_113_);
lean_inc(v_c_112_);
lean_inc(v_sc_111_);
lean_inc(v_dl_110_);
lean_inc(v_dact_109_);
lean_inc(v_act_108_);
v___x_160_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_val(v_act_108_, v_dact_109_, v_dl_110_, v_sc_111_, v_c_112_, v_00_u03b7u_113_, v_00_u03b7W_114_, v_00_u03b7v_115_, v_00_u03b3_116_, v_L_117_, v_T_118_, v___x_152_, v___x_153_, v_r_149_, v___x_159_);
v___x_161_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_val(v_act_108_, v_dact_109_, v_dl_110_, v_sc_111_, v_c_112_, v_00_u03b7u_113_, v_00_u03b7W_114_, v_00_u03b7v_115_, v_00_u03b3_116_, v_L_117_, v_T_118_, v___x_152_, v___x_153_, v_t_147_, v___x_159_);
v___f_162_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_162_, 0, v___x_160_);
lean_closure_set(v___f_162_, 1, v___x_161_);
return v___f_162_;
}
}
case 8:
{
lean_object* v_t_163_; lean_object* v_l_164_; lean_object* v___x_165_; lean_object* v___x_166_; lean_object* v___x_167_; lean_object* v___x_168_; lean_object* v___f_169_; 
v_t_163_ = lean_ctor_get(v___x_122_, 0);
lean_inc_n(v_t_163_, 2);
v_l_164_ = lean_ctor_get(v___x_122_, 1);
lean_inc_n(v_l_164_, 2);
lean_dec_ref_known(v___x_122_, 2);
lean_inc(v_k_119_);
v___x_165_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_165_, 0, v_k_119_);
lean_closure_set(v___x_165_, 1, v_u_121_);
v___x_166_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_166_, 0, v_k_119_);
lean_closure_set(v___x_166_, 1, v_m_120_);
lean_inc_ref(v___x_166_);
lean_inc_ref(v___x_165_);
lean_inc(v_T_118_);
lean_inc(v_L_117_);
lean_inc(v_00_u03b3_116_);
lean_inc(v_00_u03b7v_115_);
lean_inc(v_00_u03b7W_114_);
lean_inc(v_00_u03b7u_113_);
lean_inc(v_c_112_);
lean_inc(v_sc_111_);
lean_inc(v_dl_110_);
lean_inc(v_dact_109_);
lean_inc(v_act_108_);
v___x_167_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_wRow(v_act_108_, v_dact_109_, v_dl_110_, v_sc_111_, v_c_112_, v_00_u03b7u_113_, v_00_u03b7W_114_, v_00_u03b7v_115_, v_00_u03b3_116_, v_L_117_, v_T_118_, v___x_165_, v___x_166_, v_t_163_, v_l_164_);
v___x_168_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_val(v_act_108_, v_dact_109_, v_dl_110_, v_sc_111_, v_c_112_, v_00_u03b7u_113_, v_00_u03b7W_114_, v_00_u03b7v_115_, v_00_u03b3_116_, v_L_117_, v_T_118_, v___x_165_, v___x_166_, v_t_163_, v_l_164_);
v___f_169_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_169_, 0, v___x_167_);
lean_closure_set(v___f_169_, 1, v___x_168_);
return v___f_169_;
}
default: 
{
lean_object* v___x_170_; 
lean_dec(v___x_122_);
lean_dec(v_u_121_);
lean_dec(v_m_120_);
lean_dec(v_k_119_);
lean_dec(v_T_118_);
lean_dec(v_L_117_);
lean_dec(v_00_u03b3_116_);
lean_dec(v_00_u03b7v_115_);
lean_dec(v_00_u03b7W_114_);
lean_dec(v_00_u03b7u_113_);
lean_dec(v_c_112_);
lean_dec(v_sc_111_);
lean_dec(v_dl_110_);
lean_dec(v_dact_109_);
lean_dec(v_act_108_);
v___x_170_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_170_;
}
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_PreNormLimit_Rows(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_PreNormLimit_Prog(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_PreNormLimit_Rows(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
