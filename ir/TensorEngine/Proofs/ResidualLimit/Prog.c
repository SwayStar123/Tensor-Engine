// Lean compiler output
// Module: TensorEngine.Proofs.ResidualLimit.Prog
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.General.Defs public import TensorEngine.Proofs.ResidualLimit.Rows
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
lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_dec(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_TensorEngine_TensorEngine_Programs_eg___boxed(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_val(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_useBlk(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_useBlk___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_rMat(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_rMat___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_ResNet_rTr(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_rTr___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_rSig(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_rSig___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_rPhi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_rPsi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_useBlk(lean_object* v_L_1_, lean_object* v_T_2_, lean_object* v_k_3_){
_start:
{
lean_object* v___x_4_; 
v___x_4_ = lp_TensorEngine_TensorEngine_Programs_ResNet_dec(v_L_1_, v_T_2_, v_k_3_);
switch(lean_obj_tag(v___x_4_))
{
case 3:
{
lean_object* v_l_5_; lean_object* v___x_6_; 
v_l_5_ = lean_ctor_get(v___x_4_, 1);
lean_inc(v_l_5_);
lean_dec_ref_known(v___x_4_, 2);
v___x_6_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_6_, 0, v_l_5_);
return v___x_6_;
}
case 6:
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_useBlk___boxed(lean_object* v_L_10_, lean_object* v_T_11_, lean_object* v_k_12_){
_start:
{
lean_object* v_res_13_; 
v_res_13_ = lp_TensorEngine_TensorEngine_Programs_ResNet_useBlk(v_L_10_, v_T_11_, v_k_12_);
lean_dec(v_k_12_);
lean_dec(v_T_11_);
lean_dec(v_L_10_);
return v_res_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_rMat(lean_object* v_L_14_, lean_object* v_T_15_, lean_object* v_k_16_){
_start:
{
lean_object* v___x_17_; 
v___x_17_ = lp_TensorEngine_TensorEngine_Programs_ResNet_useBlk(v_L_14_, v_T_15_, v_k_16_);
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_rMat___boxed(lean_object* v_L_27_, lean_object* v_T_28_, lean_object* v_k_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine_TensorEngine_Programs_ResNet_rMat(v_L_27_, v_T_28_, v_k_29_);
lean_dec(v_k_29_);
lean_dec(v_T_28_);
lean_dec(v_L_27_);
return v_res_30_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_ResNet_rTr(lean_object* v_L_31_, lean_object* v_T_32_, lean_object* v_k_33_){
_start:
{
lean_object* v___x_34_; 
v___x_34_ = lp_TensorEngine_TensorEngine_Programs_ResNet_dec(v_L_31_, v_T_32_, v_k_33_);
if (lean_obj_tag(v___x_34_) == 6)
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_rTr___boxed(lean_object* v_L_37_, lean_object* v_T_38_, lean_object* v_k_39_){
_start:
{
uint8_t v_res_40_; lean_object* v_r_41_; 
v_res_40_ = lp_TensorEngine_TensorEngine_Programs_ResNet_rTr(v_L_37_, v_T_38_, v_k_39_);
lean_dec(v_k_39_);
lean_dec(v_T_38_);
lean_dec(v_L_37_);
v_r_41_ = lean_box(v_res_40_);
return v_r_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_rSig(lean_object* v_s0_42_, lean_object* v_00_u03c3v_43_, lean_object* v_k_44_){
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_rSig___boxed(lean_object* v_s0_50_, lean_object* v_00_u03c3v_51_, lean_object* v_k_52_){
_start:
{
lean_object* v_res_53_; 
v_res_53_ = lp_TensorEngine_TensorEngine_Programs_ResNet_rSig(v_s0_50_, v_00_u03c3v_51_, v_k_52_);
lean_dec(v_k_52_);
lean_dec(v_00_u03c3v_51_);
lean_dec(v_s0_50_);
return v_res_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_rPhi(lean_object* v_act_54_, lean_object* v_dact_55_, lean_object* v_dl_56_, lean_object* v_c_57_, lean_object* v_00_u03b7u_58_, lean_object* v_00_u03b7W_59_, lean_object* v_00_u03b7v_60_, lean_object* v_L_61_, lean_object* v_T_62_, lean_object* v_k_63_, lean_object* v_m_64_, lean_object* v_u_65_){
_start:
{
lean_object* v___x_66_; 
v___x_66_ = lp_TensorEngine_TensorEngine_Programs_ResNet_dec(v_L_61_, v_T_62_, v_k_63_);
switch(lean_obj_tag(v___x_66_))
{
case 3:
{
lean_object* v_t_67_; lean_object* v_l_68_; lean_object* v___x_69_; lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___x_72_; 
v_t_67_ = lean_ctor_get(v___x_66_, 0);
lean_inc(v_t_67_);
v_l_68_ = lean_ctor_get(v___x_66_, 1);
lean_inc(v_l_68_);
lean_dec_ref_known(v___x_66_, 2);
lean_inc(v_k_63_);
v___x_69_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_69_, 0, v_k_63_);
lean_closure_set(v___x_69_, 1, v_u_65_);
v___x_70_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_70_, 0, v_k_63_);
lean_closure_set(v___x_70_, 1, v_m_64_);
lean_inc(v_act_54_);
v___x_71_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val(v_act_54_, v_dact_55_, v_dl_56_, v_c_57_, v_00_u03b7u_58_, v_00_u03b7W_59_, v_00_u03b7v_60_, v_L_61_, v_T_62_, v___x_69_, v___x_70_, v_t_67_, v_l_68_);
v___x_72_ = lean_apply_1(v_act_54_, v___x_71_);
return v___x_72_;
}
case 6:
{
lean_object* v_t_73_; lean_object* v_l_74_; lean_object* v___x_75_; lean_object* v___x_76_; lean_object* v___x_77_; lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___x_82_; lean_object* v___x_83_; 
v_t_73_ = lean_ctor_get(v___x_66_, 0);
lean_inc(v_t_73_);
v_l_74_ = lean_ctor_get(v___x_66_, 1);
lean_inc(v_l_74_);
lean_dec_ref_known(v___x_66_, 2);
lean_inc(v_k_63_);
v___x_75_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_75_, 0, v_k_63_);
lean_closure_set(v___x_75_, 1, v_u_65_);
v___x_76_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_76_, 0, v_k_63_);
lean_closure_set(v___x_76_, 1, v_m_64_);
v___x_77_ = lean_unsigned_to_nat(2u);
v___x_78_ = lean_nat_mul(v___x_77_, v_L_61_);
v___x_79_ = lean_nat_add(v___x_78_, v___x_77_);
lean_dec(v___x_78_);
v___x_80_ = lean_unsigned_to_nat(1u);
v___x_81_ = lean_nat_add(v_l_74_, v___x_80_);
lean_dec(v_l_74_);
v___x_82_ = lean_nat_sub(v___x_79_, v___x_81_);
lean_dec(v___x_81_);
lean_dec(v___x_79_);
v___x_83_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val(v_act_54_, v_dact_55_, v_dl_56_, v_c_57_, v_00_u03b7u_58_, v_00_u03b7W_59_, v_00_u03b7v_60_, v_L_61_, v_T_62_, v___x_75_, v___x_76_, v_t_73_, v___x_82_);
return v___x_83_;
}
default: 
{
lean_object* v___x_84_; 
lean_dec(v___x_66_);
lean_dec(v_u_65_);
lean_dec(v_m_64_);
lean_dec(v_k_63_);
lean_dec(v_T_62_);
lean_dec(v_L_61_);
lean_dec(v_00_u03b7v_60_);
lean_dec(v_00_u03b7W_59_);
lean_dec(v_00_u03b7u_58_);
lean_dec(v_c_57_);
lean_dec(v_dl_56_);
lean_dec(v_dact_55_);
lean_dec(v_act_54_);
v___x_84_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_84_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_rPsi(lean_object* v_act_85_, lean_object* v_dact_86_, lean_object* v_dl_87_, lean_object* v_c_88_, lean_object* v_00_u03b7u_89_, lean_object* v_00_u03b7W_90_, lean_object* v_00_u03b7v_91_, lean_object* v_L_92_, lean_object* v_T_93_, lean_object* v_k_94_, lean_object* v_m_95_, lean_object* v_u_96_){
_start:
{
lean_object* v___x_97_; 
v___x_97_ = lp_TensorEngine_TensorEngine_Programs_ResNet_dec(v_L_92_, v_T_93_, v_k_94_);
switch(lean_obj_tag(v___x_97_))
{
case 2:
{
lean_object* v_t_98_; lean_object* v_l_99_; lean_object* v_r_100_; uint8_t v___x_101_; 
v_t_98_ = lean_ctor_get(v___x_97_, 0);
lean_inc(v_t_98_);
v_l_99_ = lean_ctor_get(v___x_97_, 1);
lean_inc(v_l_99_);
v_r_100_ = lean_ctor_get(v___x_97_, 2);
lean_inc(v_r_100_);
lean_dec_ref_known(v___x_97_, 3);
v___x_101_ = lean_nat_dec_lt(v_r_100_, v_t_98_);
if (v___x_101_ == 0)
{
lean_object* v___x_102_; 
lean_dec(v_r_100_);
lean_dec(v_l_99_);
lean_dec(v_t_98_);
lean_dec(v_u_96_);
lean_dec(v_m_95_);
lean_dec(v_k_94_);
lean_dec(v_T_93_);
lean_dec(v_L_92_);
lean_dec(v_00_u03b7v_91_);
lean_dec(v_00_u03b7W_90_);
lean_dec(v_00_u03b7u_89_);
lean_dec(v_c_88_);
lean_dec(v_dl_87_);
lean_dec(v_dact_86_);
lean_dec(v_act_85_);
v___x_102_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_102_;
}
else
{
lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; lean_object* v___x_106_; lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___f_109_; 
lean_inc(v_k_94_);
v___x_103_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_103_, 0, v_k_94_);
lean_closure_set(v___x_103_, 1, v_u_96_);
v___x_104_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_104_, 0, v_k_94_);
lean_closure_set(v___x_104_, 1, v_m_95_);
lean_inc(v_l_99_);
lean_inc_ref(v___x_104_);
lean_inc_ref(v___x_103_);
lean_inc(v_T_93_);
lean_inc(v_L_92_);
lean_inc(v_00_u03b7v_91_);
lean_inc(v_00_u03b7W_90_);
lean_inc(v_00_u03b7u_89_);
lean_inc(v_c_88_);
lean_inc(v_dl_87_);
lean_inc(v_dact_86_);
lean_inc_n(v_act_85_, 3);
v___x_105_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val(v_act_85_, v_dact_86_, v_dl_87_, v_c_88_, v_00_u03b7u_89_, v_00_u03b7W_90_, v_00_u03b7v_91_, v_L_92_, v_T_93_, v___x_103_, v___x_104_, v_r_100_, v_l_99_);
v___x_106_ = lean_apply_1(v_act_85_, v___x_105_);
v___x_107_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val(v_act_85_, v_dact_86_, v_dl_87_, v_c_88_, v_00_u03b7u_89_, v_00_u03b7W_90_, v_00_u03b7v_91_, v_L_92_, v_T_93_, v___x_103_, v___x_104_, v_t_98_, v_l_99_);
v___x_108_ = lean_apply_1(v_act_85_, v___x_107_);
v___f_109_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_109_, 0, v___x_106_);
lean_closure_set(v___f_109_, 1, v___x_108_);
return v___f_109_;
}
}
case 4:
{
lean_object* v_t_110_; lean_object* v___x_111_; lean_object* v___x_112_; lean_object* v___x_113_; lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___x_116_; lean_object* v___f_117_; 
v_t_110_ = lean_ctor_get(v___x_97_, 0);
lean_inc_n(v_t_110_, 2);
lean_dec_ref_known(v___x_97_, 1);
lean_inc(v_k_94_);
v___x_111_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_111_, 0, v_k_94_);
lean_closure_set(v___x_111_, 1, v_u_96_);
v___x_112_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_112_, 0, v_k_94_);
lean_closure_set(v___x_112_, 1, v_m_95_);
v___x_113_ = lean_unsigned_to_nat(1u);
v___x_114_ = lean_nat_add(v_L_92_, v___x_113_);
lean_inc_ref(v___x_112_);
lean_inc_ref(v___x_111_);
lean_inc(v_T_93_);
lean_inc_n(v_L_92_, 2);
lean_inc(v_00_u03b7v_91_);
lean_inc(v_00_u03b7W_90_);
lean_inc(v_00_u03b7u_89_);
lean_inc(v_c_88_);
lean_inc(v_dl_87_);
lean_inc(v_dact_86_);
lean_inc(v_act_85_);
v___x_115_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val(v_act_85_, v_dact_86_, v_dl_87_, v_c_88_, v_00_u03b7u_89_, v_00_u03b7W_90_, v_00_u03b7v_91_, v_L_92_, v_T_93_, v___x_111_, v___x_112_, v_t_110_, v___x_114_);
v___x_116_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val(v_act_85_, v_dact_86_, v_dl_87_, v_c_88_, v_00_u03b7u_89_, v_00_u03b7W_90_, v_00_u03b7v_91_, v_L_92_, v_T_93_, v___x_111_, v___x_112_, v_t_110_, v_L_92_);
v___f_117_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_117_, 0, v___x_115_);
lean_closure_set(v___f_117_, 1, v___x_116_);
return v___f_117_;
}
case 5:
{
lean_object* v_t_118_; lean_object* v_l_119_; lean_object* v_r_120_; uint8_t v___x_121_; 
v_t_118_ = lean_ctor_get(v___x_97_, 0);
lean_inc(v_t_118_);
v_l_119_ = lean_ctor_get(v___x_97_, 1);
lean_inc(v_l_119_);
v_r_120_ = lean_ctor_get(v___x_97_, 2);
lean_inc(v_r_120_);
lean_dec_ref_known(v___x_97_, 3);
v___x_121_ = lean_nat_dec_lt(v_r_120_, v_t_118_);
if (v___x_121_ == 0)
{
lean_object* v___x_122_; 
lean_dec(v_r_120_);
lean_dec(v_l_119_);
lean_dec(v_t_118_);
lean_dec(v_u_96_);
lean_dec(v_m_95_);
lean_dec(v_k_94_);
lean_dec(v_T_93_);
lean_dec(v_L_92_);
lean_dec(v_00_u03b7v_91_);
lean_dec(v_00_u03b7W_90_);
lean_dec(v_00_u03b7u_89_);
lean_dec(v_c_88_);
lean_dec(v_dl_87_);
lean_dec(v_dact_86_);
lean_dec(v_act_85_);
v___x_122_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_122_;
}
else
{
lean_object* v___x_123_; lean_object* v___x_124_; lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; lean_object* v___x_128_; lean_object* v___x_129_; lean_object* v___x_130_; lean_object* v___x_131_; lean_object* v___x_132_; lean_object* v___f_133_; 
lean_inc(v_k_94_);
v___x_123_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_123_, 0, v_k_94_);
lean_closure_set(v___x_123_, 1, v_u_96_);
v___x_124_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_124_, 0, v_k_94_);
lean_closure_set(v___x_124_, 1, v_m_95_);
v___x_125_ = lean_unsigned_to_nat(2u);
v___x_126_ = lean_nat_mul(v___x_125_, v_L_92_);
v___x_127_ = lean_nat_add(v___x_126_, v___x_125_);
lean_dec(v___x_126_);
v___x_128_ = lean_unsigned_to_nat(1u);
v___x_129_ = lean_nat_add(v_l_119_, v___x_128_);
lean_dec(v_l_119_);
v___x_130_ = lean_nat_sub(v___x_127_, v___x_129_);
lean_dec(v___x_129_);
lean_dec(v___x_127_);
lean_inc(v___x_130_);
lean_inc_ref(v___x_124_);
lean_inc_ref(v___x_123_);
lean_inc(v_T_93_);
lean_inc(v_L_92_);
lean_inc(v_00_u03b7v_91_);
lean_inc(v_00_u03b7W_90_);
lean_inc(v_00_u03b7u_89_);
lean_inc(v_c_88_);
lean_inc(v_dl_87_);
lean_inc(v_dact_86_);
lean_inc(v_act_85_);
v___x_131_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val(v_act_85_, v_dact_86_, v_dl_87_, v_c_88_, v_00_u03b7u_89_, v_00_u03b7W_90_, v_00_u03b7v_91_, v_L_92_, v_T_93_, v___x_123_, v___x_124_, v_r_120_, v___x_130_);
v___x_132_ = lp_TensorEngine_TensorEngine_Programs_ResNet_val(v_act_85_, v_dact_86_, v_dl_87_, v_c_88_, v_00_u03b7u_89_, v_00_u03b7W_90_, v_00_u03b7v_91_, v_L_92_, v_T_93_, v___x_123_, v___x_124_, v_t_118_, v___x_130_);
v___f_133_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_133_, 0, v___x_131_);
lean_closure_set(v___f_133_, 1, v___x_132_);
return v___f_133_;
}
}
default: 
{
lean_object* v___x_134_; 
lean_dec(v___x_97_);
lean_dec(v_u_96_);
lean_dec(v_m_95_);
lean_dec(v_k_94_);
lean_dec(v_T_93_);
lean_dec(v_L_92_);
lean_dec(v_00_u03b7v_91_);
lean_dec(v_00_u03b7W_90_);
lean_dec(v_00_u03b7u_89_);
lean_dec(v_c_88_);
lean_dec(v_dl_87_);
lean_dec(v_dact_86_);
lean_dec(v_act_85_);
v___x_134_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_134_;
}
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Defs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Rows(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Prog(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Rows(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
