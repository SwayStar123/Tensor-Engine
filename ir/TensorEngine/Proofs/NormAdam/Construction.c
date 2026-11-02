// Lean compiler output
// Module: TensorEngine.Proofs.NormAdam.Construction
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.NormAdam.Run public import TensorEngine.Proofs.NormLimit.Scale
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
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Matrix_vecEmpty___boxed(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_mathlib_Matrix_vecCons___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* l_Fin_cases___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_muI(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_muI___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_fI(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_fI___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_oI(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_oI___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_bI(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_bI___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_tauI(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_tauI___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_K(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_K___boxed(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_NormAdamExec_instDecidableIsW(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_instDecidableIsW___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_aMat(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_aMat___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_NormAdamExec_aTr(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_aTr___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_sc(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_sc___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_dx(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_dx___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Construction_0__TensorEngine_Programs_NormAdamExec_hg_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Construction_0__TensorEngine_Programs_NormAdamExec_hg_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Construction_0__TensorEngine_Programs_NormAdamExec_hg_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Construction_0__TensorEngine_Programs_NormAdamExec_hg_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_h2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_h2___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_gV(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_gV___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Matrix_vecEmpty___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_muI(lean_object* v_t_1_){
_start:
{
lean_object* v___x_2_; lean_object* v___x_3_; lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_2_ = lean_unsigned_to_nat(2u);
v___x_3_ = lean_unsigned_to_nat(5u);
v___x_4_ = lean_nat_mul(v___x_3_, v_t_1_);
v___x_5_ = lean_nat_add(v___x_2_, v___x_4_);
lean_dec(v___x_4_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_muI___boxed(lean_object* v_t_6_){
_start:
{
lean_object* v_res_7_; 
v_res_7_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_muI(v_t_6_);
lean_dec(v_t_6_);
return v_res_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_fI(lean_object* v_t_8_){
_start:
{
lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___x_12_; 
v___x_9_ = lean_unsigned_to_nat(3u);
v___x_10_ = lean_unsigned_to_nat(5u);
v___x_11_ = lean_nat_mul(v___x_10_, v_t_8_);
v___x_12_ = lean_nat_add(v___x_9_, v___x_11_);
lean_dec(v___x_11_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_fI___boxed(lean_object* v_t_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_fI(v_t_13_);
lean_dec(v_t_13_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_oI(lean_object* v_t_15_){
_start:
{
lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; 
v___x_16_ = lean_unsigned_to_nat(4u);
v___x_17_ = lean_unsigned_to_nat(5u);
v___x_18_ = lean_nat_mul(v___x_17_, v_t_15_);
v___x_19_ = lean_nat_add(v___x_16_, v___x_18_);
lean_dec(v___x_18_);
return v___x_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_oI___boxed(lean_object* v_t_20_){
_start:
{
lean_object* v_res_21_; 
v_res_21_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_oI(v_t_20_);
lean_dec(v_t_20_);
return v_res_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_bI(lean_object* v_t_22_){
_start:
{
lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; 
v___x_23_ = lean_unsigned_to_nat(5u);
v___x_24_ = lean_nat_mul(v___x_23_, v_t_22_);
v___x_25_ = lean_nat_add(v___x_23_, v___x_24_);
lean_dec(v___x_24_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_bI___boxed(lean_object* v_t_26_){
_start:
{
lean_object* v_res_27_; 
v_res_27_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_bI(v_t_26_);
lean_dec(v_t_26_);
return v_res_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_tauI(lean_object* v_t_28_){
_start:
{
lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___x_32_; 
v___x_29_ = lean_unsigned_to_nat(6u);
v___x_30_ = lean_unsigned_to_nat(5u);
v___x_31_ = lean_nat_mul(v___x_30_, v_t_28_);
v___x_32_ = lean_nat_add(v___x_29_, v___x_31_);
lean_dec(v___x_31_);
return v___x_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_tauI___boxed(lean_object* v_t_33_){
_start:
{
lean_object* v_res_34_; 
v_res_34_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_tauI(v_t_33_);
lean_dec(v_t_33_);
return v_res_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_K(lean_object* v_T_35_){
_start:
{
lean_object* v___x_36_; lean_object* v___x_37_; lean_object* v___x_38_; 
v___x_36_ = lean_unsigned_to_nat(5u);
v___x_37_ = lean_nat_mul(v___x_36_, v_T_35_);
v___x_38_ = lean_nat_add(v___x_37_, v___x_36_);
lean_dec(v___x_37_);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_K___boxed(lean_object* v_T_39_){
_start:
{
lean_object* v_res_40_; 
v_res_40_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_K(v_T_39_);
lean_dec(v_T_39_);
return v_res_40_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_NormAdamExec_instDecidableIsW(lean_object* v_k_41_){
_start:
{
lean_object* v___x_42_; uint8_t v___x_43_; 
v___x_42_ = lean_unsigned_to_nat(2u);
v___x_43_ = lean_nat_dec_le(v___x_42_, v_k_41_);
if (v___x_43_ == 0)
{
return v___x_43_;
}
else
{
lean_object* v___x_44_; lean_object* v___x_45_; lean_object* v___x_46_; lean_object* v___x_47_; uint8_t v___x_48_; 
v___x_44_ = lean_nat_sub(v_k_41_, v___x_42_);
v___x_45_ = lean_unsigned_to_nat(5u);
v___x_46_ = lean_nat_mod(v___x_44_, v___x_45_);
lean_dec(v___x_44_);
v___x_47_ = lean_unsigned_to_nat(1u);
v___x_48_ = lean_nat_dec_eq(v___x_46_, v___x_47_);
if (v___x_48_ == 0)
{
lean_object* v___x_49_; uint8_t v___x_50_; 
v___x_49_ = lean_unsigned_to_nat(3u);
v___x_50_ = lean_nat_dec_eq(v___x_46_, v___x_49_);
lean_dec(v___x_46_);
return v___x_50_;
}
else
{
lean_dec(v___x_46_);
return v___x_48_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_instDecidableIsW___boxed(lean_object* v_k_51_){
_start:
{
uint8_t v_res_52_; lean_object* v_r_53_; 
v_res_52_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_instDecidableIsW(v_k_51_);
lean_dec(v_k_51_);
v_r_53_ = lean_box(v_res_52_);
return v_r_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_aMat(lean_object* v_T_54_, lean_object* v_k_55_){
_start:
{
uint8_t v___x_56_; 
v___x_56_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_instDecidableIsW(v_k_55_);
if (v___x_56_ == 0)
{
lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; uint8_t v___x_60_; 
v___x_57_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_K(v_T_54_);
v___x_58_ = lean_unsigned_to_nat(1u);
v___x_59_ = lean_nat_add(v_k_55_, v___x_58_);
v___x_60_ = lean_nat_dec_le(v___x_59_, v___x_57_);
if (v___x_60_ == 0)
{
lean_dec(v___x_59_);
return v___x_57_;
}
else
{
lean_dec(v___x_57_);
return v___x_59_;
}
}
else
{
lean_object* v___x_61_; lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___x_65_; 
v___x_61_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_K(v_T_54_);
v___x_62_ = lean_unsigned_to_nat(1u);
v___x_63_ = lean_nat_add(v___x_61_, v___x_62_);
lean_dec(v___x_61_);
v___x_64_ = lean_unsigned_to_nat(0u);
v___x_65_ = lean_nat_mod(v___x_64_, v___x_63_);
lean_dec(v___x_63_);
return v___x_65_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_aMat___boxed(lean_object* v_T_66_, lean_object* v_k_67_){
_start:
{
lean_object* v_res_68_; 
v_res_68_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_aMat(v_T_66_, v_k_67_);
lean_dec(v_k_67_);
lean_dec(v_T_66_);
return v_res_68_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_NormAdamExec_aTr(lean_object* v_k_69_){
_start:
{
lean_object* v___x_70_; uint8_t v___x_71_; 
v___x_70_ = lean_unsigned_to_nat(2u);
v___x_71_ = lean_nat_dec_le(v___x_70_, v_k_69_);
if (v___x_71_ == 0)
{
return v___x_71_;
}
else
{
lean_object* v___x_72_; lean_object* v___x_73_; lean_object* v___x_74_; lean_object* v___x_75_; uint8_t v___x_76_; 
v___x_72_ = lean_nat_sub(v_k_69_, v___x_70_);
v___x_73_ = lean_unsigned_to_nat(5u);
v___x_74_ = lean_nat_mod(v___x_72_, v___x_73_);
lean_dec(v___x_72_);
v___x_75_ = lean_unsigned_to_nat(3u);
v___x_76_ = lean_nat_dec_eq(v___x_74_, v___x_75_);
lean_dec(v___x_74_);
return v___x_76_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_aTr___boxed(lean_object* v_k_77_){
_start:
{
uint8_t v_res_78_; lean_object* v_r_79_; 
v_res_78_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_aTr(v_k_77_);
lean_dec(v_k_77_);
v_r_79_ = lean_box(v_res_78_);
return v_r_79_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_sc(lean_object* v_c_80_, lean_object* v_z_81_, lean_object* v_t_82_){
_start:
{
lean_object* v_scale_83_; lean_object* v___x_84_; lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; 
v_scale_83_ = lean_ctor_get(v_c_80_, 1);
lean_inc(v_scale_83_);
lean_dec_ref(v_c_80_);
v___x_84_ = lean_unsigned_to_nat(5u);
v___x_85_ = lean_nat_mul(v___x_84_, v_t_82_);
v___x_86_ = lean_apply_1(v_z_81_, v___x_85_);
v___x_87_ = lean_apply_1(v_scale_83_, v___x_86_);
return v___x_87_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_sc___boxed(lean_object* v_c_88_, lean_object* v_z_89_, lean_object* v_t_90_){
_start:
{
lean_object* v_res_91_; 
v_res_91_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_sc(v_c_88_, v_z_89_, v_t_90_);
lean_dec(v_t_90_);
return v_res_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_dx(lean_object* v_c_92_, lean_object* v_u_93_, lean_object* v_z_94_, lean_object* v_t_95_){
_start:
{
lean_object* v_toCfg_96_; lean_object* v_00_u03b7_97_; lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___f_105_; lean_object* v___f_106_; lean_object* v___f_107_; 
v_toCfg_96_ = lean_ctor_get(v_c_92_, 0);
lean_inc_ref(v_toCfg_96_);
lean_dec_ref(v_c_92_);
v_00_u03b7_97_ = lean_ctor_get(v_toCfg_96_, 3);
lean_inc(v_00_u03b7_97_);
lean_dec_ref(v_toCfg_96_);
v___x_98_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_bI(v_t_95_);
v___x_99_ = lean_apply_1(v_u_93_, v___x_98_);
v___x_100_ = lean_unsigned_to_nat(5u);
v___x_101_ = lean_nat_mul(v___x_100_, v_t_95_);
v___x_102_ = lean_unsigned_to_nat(3u);
v___x_103_ = lean_nat_add(v___x_101_, v___x_102_);
lean_dec(v___x_101_);
v___x_104_ = lean_apply_1(v_z_94_, v___x_103_);
v___f_105_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_105_, 0, v_00_u03b7_97_);
lean_closure_set(v___f_105_, 1, v___x_104_);
v___f_106_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_106_, 0, v___f_105_);
v___f_107_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_107_, 0, v___x_99_);
lean_closure_set(v___f_107_, 1, v___f_106_);
return v___f_107_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_dx___boxed(lean_object* v_c_108_, lean_object* v_u_109_, lean_object* v_z_110_, lean_object* v_t_111_){
_start:
{
lean_object* v_res_112_; 
v_res_112_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_dx(v_c_108_, v_u_109_, v_z_110_, v_t_111_);
lean_dec(v_t_111_);
return v_res_112_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Construction_0__TensorEngine_Programs_NormAdamExec_hg_match__1_splitter___redArg(lean_object* v_x_113_, lean_object* v_h__1_114_, lean_object* v_h__2_115_){
_start:
{
lean_object* v_zero_116_; uint8_t v_isZero_117_; 
v_zero_116_ = lean_unsigned_to_nat(0u);
v_isZero_117_ = lean_nat_dec_eq(v_x_113_, v_zero_116_);
if (v_isZero_117_ == 1)
{
lean_object* v___x_118_; lean_object* v___x_119_; 
lean_dec(v_h__2_115_);
v___x_118_ = lean_box(0);
v___x_119_ = lean_apply_1(v_h__1_114_, v___x_118_);
return v___x_119_;
}
else
{
lean_object* v_one_120_; lean_object* v_n_121_; lean_object* v___x_122_; 
lean_dec(v_h__1_114_);
v_one_120_ = lean_unsigned_to_nat(1u);
v_n_121_ = lean_nat_sub(v_x_113_, v_one_120_);
v___x_122_ = lean_apply_1(v_h__2_115_, v_n_121_);
return v___x_122_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Construction_0__TensorEngine_Programs_NormAdamExec_hg_match__1_splitter___redArg___boxed(lean_object* v_x_123_, lean_object* v_h__1_124_, lean_object* v_h__2_125_){
_start:
{
lean_object* v_res_126_; 
v_res_126_ = lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Construction_0__TensorEngine_Programs_NormAdamExec_hg_match__1_splitter___redArg(v_x_123_, v_h__1_124_, v_h__2_125_);
lean_dec(v_x_123_);
return v_res_126_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Construction_0__TensorEngine_Programs_NormAdamExec_hg_match__1_splitter(lean_object* v_motive_127_, lean_object* v_x_128_, lean_object* v_h__1_129_, lean_object* v_h__2_130_){
_start:
{
lean_object* v_zero_131_; uint8_t v_isZero_132_; 
v_zero_131_ = lean_unsigned_to_nat(0u);
v_isZero_132_ = lean_nat_dec_eq(v_x_128_, v_zero_131_);
if (v_isZero_132_ == 1)
{
lean_object* v___x_133_; lean_object* v___x_134_; 
lean_dec(v_h__2_130_);
v___x_133_ = lean_box(0);
v___x_134_ = lean_apply_1(v_h__1_129_, v___x_133_);
return v___x_134_;
}
else
{
lean_object* v_one_135_; lean_object* v_n_136_; lean_object* v___x_137_; 
lean_dec(v_h__1_129_);
v_one_135_ = lean_unsigned_to_nat(1u);
v_n_136_ = lean_nat_sub(v_x_128_, v_one_135_);
v___x_137_ = lean_apply_1(v_h__2_130_, v_n_136_);
return v___x_137_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Construction_0__TensorEngine_Programs_NormAdamExec_hg_match__1_splitter___boxed(lean_object* v_motive_138_, lean_object* v_x_139_, lean_object* v_h__1_140_, lean_object* v_h__2_141_){
_start:
{
lean_object* v_res_142_; 
v_res_142_ = lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Construction_0__TensorEngine_Programs_NormAdamExec_hg_match__1_splitter(v_motive_138_, v_x_139_, v_h__1_140_, v_h__2_141_);
lean_dec(v_x_139_);
return v_res_142_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_h2(lean_object* v_c_143_, lean_object* v_u_144_, lean_object* v_z_145_, lean_object* v_t_146_){
_start:
{
lean_object* v_toCfg_147_; lean_object* v_00_u03b7_148_; lean_object* v___x_149_; lean_object* v___x_150_; lean_object* v___x_151_; lean_object* v___x_152_; lean_object* v___x_153_; lean_object* v___x_154_; lean_object* v___x_155_; lean_object* v___f_156_; lean_object* v___f_157_; lean_object* v___f_158_; 
v_toCfg_147_ = lean_ctor_get(v_c_143_, 0);
lean_inc_ref(v_toCfg_147_);
lean_dec_ref(v_c_143_);
v_00_u03b7_148_ = lean_ctor_get(v_toCfg_147_, 3);
lean_inc(v_00_u03b7_148_);
lean_dec_ref(v_toCfg_147_);
v___x_149_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_fI(v_t_146_);
v___x_150_ = lean_apply_1(v_u_144_, v___x_149_);
v___x_151_ = lean_unsigned_to_nat(5u);
v___x_152_ = lean_nat_mul(v___x_151_, v_t_146_);
v___x_153_ = lean_unsigned_to_nat(1u);
v___x_154_ = lean_nat_add(v___x_152_, v___x_153_);
lean_dec(v___x_152_);
v___x_155_ = lean_apply_1(v_z_145_, v___x_154_);
v___f_156_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_156_, 0, v_00_u03b7_148_);
lean_closure_set(v___f_156_, 1, v___x_155_);
v___f_157_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_157_, 0, v___f_156_);
v___f_158_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_158_, 0, v___x_150_);
lean_closure_set(v___f_158_, 1, v___f_157_);
return v___f_158_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_h2___boxed(lean_object* v_c_159_, lean_object* v_u_160_, lean_object* v_z_161_, lean_object* v_t_162_){
_start:
{
lean_object* v_res_163_; 
v_res_163_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_h2(v_c_159_, v_u_160_, v_z_161_, v_t_162_);
lean_dec(v_t_162_);
return v_res_163_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_gV(lean_object* v_c_164_, lean_object* v_u_165_, lean_object* v_z_166_, lean_object* v_r_167_){
_start:
{
lean_object* v_toCfg_168_; lean_object* v_act_169_; lean_object* v_dl_170_; lean_object* v___x_171_; lean_object* v___x_172_; lean_object* v___x_173_; lean_object* v___x_174_; lean_object* v___x_175_; lean_object* v___x_176_; lean_object* v___x_177_; lean_object* v___x_178_; lean_object* v___f_179_; 
v_toCfg_168_ = lean_ctor_get(v_c_164_, 0);
v_act_169_ = lean_ctor_get(v_toCfg_168_, 0);
lean_inc(v_act_169_);
v_dl_170_ = lean_ctor_get(v_toCfg_168_, 2);
v___x_171_ = lean_unsigned_to_nat(5u);
v___x_172_ = lean_nat_mul(v___x_171_, v_r_167_);
v___x_173_ = lean_unsigned_to_nat(2u);
v___x_174_ = lean_nat_add(v___x_172_, v___x_173_);
lean_dec(v___x_172_);
lean_inc(v_z_166_);
v___x_175_ = lean_apply_1(v_z_166_, v___x_174_);
lean_inc(v_dl_170_);
v___x_176_ = lean_apply_1(v_dl_170_, v___x_175_);
v___x_177_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_h2(v_c_164_, v_u_165_, v_z_166_, v_r_167_);
v___x_178_ = lean_apply_1(v_act_169_, v___x_177_);
v___f_179_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_179_, 0, v___x_176_);
lean_closure_set(v___f_179_, 1, v___x_178_);
return v___f_179_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_gV___boxed(lean_object* v_c_180_, lean_object* v_u_181_, lean_object* v_z_182_, lean_object* v_r_183_){
_start:
{
lean_object* v_res_184_; 
v_res_184_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_gV(v_c_180_, v_u_181_, v_z_182_, v_r_183_);
lean_dec(v_r_183_);
return v_res_184_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__1(void){
_start:
{
lean_object* v___x_186_; lean_object* v___x_187_; lean_object* v___x_188_; lean_object* v___x_189_; 
v___x_186_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__0));
v___x_187_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_188_ = lean_unsigned_to_nat(0u);
v___x_189_ = lean_alloc_closure((void*)(lp_mathlib_Matrix_vecCons___boxed), 5, 4);
lean_closure_set(v___x_189_, 0, lean_box(0));
lean_closure_set(v___x_189_, 1, v___x_188_);
lean_closure_set(v___x_189_, 2, v___x_187_);
lean_closure_set(v___x_189_, 3, v___x_186_);
return v___x_189_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0(lean_object* v_a_190_){
_start:
{
lean_object* v___x_191_; lean_object* v___x_192_; lean_object* v___x_193_; 
v___x_191_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_192_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__1, &lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__1);
v___x_193_ = l_Fin_cases___redArg(v___x_191_, v___x_192_, v_a_190_);
return v___x_193_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___boxed(lean_object* v_a_194_){
_start:
{
lean_object* v_res_195_; 
v_res_195_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0(v_a_194_);
lean_dec(v_a_194_);
return v_res_195_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Run(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormLimit_Scale(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Construction(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Run(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NormLimit_Scale(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
