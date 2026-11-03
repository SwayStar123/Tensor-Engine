// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Adam.Defs
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.General.X.MlpDefs public import TensorEngine.Proofs.Programs.Training.Defs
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
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Matrix_vecEmpty___boxed(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_mathlib_Matrix_vecCons___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Fin_cases___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_ema___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_ema___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_ema(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_fI(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_fI___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_oI(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_oI___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_bI(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_bI___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_K(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_K___boxed(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AdamMlp_instDecidableIsW(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_instDecidableIsW___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_aMat(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_aMat___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AdamMlp_aTr(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_aTr___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_d1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_d1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Defs_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Defs_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Defs_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Defs_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_h2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_h2___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_gV(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_gV___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AdamMlp_x0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Matrix_vecEmpty___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_x0___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AdamMlp_x0___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_AdamMlp_x0___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_x0___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_x0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_x0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_ema___lam__0(lean_object* v_00_u03b2_1_, lean_object* v_t_2_, lean_object* v_g_3_, lean_object* v_r_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___f_6_; lean_object* v___f_7_; lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___f_12_; lean_object* v___x_13_; lean_object* v___f_14_; 
v___x_5_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_inc(v_00_u03b2_1_);
v___f_6_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_6_, 0, v_00_u03b2_1_);
v___f_7_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_7_, 0, v___x_5_);
lean_closure_set(v___f_7_, 1, v___f_6_);
v___x_8_ = lean_unsigned_to_nat(1u);
v___x_9_ = lean_nat_sub(v_t_2_, v___x_8_);
v___x_10_ = lean_nat_sub(v___x_9_, v_r_4_);
lean_dec(v___x_9_);
v___x_11_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_10_, v_00_u03b2_1_);
lean_dec(v___x_10_);
v___f_12_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_12_, 0, v___f_7_);
lean_closure_set(v___f_12_, 1, v___x_11_);
v___x_13_ = lean_apply_1(v_g_3_, v_r_4_);
v___f_14_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_14_, 0, v___f_12_);
lean_closure_set(v___f_14_, 1, v___x_13_);
return v___f_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_ema___lam__0___boxed(lean_object* v_00_u03b2_15_, lean_object* v_t_16_, lean_object* v_g_17_, lean_object* v_r_18_){
_start:
{
lean_object* v_res_19_; 
v_res_19_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_ema___lam__0(v_00_u03b2_15_, v_t_16_, v_g_17_, v_r_18_);
lean_dec(v_t_16_);
return v_res_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_ema(lean_object* v_00_u03b2_20_, lean_object* v_t_21_, lean_object* v_g_22_){
_start:
{
lean_object* v___f_23_; lean_object* v___x_24_; lean_object* v___x_25_; 
lean_inc(v_t_21_);
v___f_23_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_ema___lam__0___boxed), 4, 3);
lean_closure_set(v___f_23_, 0, v_00_u03b2_20_);
lean_closure_set(v___f_23_, 1, v_t_21_);
lean_closure_set(v___f_23_, 2, v_g_22_);
v___x_24_ = l_List_finRange(v_t_21_);
v___x_25_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_24_, v___f_23_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_fI(lean_object* v_t_26_){
_start:
{
lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; 
v___x_27_ = lean_unsigned_to_nat(2u);
v___x_28_ = lean_unsigned_to_nat(3u);
v___x_29_ = lean_nat_mul(v___x_28_, v_t_26_);
v___x_30_ = lean_nat_add(v___x_27_, v___x_29_);
lean_dec(v___x_29_);
return v___x_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_fI___boxed(lean_object* v_t_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_fI(v_t_31_);
lean_dec(v_t_31_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_oI(lean_object* v_t_33_){
_start:
{
lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_34_ = lean_unsigned_to_nat(3u);
v___x_35_ = lean_nat_mul(v___x_34_, v_t_33_);
v___x_36_ = lean_nat_add(v___x_34_, v___x_35_);
lean_dec(v___x_35_);
return v___x_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_oI___boxed(lean_object* v_t_37_){
_start:
{
lean_object* v_res_38_; 
v_res_38_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_oI(v_t_37_);
lean_dec(v_t_37_);
return v_res_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_bI(lean_object* v_t_39_){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___x_43_; 
v___x_40_ = lean_unsigned_to_nat(4u);
v___x_41_ = lean_unsigned_to_nat(3u);
v___x_42_ = lean_nat_mul(v___x_41_, v_t_39_);
v___x_43_ = lean_nat_add(v___x_40_, v___x_42_);
lean_dec(v___x_42_);
return v___x_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_bI___boxed(lean_object* v_t_44_){
_start:
{
lean_object* v_res_45_; 
v_res_45_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_bI(v_t_44_);
lean_dec(v_t_44_);
return v_res_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_K(lean_object* v_T_46_){
_start:
{
lean_object* v___x_47_; lean_object* v___x_48_; lean_object* v___x_49_; lean_object* v___x_50_; 
v___x_47_ = lean_unsigned_to_nat(3u);
v___x_48_ = lean_nat_mul(v___x_47_, v_T_46_);
v___x_49_ = lean_unsigned_to_nat(4u);
v___x_50_ = lean_nat_add(v___x_48_, v___x_49_);
lean_dec(v___x_48_);
return v___x_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_K___boxed(lean_object* v_T_51_){
_start:
{
lean_object* v_res_52_; 
v_res_52_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_K(v_T_51_);
lean_dec(v_T_51_);
return v_res_52_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AdamMlp_instDecidableIsW(lean_object* v_k_53_){
_start:
{
lean_object* v___x_54_; uint8_t v___x_55_; 
v___x_54_ = lean_unsigned_to_nat(2u);
v___x_55_ = lean_nat_dec_le(v___x_54_, v_k_53_);
if (v___x_55_ == 0)
{
return v___x_55_;
}
else
{
lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; uint8_t v___x_60_; 
v___x_56_ = lean_nat_sub(v_k_53_, v___x_54_);
v___x_57_ = lean_unsigned_to_nat(3u);
v___x_58_ = lean_nat_mod(v___x_56_, v___x_57_);
lean_dec(v___x_56_);
v___x_59_ = lean_unsigned_to_nat(1u);
v___x_60_ = lean_nat_dec_eq(v___x_58_, v___x_59_);
lean_dec(v___x_58_);
if (v___x_60_ == 0)
{
return v___x_55_;
}
else
{
uint8_t v___x_61_; 
v___x_61_ = 0;
return v___x_61_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_instDecidableIsW___boxed(lean_object* v_k_62_){
_start:
{
uint8_t v_res_63_; lean_object* v_r_64_; 
v_res_63_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_instDecidableIsW(v_k_62_);
lean_dec(v_k_62_);
v_r_64_ = lean_box(v_res_63_);
return v_r_64_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_aMat(lean_object* v_T_65_, lean_object* v_k_66_){
_start:
{
uint8_t v___x_67_; 
v___x_67_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_instDecidableIsW(v_k_66_);
if (v___x_67_ == 0)
{
lean_object* v___x_68_; lean_object* v___x_69_; lean_object* v___x_70_; uint8_t v___x_71_; 
v___x_68_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_K(v_T_65_);
v___x_69_ = lean_unsigned_to_nat(1u);
v___x_70_ = lean_nat_add(v_k_66_, v___x_69_);
v___x_71_ = lean_nat_dec_le(v___x_70_, v___x_68_);
if (v___x_71_ == 0)
{
lean_dec(v___x_70_);
return v___x_68_;
}
else
{
lean_dec(v___x_68_);
return v___x_70_;
}
}
else
{
lean_object* v___x_72_; lean_object* v___x_73_; lean_object* v___x_74_; lean_object* v___x_75_; lean_object* v___x_76_; 
v___x_72_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_K(v_T_65_);
v___x_73_ = lean_unsigned_to_nat(1u);
v___x_74_ = lean_nat_add(v___x_72_, v___x_73_);
lean_dec(v___x_72_);
v___x_75_ = lean_unsigned_to_nat(0u);
v___x_76_ = lean_nat_mod(v___x_75_, v___x_74_);
lean_dec(v___x_74_);
return v___x_76_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_aMat___boxed(lean_object* v_T_77_, lean_object* v_k_78_){
_start:
{
lean_object* v_res_79_; 
v_res_79_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_aMat(v_T_77_, v_k_78_);
lean_dec(v_k_78_);
lean_dec(v_T_77_);
return v_res_79_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AdamMlp_aTr(lean_object* v_k_80_){
_start:
{
lean_object* v___x_81_; uint8_t v___x_82_; 
v___x_81_ = lean_unsigned_to_nat(2u);
v___x_82_ = lean_nat_dec_le(v___x_81_, v_k_80_);
if (v___x_82_ == 0)
{
return v___x_82_;
}
else
{
lean_object* v___x_83_; lean_object* v___x_84_; lean_object* v___x_85_; uint8_t v___x_86_; 
v___x_83_ = lean_nat_sub(v_k_80_, v___x_81_);
v___x_84_ = lean_unsigned_to_nat(3u);
v___x_85_ = lean_nat_mod(v___x_83_, v___x_84_);
lean_dec(v___x_83_);
v___x_86_ = lean_nat_dec_eq(v___x_85_, v___x_81_);
lean_dec(v___x_85_);
return v___x_86_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_aTr___boxed(lean_object* v_k_87_){
_start:
{
uint8_t v_res_88_; lean_object* v_r_89_; 
v_res_88_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_aTr(v_k_87_);
lean_dec(v_k_87_);
v_r_89_ = lean_box(v_res_88_);
return v_r_89_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_d1(lean_object* v_c_90_, lean_object* v_u_91_, lean_object* v_z_92_, lean_object* v_s_93_){
_start:
{
lean_object* v_00_u03b7_94_; lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___f_102_; lean_object* v___f_103_; lean_object* v___f_104_; 
v_00_u03b7_94_ = lean_ctor_get(v_c_90_, 3);
lean_inc(v_00_u03b7_94_);
lean_dec_ref(v_c_90_);
v___x_95_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_bI(v_s_93_);
v___x_96_ = lean_apply_1(v_u_91_, v___x_95_);
v___x_97_ = lean_unsigned_to_nat(3u);
v___x_98_ = lean_nat_mul(v___x_97_, v_s_93_);
v___x_99_ = lean_unsigned_to_nat(2u);
v___x_100_ = lean_nat_add(v___x_98_, v___x_99_);
lean_dec(v___x_98_);
v___x_101_ = lean_apply_1(v_z_92_, v___x_100_);
v___f_102_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_102_, 0, v_00_u03b7_94_);
lean_closure_set(v___f_102_, 1, v___x_101_);
v___f_103_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_103_, 0, v___f_102_);
v___f_104_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_104_, 0, v___x_96_);
lean_closure_set(v___f_104_, 1, v___f_103_);
return v___f_104_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_d1___boxed(lean_object* v_c_105_, lean_object* v_u_106_, lean_object* v_z_107_, lean_object* v_s_108_){
_start:
{
lean_object* v_res_109_; 
v_res_109_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_d1(v_c_105_, v_u_106_, v_z_107_, v_s_108_);
lean_dec(v_s_108_);
return v_res_109_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Defs_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter___redArg(lean_object* v_x_110_, lean_object* v_h__1_111_, lean_object* v_h__2_112_){
_start:
{
lean_object* v_zero_113_; uint8_t v_isZero_114_; 
v_zero_113_ = lean_unsigned_to_nat(0u);
v_isZero_114_ = lean_nat_dec_eq(v_x_110_, v_zero_113_);
if (v_isZero_114_ == 1)
{
lean_object* v___x_115_; lean_object* v___x_116_; 
lean_dec(v_h__2_112_);
v___x_115_ = lean_box(0);
v___x_116_ = lean_apply_1(v_h__1_111_, v___x_115_);
return v___x_116_;
}
else
{
lean_object* v_one_117_; lean_object* v_n_118_; lean_object* v___x_119_; 
lean_dec(v_h__1_111_);
v_one_117_ = lean_unsigned_to_nat(1u);
v_n_118_ = lean_nat_sub(v_x_110_, v_one_117_);
v___x_119_ = lean_apply_1(v_h__2_112_, v_n_118_);
return v___x_119_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Defs_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter___redArg___boxed(lean_object* v_x_120_, lean_object* v_h__1_121_, lean_object* v_h__2_122_){
_start:
{
lean_object* v_res_123_; 
v_res_123_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Defs_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter___redArg(v_x_120_, v_h__1_121_, v_h__2_122_);
lean_dec(v_x_120_);
return v_res_123_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Defs_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter(lean_object* v_motive_124_, lean_object* v_x_125_, lean_object* v_h__1_126_, lean_object* v_h__2_127_){
_start:
{
lean_object* v_zero_128_; uint8_t v_isZero_129_; 
v_zero_128_ = lean_unsigned_to_nat(0u);
v_isZero_129_ = lean_nat_dec_eq(v_x_125_, v_zero_128_);
if (v_isZero_129_ == 1)
{
lean_object* v___x_130_; lean_object* v___x_131_; 
lean_dec(v_h__2_127_);
v___x_130_ = lean_box(0);
v___x_131_ = lean_apply_1(v_h__1_126_, v___x_130_);
return v___x_131_;
}
else
{
lean_object* v_one_132_; lean_object* v_n_133_; lean_object* v___x_134_; 
lean_dec(v_h__1_126_);
v_one_132_ = lean_unsigned_to_nat(1u);
v_n_133_ = lean_nat_sub(v_x_125_, v_one_132_);
v___x_134_ = lean_apply_1(v_h__2_127_, v_n_133_);
return v___x_134_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Defs_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter___boxed(lean_object* v_motive_135_, lean_object* v_x_136_, lean_object* v_h__1_137_, lean_object* v_h__2_138_){
_start:
{
lean_object* v_res_139_; 
v_res_139_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Defs_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter(v_motive_135_, v_x_136_, v_h__1_137_, v_h__2_138_);
lean_dec(v_x_136_);
return v_res_139_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_h2(lean_object* v_c_140_, lean_object* v_u_141_, lean_object* v_z_142_, lean_object* v_t_143_){
_start:
{
lean_object* v_00_u03b7_144_; lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v___x_147_; lean_object* v___x_148_; lean_object* v___x_149_; lean_object* v___f_150_; lean_object* v___f_151_; lean_object* v___f_152_; 
v_00_u03b7_144_ = lean_ctor_get(v_c_140_, 3);
lean_inc(v_00_u03b7_144_);
lean_dec_ref(v_c_140_);
v___x_145_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_fI(v_t_143_);
v___x_146_ = lean_apply_1(v_u_141_, v___x_145_);
v___x_147_ = lean_unsigned_to_nat(3u);
v___x_148_ = lean_nat_mul(v___x_147_, v_t_143_);
v___x_149_ = lean_apply_1(v_z_142_, v___x_148_);
v___f_150_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_150_, 0, v_00_u03b7_144_);
lean_closure_set(v___f_150_, 1, v___x_149_);
v___f_151_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_151_, 0, v___f_150_);
v___f_152_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_152_, 0, v___x_146_);
lean_closure_set(v___f_152_, 1, v___f_151_);
return v___f_152_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_h2___boxed(lean_object* v_c_153_, lean_object* v_u_154_, lean_object* v_z_155_, lean_object* v_t_156_){
_start:
{
lean_object* v_res_157_; 
v_res_157_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_h2(v_c_153_, v_u_154_, v_z_155_, v_t_156_);
lean_dec(v_t_156_);
return v_res_157_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_gV(lean_object* v_c_158_, lean_object* v_u_159_, lean_object* v_z_160_, lean_object* v_r_161_){
_start:
{
lean_object* v_act_162_; lean_object* v_dl_163_; lean_object* v___x_164_; lean_object* v___x_165_; lean_object* v___x_166_; lean_object* v___x_167_; lean_object* v___x_168_; lean_object* v___x_169_; lean_object* v___x_170_; lean_object* v___x_171_; lean_object* v___f_172_; 
v_act_162_ = lean_ctor_get(v_c_158_, 0);
lean_inc(v_act_162_);
v_dl_163_ = lean_ctor_get(v_c_158_, 2);
v___x_164_ = lean_unsigned_to_nat(3u);
v___x_165_ = lean_nat_mul(v___x_164_, v_r_161_);
v___x_166_ = lean_unsigned_to_nat(1u);
v___x_167_ = lean_nat_add(v___x_165_, v___x_166_);
lean_dec(v___x_165_);
lean_inc(v_z_160_);
v___x_168_ = lean_apply_1(v_z_160_, v___x_167_);
lean_inc(v_dl_163_);
v___x_169_ = lean_apply_1(v_dl_163_, v___x_168_);
v___x_170_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_h2(v_c_158_, v_u_159_, v_z_160_, v_r_161_);
v___x_171_ = lean_apply_1(v_act_162_, v___x_170_);
v___f_172_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_172_, 0, v___x_169_);
lean_closure_set(v___f_172_, 1, v___x_171_);
return v___f_172_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_gV___boxed(lean_object* v_c_173_, lean_object* v_u_174_, lean_object* v_z_175_, lean_object* v_r_176_){
_start:
{
lean_object* v_res_177_; 
v_res_177_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_gV(v_c_173_, v_u_174_, v_z_175_, v_r_176_);
lean_dec(v_r_176_);
return v_res_177_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_AdamMlp_x0___closed__1(void){
_start:
{
lean_object* v___x_179_; lean_object* v___x_180_; lean_object* v___x_181_; lean_object* v___x_182_; 
v___x_179_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_x0___closed__0));
v___x_180_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_181_ = lean_unsigned_to_nat(0u);
v___x_182_ = lean_alloc_closure((void*)(lp_mathlib_Matrix_vecCons___boxed), 5, 4);
lean_closure_set(v___x_182_, 0, lean_box(0));
lean_closure_set(v___x_182_, 1, v___x_181_);
lean_closure_set(v___x_182_, 2, v___x_180_);
lean_closure_set(v___x_182_, 3, v___x_179_);
return v___x_182_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_x0(lean_object* v_a_183_){
_start:
{
lean_object* v___x_184_; lean_object* v___x_185_; lean_object* v___x_186_; 
v___x_184_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_185_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AdamMlp_x0___closed__1, &lp_TensorEngine_TensorEngine_Programs_AdamMlp_x0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_AdamMlp_x0___closed__1);
v___x_186_ = l_Fin_cases___redArg(v___x_184_, v___x_185_, v_a_183_);
return v___x_186_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_x0___boxed(lean_object* v_a_187_){
_start:
{
lean_object* v_res_188_; 
v_res_188_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_x0(v_a_187_);
lean_dec(v_a_187_);
return v_res_188_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpDefs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Defs(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
