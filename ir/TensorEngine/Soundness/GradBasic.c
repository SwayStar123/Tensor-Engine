// Lean compiler output
// Module: TensorEngine.Soundness.GradBasic
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Calculus.Deriv.Comp public import Mathlib.Analysis.Calculus.Deriv.Mul public import Mathlib.Analysis.Calculus.Deriv.Add public import TensorEngine.Soundness.Basic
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
uint8_t l_instDecidableEqSum_decEq___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_instDecidableEqFin___boxed(lean_object*, lean_object*, lean_object*);
uint8_t l_instDecidableEqProd___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Function_update___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__3(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__4(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_dpre_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_dpre_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_dpre_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_dpre_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_rest_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_rest_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_rest_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_gradDir_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_gradDir_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_gradDir_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__0(lean_object* v_n_1_, lean_object* v_d_2_, lean_object* v_a_3_, lean_object* v_b_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; uint8_t v___x_7_; 
v___x_5_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_5_, 0, v_n_1_);
v___x_6_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_6_, 0, v_d_2_);
v___x_7_ = l_instDecidableEqProd___redArg(v___x_5_, v___x_6_, v_a_3_, v_b_4_);
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__0___boxed(lean_object* v_n_8_, lean_object* v_d_9_, lean_object* v_a_10_, lean_object* v_b_11_){
_start:
{
uint8_t v_res_12_; lean_object* v_r_13_; 
v_res_12_ = lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__0(v_n_8_, v_d_9_, v_a_10_, v_b_11_);
v_r_13_ = lean_box(v_res_12_);
return v_r_13_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__1(lean_object* v_n_14_, lean_object* v_a_15_, lean_object* v_b_16_){
_start:
{
lean_object* v___x_17_; uint8_t v___x_18_; 
v___x_17_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_17_, 0, v_n_14_);
lean_inc_ref(v___x_17_);
v___x_18_ = l_instDecidableEqProd___redArg(v___x_17_, v___x_17_, v_a_15_, v_b_16_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__1___boxed(lean_object* v_n_19_, lean_object* v_a_20_, lean_object* v_b_21_){
_start:
{
uint8_t v_res_22_; lean_object* v_r_23_; 
v_res_22_ = lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__1(v_n_19_, v_a_20_, v_b_21_);
v_r_23_ = lean_box(v_res_22_);
return v_r_23_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__2(lean_object* v_k_24_, lean_object* v___f_25_, lean_object* v_a_26_, lean_object* v_b_27_){
_start:
{
lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; uint8_t v___x_31_; 
v___x_28_ = lean_unsigned_to_nat(1u);
v___x_29_ = lean_nat_sub(v_k_24_, v___x_28_);
v___x_30_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_30_, 0, v___x_29_);
v___x_31_ = l_instDecidableEqProd___redArg(v___x_30_, v___f_25_, v_a_26_, v_b_27_);
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__2___boxed(lean_object* v_k_32_, lean_object* v___f_33_, lean_object* v_a_34_, lean_object* v_b_35_){
_start:
{
uint8_t v_res_36_; lean_object* v_r_37_; 
v_res_36_ = lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__2(v_k_32_, v___f_33_, v_a_34_, v_b_35_);
lean_dec(v_k_32_);
v_r_37_ = lean_box(v_res_36_);
return v_r_37_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__3(lean_object* v_n_38_, lean_object* v___f_39_, lean_object* v_a_40_, lean_object* v_b_41_){
_start:
{
lean_object* v___x_42_; uint8_t v___x_43_; 
v___x_42_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_42_, 0, v_n_38_);
v___x_43_ = l_instDecidableEqSum_decEq___redArg(v___f_39_, v___x_42_, v_a_40_, v_b_41_);
return v___x_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__3___boxed(lean_object* v_n_44_, lean_object* v___f_45_, lean_object* v_a_46_, lean_object* v_b_47_){
_start:
{
uint8_t v_res_48_; lean_object* v_r_49_; 
v_res_48_ = lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__3(v_n_44_, v___f_45_, v_a_46_, v_b_47_);
v_r_49_ = lean_box(v_res_48_);
return v_r_49_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__4(lean_object* v___f_50_, lean_object* v___f_51_, lean_object* v_a_52_, lean_object* v_b_53_){
_start:
{
uint8_t v___x_54_; 
v___x_54_ = l_instDecidableEqSum_decEq___redArg(v___f_50_, v___f_51_, v_a_52_, v_b_53_);
return v___x_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__4___boxed(lean_object* v___f_55_, lean_object* v___f_56_, lean_object* v_a_57_, lean_object* v_b_58_){
_start:
{
uint8_t v_res_59_; lean_object* v_r_60_; 
v_res_59_ = lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__4(v___f_55_, v___f_56_, v_a_57_, v_b_58_);
v_r_60_ = lean_box(v_res_59_);
return v_r_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path(lean_object* v_k_61_, lean_object* v_d_62_, lean_object* v_n_63_, lean_object* v_00_u03b8_64_, lean_object* v_e_65_, lean_object* v_t_66_, lean_object* v_a_67_){
_start:
{
lean_object* v___f_68_; lean_object* v___f_69_; lean_object* v___f_70_; lean_object* v___f_71_; lean_object* v___f_72_; lean_object* v___x_73_; lean_object* v___f_74_; lean_object* v___x_75_; 
lean_inc_n(v_n_63_, 2);
v___f_68_ = lean_alloc_closure((void*)(lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__0___boxed), 4, 2);
lean_closure_set(v___f_68_, 0, v_n_63_);
lean_closure_set(v___f_68_, 1, v_d_62_);
v___f_69_ = lean_alloc_closure((void*)(lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__1___boxed), 3, 1);
lean_closure_set(v___f_69_, 0, v_n_63_);
v___f_70_ = lean_alloc_closure((void*)(lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__2___boxed), 4, 2);
lean_closure_set(v___f_70_, 0, v_k_61_);
lean_closure_set(v___f_70_, 1, v___f_69_);
v___f_71_ = lean_alloc_closure((void*)(lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__3___boxed), 4, 2);
lean_closure_set(v___f_71_, 0, v_n_63_);
lean_closure_set(v___f_71_, 1, v___f_70_);
v___f_72_ = lean_alloc_closure((void*)(lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_path___lam__4___boxed), 4, 2);
lean_closure_set(v___f_72_, 0, v___f_68_);
lean_closure_set(v___f_72_, 1, v___f_71_);
lean_inc(v_00_u03b8_64_);
lean_inc_ref(v_e_65_);
v___x_73_ = lean_apply_1(v_00_u03b8_64_, v_e_65_);
v___f_74_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_74_, 0, v___x_73_);
lean_closure_set(v___f_74_, 1, v_t_66_);
v___x_75_ = lp_mathlib_Function_update___redArg(v___f_72_, v_00_u03b8_64_, v_e_65_, v___f_74_, v_a_67_);
lean_dec_ref(v___f_74_);
return v___x_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_dpre_match__1_splitter___redArg(lean_object* v_x_76_, lean_object* v_h__1_77_, lean_object* v_h__2_78_){
_start:
{
lean_object* v_zero_79_; uint8_t v_isZero_80_; 
v_zero_79_ = lean_unsigned_to_nat(0u);
v_isZero_80_ = lean_nat_dec_eq(v_x_76_, v_zero_79_);
if (v_isZero_80_ == 1)
{
lean_object* v___x_81_; lean_object* v___x_82_; 
lean_dec(v_h__2_78_);
v___x_81_ = lean_box(0);
v___x_82_ = lean_apply_1(v_h__1_77_, v___x_81_);
return v___x_82_;
}
else
{
lean_object* v_one_83_; lean_object* v_n_84_; lean_object* v___x_85_; 
lean_dec(v_h__1_77_);
v_one_83_ = lean_unsigned_to_nat(1u);
v_n_84_ = lean_nat_sub(v_x_76_, v_one_83_);
v___x_85_ = lean_apply_1(v_h__2_78_, v_n_84_);
return v___x_85_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_dpre_match__1_splitter___redArg___boxed(lean_object* v_x_86_, lean_object* v_h__1_87_, lean_object* v_h__2_88_){
_start:
{
lean_object* v_res_89_; 
v_res_89_ = lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_dpre_match__1_splitter___redArg(v_x_86_, v_h__1_87_, v_h__2_88_);
lean_dec(v_x_86_);
return v_res_89_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_dpre_match__1_splitter(lean_object* v_motive_90_, lean_object* v_x_91_, lean_object* v_h__1_92_, lean_object* v_h__2_93_){
_start:
{
lean_object* v_zero_94_; uint8_t v_isZero_95_; 
v_zero_94_ = lean_unsigned_to_nat(0u);
v_isZero_95_ = lean_nat_dec_eq(v_x_91_, v_zero_94_);
if (v_isZero_95_ == 1)
{
lean_object* v___x_96_; lean_object* v___x_97_; 
lean_dec(v_h__2_93_);
v___x_96_ = lean_box(0);
v___x_97_ = lean_apply_1(v_h__1_92_, v___x_96_);
return v___x_97_;
}
else
{
lean_object* v_one_98_; lean_object* v_n_99_; lean_object* v___x_100_; 
lean_dec(v_h__1_92_);
v_one_98_ = lean_unsigned_to_nat(1u);
v_n_99_ = lean_nat_sub(v_x_91_, v_one_98_);
v___x_100_ = lean_apply_1(v_h__2_93_, v_n_99_);
return v___x_100_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_dpre_match__1_splitter___boxed(lean_object* v_motive_101_, lean_object* v_x_102_, lean_object* v_h__1_103_, lean_object* v_h__2_104_){
_start:
{
lean_object* v_res_105_; 
v_res_105_ = lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_dpre_match__1_splitter(v_motive_101_, v_x_102_, v_h__1_103_, v_h__2_104_);
lean_dec(v_x_102_);
return v_res_105_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter___redArg(lean_object* v_x_106_, lean_object* v_h__1_107_, lean_object* v_h__2_108_){
_start:
{
lean_object* v_zero_109_; uint8_t v_isZero_110_; 
v_zero_109_ = lean_unsigned_to_nat(0u);
v_isZero_110_ = lean_nat_dec_eq(v_x_106_, v_zero_109_);
if (v_isZero_110_ == 1)
{
lean_object* v___x_111_; lean_object* v___x_112_; 
lean_dec(v_h__2_108_);
v___x_111_ = lean_box(0);
v___x_112_ = lean_apply_1(v_h__1_107_, v___x_111_);
return v___x_112_;
}
else
{
lean_object* v_one_113_; lean_object* v_n_114_; lean_object* v___x_115_; 
lean_dec(v_h__1_107_);
v_one_113_ = lean_unsigned_to_nat(1u);
v_n_114_ = lean_nat_sub(v_x_106_, v_one_113_);
v___x_115_ = lean_apply_1(v_h__2_108_, v_n_114_);
return v___x_115_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter___redArg___boxed(lean_object* v_x_116_, lean_object* v_h__1_117_, lean_object* v_h__2_118_){
_start:
{
lean_object* v_res_119_; 
v_res_119_ = lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter___redArg(v_x_116_, v_h__1_117_, v_h__2_118_);
lean_dec(v_x_116_);
return v_res_119_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter(lean_object* v_motive_120_, lean_object* v_x_121_, lean_object* v_h__1_122_, lean_object* v_h__2_123_){
_start:
{
lean_object* v_zero_124_; uint8_t v_isZero_125_; 
v_zero_124_ = lean_unsigned_to_nat(0u);
v_isZero_125_ = lean_nat_dec_eq(v_x_121_, v_zero_124_);
if (v_isZero_125_ == 1)
{
lean_object* v___x_126_; lean_object* v___x_127_; 
lean_dec(v_h__2_123_);
v___x_126_ = lean_box(0);
v___x_127_ = lean_apply_1(v_h__1_122_, v___x_126_);
return v___x_127_;
}
else
{
lean_object* v_one_128_; lean_object* v_n_129_; lean_object* v___x_130_; 
lean_dec(v_h__1_122_);
v_one_128_ = lean_unsigned_to_nat(1u);
v_n_129_ = lean_nat_sub(v_x_121_, v_one_128_);
v___x_130_ = lean_apply_1(v_h__2_123_, v_n_129_);
return v___x_130_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter___boxed(lean_object* v_motive_131_, lean_object* v_x_132_, lean_object* v_h__1_133_, lean_object* v_h__2_134_){
_start:
{
lean_object* v_res_135_; 
v_res_135_ = lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_bpR_match__1_splitter(v_motive_131_, v_x_132_, v_h__1_133_, v_h__2_134_);
lean_dec(v_x_132_);
return v_res_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_rest_match__1_splitter___redArg(lean_object* v_x_136_, lean_object* v_h__1_137_, lean_object* v_h__2_138_, lean_object* v_h__3_139_){
_start:
{
if (lean_obj_tag(v_x_136_) == 0)
{
lean_object* v_val_140_; lean_object* v___x_141_; 
lean_dec(v_h__3_139_);
lean_dec(v_h__2_138_);
v_val_140_ = lean_ctor_get(v_x_136_, 0);
lean_inc(v_val_140_);
lean_dec_ref_known(v_x_136_, 1);
v___x_141_ = lean_apply_1(v_h__1_137_, v_val_140_);
return v___x_141_;
}
else
{
lean_object* v_val_142_; 
lean_dec(v_h__1_137_);
v_val_142_ = lean_ctor_get(v_x_136_, 0);
lean_inc(v_val_142_);
lean_dec_ref_known(v_x_136_, 1);
if (lean_obj_tag(v_val_142_) == 0)
{
lean_object* v_val_143_; lean_object* v_snd_144_; lean_object* v_fst_145_; lean_object* v_fst_146_; lean_object* v_snd_147_; lean_object* v___x_148_; 
lean_dec(v_h__3_139_);
v_val_143_ = lean_ctor_get(v_val_142_, 0);
lean_inc(v_val_143_);
lean_dec_ref_known(v_val_142_, 1);
v_snd_144_ = lean_ctor_get(v_val_143_, 1);
lean_inc(v_snd_144_);
v_fst_145_ = lean_ctor_get(v_val_143_, 0);
lean_inc(v_fst_145_);
lean_dec(v_val_143_);
v_fst_146_ = lean_ctor_get(v_snd_144_, 0);
lean_inc(v_fst_146_);
v_snd_147_ = lean_ctor_get(v_snd_144_, 1);
lean_inc(v_snd_147_);
lean_dec(v_snd_144_);
v___x_148_ = lean_apply_3(v_h__2_138_, v_fst_145_, v_fst_146_, v_snd_147_);
return v___x_148_;
}
else
{
lean_object* v_val_149_; lean_object* v___x_150_; 
lean_dec(v_h__2_138_);
v_val_149_ = lean_ctor_get(v_val_142_, 0);
lean_inc(v_val_149_);
lean_dec_ref_known(v_val_142_, 1);
v___x_150_ = lean_apply_1(v_h__3_139_, v_val_149_);
return v___x_150_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_rest_match__1_splitter(lean_object* v_k_151_, lean_object* v_d_152_, lean_object* v_n_153_, lean_object* v_motive_154_, lean_object* v_x_155_, lean_object* v_h__1_156_, lean_object* v_h__2_157_, lean_object* v_h__3_158_){
_start:
{
if (lean_obj_tag(v_x_155_) == 0)
{
lean_object* v_val_159_; lean_object* v___x_160_; 
lean_dec(v_h__3_158_);
lean_dec(v_h__2_157_);
v_val_159_ = lean_ctor_get(v_x_155_, 0);
lean_inc(v_val_159_);
lean_dec_ref_known(v_x_155_, 1);
v___x_160_ = lean_apply_1(v_h__1_156_, v_val_159_);
return v___x_160_;
}
else
{
lean_object* v_val_161_; 
lean_dec(v_h__1_156_);
v_val_161_ = lean_ctor_get(v_x_155_, 0);
lean_inc(v_val_161_);
lean_dec_ref_known(v_x_155_, 1);
if (lean_obj_tag(v_val_161_) == 0)
{
lean_object* v_val_162_; lean_object* v_snd_163_; lean_object* v_fst_164_; lean_object* v_fst_165_; lean_object* v_snd_166_; lean_object* v___x_167_; 
lean_dec(v_h__3_158_);
v_val_162_ = lean_ctor_get(v_val_161_, 0);
lean_inc(v_val_162_);
lean_dec_ref_known(v_val_161_, 1);
v_snd_163_ = lean_ctor_get(v_val_162_, 1);
lean_inc(v_snd_163_);
v_fst_164_ = lean_ctor_get(v_val_162_, 0);
lean_inc(v_fst_164_);
lean_dec(v_val_162_);
v_fst_165_ = lean_ctor_get(v_snd_163_, 0);
lean_inc(v_fst_165_);
v_snd_166_ = lean_ctor_get(v_snd_163_, 1);
lean_inc(v_snd_166_);
lean_dec(v_snd_163_);
v___x_167_ = lean_apply_3(v_h__2_157_, v_fst_164_, v_fst_165_, v_snd_166_);
return v___x_167_;
}
else
{
lean_object* v_val_168_; lean_object* v___x_169_; 
lean_dec(v_h__2_157_);
v_val_168_ = lean_ctor_get(v_val_161_, 0);
lean_inc(v_val_168_);
lean_dec_ref_known(v_val_161_, 1);
v___x_169_ = lean_apply_1(v_h__3_158_, v_val_168_);
return v___x_169_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_rest_match__1_splitter___boxed(lean_object* v_k_170_, lean_object* v_d_171_, lean_object* v_n_172_, lean_object* v_motive_173_, lean_object* v_x_174_, lean_object* v_h__1_175_, lean_object* v_h__2_176_, lean_object* v_h__3_177_){
_start:
{
lean_object* v_res_178_; 
v_res_178_ = lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_rest_match__1_splitter(v_k_170_, v_d_171_, v_n_172_, v_motive_173_, v_x_174_, v_h__1_175_, v_h__2_176_, v_h__3_177_);
lean_dec(v_n_172_);
lean_dec(v_d_171_);
lean_dec(v_k_170_);
return v_res_178_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_gradDir_match__1_splitter___redArg(lean_object* v_x_179_, lean_object* v_h__1_180_, lean_object* v_h__2_181_, lean_object* v_h__3_182_){
_start:
{
if (lean_obj_tag(v_x_179_) == 0)
{
lean_object* v_val_183_; lean_object* v_fst_184_; lean_object* v_snd_185_; lean_object* v___x_186_; 
lean_dec(v_h__3_182_);
lean_dec(v_h__2_181_);
v_val_183_ = lean_ctor_get(v_x_179_, 0);
lean_inc(v_val_183_);
lean_dec_ref_known(v_x_179_, 1);
v_fst_184_ = lean_ctor_get(v_val_183_, 0);
lean_inc(v_fst_184_);
v_snd_185_ = lean_ctor_get(v_val_183_, 1);
lean_inc(v_snd_185_);
lean_dec(v_val_183_);
v___x_186_ = lean_apply_2(v_h__1_180_, v_fst_184_, v_snd_185_);
return v___x_186_;
}
else
{
lean_object* v_val_187_; 
lean_dec(v_h__1_180_);
v_val_187_ = lean_ctor_get(v_x_179_, 0);
lean_inc(v_val_187_);
lean_dec_ref_known(v_x_179_, 1);
if (lean_obj_tag(v_val_187_) == 0)
{
lean_object* v_val_188_; lean_object* v_snd_189_; lean_object* v_fst_190_; lean_object* v_fst_191_; lean_object* v_snd_192_; lean_object* v___x_193_; 
lean_dec(v_h__3_182_);
v_val_188_ = lean_ctor_get(v_val_187_, 0);
lean_inc(v_val_188_);
lean_dec_ref_known(v_val_187_, 1);
v_snd_189_ = lean_ctor_get(v_val_188_, 1);
lean_inc(v_snd_189_);
v_fst_190_ = lean_ctor_get(v_val_188_, 0);
lean_inc(v_fst_190_);
lean_dec(v_val_188_);
v_fst_191_ = lean_ctor_get(v_snd_189_, 0);
lean_inc(v_fst_191_);
v_snd_192_ = lean_ctor_get(v_snd_189_, 1);
lean_inc(v_snd_192_);
lean_dec(v_snd_189_);
v___x_193_ = lean_apply_3(v_h__2_181_, v_fst_190_, v_fst_191_, v_snd_192_);
return v___x_193_;
}
else
{
lean_object* v_val_194_; lean_object* v___x_195_; 
lean_dec(v_h__2_181_);
v_val_194_ = lean_ctor_get(v_val_187_, 0);
lean_inc(v_val_194_);
lean_dec_ref_known(v_val_187_, 1);
v___x_195_ = lean_apply_1(v_h__3_182_, v_val_194_);
return v___x_195_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_gradDir_match__1_splitter(lean_object* v_k_196_, lean_object* v_d_197_, lean_object* v_n_198_, lean_object* v_motive_199_, lean_object* v_x_200_, lean_object* v_h__1_201_, lean_object* v_h__2_202_, lean_object* v_h__3_203_){
_start:
{
if (lean_obj_tag(v_x_200_) == 0)
{
lean_object* v_val_204_; lean_object* v_fst_205_; lean_object* v_snd_206_; lean_object* v___x_207_; 
lean_dec(v_h__3_203_);
lean_dec(v_h__2_202_);
v_val_204_ = lean_ctor_get(v_x_200_, 0);
lean_inc(v_val_204_);
lean_dec_ref_known(v_x_200_, 1);
v_fst_205_ = lean_ctor_get(v_val_204_, 0);
lean_inc(v_fst_205_);
v_snd_206_ = lean_ctor_get(v_val_204_, 1);
lean_inc(v_snd_206_);
lean_dec(v_val_204_);
v___x_207_ = lean_apply_2(v_h__1_201_, v_fst_205_, v_snd_206_);
return v___x_207_;
}
else
{
lean_object* v_val_208_; 
lean_dec(v_h__1_201_);
v_val_208_ = lean_ctor_get(v_x_200_, 0);
lean_inc(v_val_208_);
lean_dec_ref_known(v_x_200_, 1);
if (lean_obj_tag(v_val_208_) == 0)
{
lean_object* v_val_209_; lean_object* v_snd_210_; lean_object* v_fst_211_; lean_object* v_fst_212_; lean_object* v_snd_213_; lean_object* v___x_214_; 
lean_dec(v_h__3_203_);
v_val_209_ = lean_ctor_get(v_val_208_, 0);
lean_inc(v_val_209_);
lean_dec_ref_known(v_val_208_, 1);
v_snd_210_ = lean_ctor_get(v_val_209_, 1);
lean_inc(v_snd_210_);
v_fst_211_ = lean_ctor_get(v_val_209_, 0);
lean_inc(v_fst_211_);
lean_dec(v_val_209_);
v_fst_212_ = lean_ctor_get(v_snd_210_, 0);
lean_inc(v_fst_212_);
v_snd_213_ = lean_ctor_get(v_snd_210_, 1);
lean_inc(v_snd_213_);
lean_dec(v_snd_210_);
v___x_214_ = lean_apply_3(v_h__2_202_, v_fst_211_, v_fst_212_, v_snd_213_);
return v___x_214_;
}
else
{
lean_object* v_val_215_; lean_object* v___x_216_; 
lean_dec(v_h__2_202_);
v_val_215_ = lean_ctor_get(v_val_208_, 0);
lean_inc(v_val_215_);
lean_dec_ref_known(v_val_208_, 1);
v___x_216_ = lean_apply_1(v_h__3_203_, v_val_215_);
return v___x_216_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_gradDir_match__1_splitter___boxed(lean_object* v_k_217_, lean_object* v_d_218_, lean_object* v_n_219_, lean_object* v_motive_220_, lean_object* v_x_221_, lean_object* v_h__1_222_, lean_object* v_h__2_223_, lean_object* v_h__3_224_){
_start:
{
lean_object* v_res_225_; 
v_res_225_ = lp_TensorEngine___private_TensorEngine_Soundness_GradBasic_0__TensorEngine_Soundness_Setup_gradDir_match__1_splitter(v_k_217_, v_d_218_, v_n_219_, v_motive_220_, v_x_221_, v_h__1_222_, v_h__2_223_, v_h__3_224_);
lean_dec(v_n_219_);
lean_dec(v_d_218_);
lean_dec(v_k_217_);
return v_res_225_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Calculus_Deriv_Comp(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Calculus_Deriv_Mul(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Calculus_Deriv_Add(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_Basic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_GradBasic(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_Calculus_Deriv_Comp(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Analysis_Calculus_Deriv_Mul(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Analysis_Calculus_Deriv_Add(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
