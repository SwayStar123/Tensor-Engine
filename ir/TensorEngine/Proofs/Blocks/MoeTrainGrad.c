// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.MoeTrainGrad
// Imports: public import Init public meta import Init public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.AttentionLimit.Grad public import TensorEngine.Proofs.Blocks.MoeTrainExec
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_line___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_line___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_line___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_line___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_line(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_line___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__4(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__5(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_line___redArg___lam__0(lean_object* v_W_1_, lean_object* v_D_2_, lean_object* v_t_3_, lean_object* v_a_4_, lean_object* v_i_5_){
_start:
{
lean_object* v_R_6_; lean_object* v_R_7_; lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___f_10_; lean_object* v___f_11_; 
v_R_6_ = lean_ctor_get(v_W_1_, 0);
lean_inc(v_R_6_);
lean_dec_ref(v_W_1_);
v_R_7_ = lean_ctor_get(v_D_2_, 0);
lean_inc(v_R_7_);
lean_dec_ref(v_D_2_);
lean_inc(v_i_5_);
lean_inc(v_a_4_);
v___x_8_ = lean_apply_2(v_R_6_, v_a_4_, v_i_5_);
v___x_9_ = lean_apply_2(v_R_7_, v_a_4_, v_i_5_);
v___f_10_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_10_, 0, v_t_3_);
lean_closure_set(v___f_10_, 1, v___x_9_);
v___f_11_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_11_, 0, v___x_8_);
lean_closure_set(v___f_11_, 1, v___f_10_);
return v___f_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_line___redArg___lam__1(lean_object* v_W_12_, lean_object* v_D_13_, lean_object* v_t_14_, lean_object* v_a_15_, lean_object* v_i_16_){
_start:
{
lean_object* v_U_17_; lean_object* v_U_18_; lean_object* v___x_19_; lean_object* v___x_20_; lean_object* v___f_21_; lean_object* v___f_22_; 
v_U_17_ = lean_ctor_get(v_W_12_, 1);
lean_inc(v_U_17_);
lean_dec_ref(v_W_12_);
v_U_18_ = lean_ctor_get(v_D_13_, 1);
lean_inc(v_U_18_);
lean_dec_ref(v_D_13_);
lean_inc(v_i_16_);
lean_inc(v_a_15_);
v___x_19_ = lean_apply_2(v_U_17_, v_a_15_, v_i_16_);
v___x_20_ = lean_apply_2(v_U_18_, v_a_15_, v_i_16_);
v___f_21_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_21_, 0, v_t_14_);
lean_closure_set(v___f_21_, 1, v___x_20_);
v___f_22_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_22_, 0, v___x_19_);
lean_closure_set(v___f_22_, 1, v___f_21_);
return v___f_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_line___redArg___lam__2(lean_object* v_W_23_, lean_object* v_D_24_, lean_object* v_t_25_, lean_object* v_i_26_, lean_object* v_q_27_){
_start:
{
lean_object* v_W_28_; lean_object* v_W_29_; lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___f_32_; lean_object* v___f_33_; 
v_W_28_ = lean_ctor_get(v_W_23_, 2);
lean_inc(v_W_28_);
lean_dec_ref(v_W_23_);
v_W_29_ = lean_ctor_get(v_D_24_, 2);
lean_inc(v_W_29_);
lean_dec_ref(v_D_24_);
lean_inc(v_q_27_);
lean_inc(v_i_26_);
v___x_30_ = lean_apply_2(v_W_28_, v_i_26_, v_q_27_);
v___x_31_ = lean_apply_2(v_W_29_, v_i_26_, v_q_27_);
v___f_32_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_32_, 0, v_t_25_);
lean_closure_set(v___f_32_, 1, v___x_31_);
v___f_33_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_33_, 0, v___x_30_);
lean_closure_set(v___f_33_, 1, v___f_32_);
return v___f_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_line___redArg(lean_object* v_W_34_, lean_object* v_D_35_, lean_object* v_t_36_){
_start:
{
lean_object* v___f_37_; lean_object* v___f_38_; lean_object* v___f_39_; lean_object* v___x_40_; 
lean_inc_n(v_t_36_, 2);
lean_inc_ref_n(v_D_35_, 2);
lean_inc_ref_n(v_W_34_, 2);
v___f_37_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_MW_line___redArg___lam__0), 5, 3);
lean_closure_set(v___f_37_, 0, v_W_34_);
lean_closure_set(v___f_37_, 1, v_D_35_);
lean_closure_set(v___f_37_, 2, v_t_36_);
v___f_38_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_MW_line___redArg___lam__1), 5, 3);
lean_closure_set(v___f_38_, 0, v_W_34_);
lean_closure_set(v___f_38_, 1, v_D_35_);
lean_closure_set(v___f_38_, 2, v_t_36_);
v___f_39_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_MW_line___redArg___lam__2), 5, 3);
lean_closure_set(v___f_39_, 0, v_W_34_);
lean_closure_set(v___f_39_, 1, v_D_35_);
lean_closure_set(v___f_39_, 2, v_t_36_);
v___x_40_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_40_, 0, v___f_37_);
lean_ctor_set(v___x_40_, 1, v___f_38_);
lean_ctor_set(v___x_40_, 2, v___f_39_);
return v___x_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_line(lean_object* v_m_41_, lean_object* v_ds_42_, lean_object* v_df_43_, lean_object* v_N_44_, lean_object* v_W_45_, lean_object* v_D_46_, lean_object* v_t_47_){
_start:
{
lean_object* v___x_48_; 
v___x_48_ = lp_TensorEngine_TensorEngine_Blocks_MW_line___redArg(v_W_45_, v_D_46_, v_t_47_);
return v___x_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_line___boxed(lean_object* v_m_49_, lean_object* v_ds_50_, lean_object* v_df_51_, lean_object* v_N_52_, lean_object* v_W_53_, lean_object* v_D_54_, lean_object* v_t_55_){
_start:
{
lean_object* v_res_56_; 
v_res_56_ = lp_TensorEngine_TensorEngine_Blocks_MW_line(v_m_49_, v_ds_50_, v_df_51_, v_N_52_, v_W_53_, v_D_54_, v_t_55_);
lean_dec(v_N_52_);
lean_dec(v_df_51_);
lean_dec(v_ds_50_);
lean_dec(v_m_49_);
return v_res_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__0(lean_object* v_G_57_, lean_object* v_D_58_, lean_object* v_q_59_, lean_object* v_i_60_){
_start:
{
lean_object* v_U_61_; lean_object* v_U_62_; lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___f_65_; 
v_U_61_ = lean_ctor_get(v_G_57_, 1);
lean_inc(v_U_61_);
lean_dec_ref(v_G_57_);
v_U_62_ = lean_ctor_get(v_D_58_, 1);
lean_inc(v_U_62_);
lean_dec_ref(v_D_58_);
lean_inc(v_i_60_);
lean_inc(v_q_59_);
v___x_63_ = lean_apply_2(v_U_61_, v_q_59_, v_i_60_);
v___x_64_ = lean_apply_2(v_U_62_, v_q_59_, v_i_60_);
v___f_65_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_65_, 0, v___x_63_);
lean_closure_set(v___f_65_, 1, v___x_64_);
return v___f_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__1(lean_object* v_G_66_, lean_object* v_D_67_, lean_object* v_m_68_, lean_object* v_ds_69_, lean_object* v_q_70_){
_start:
{
lean_object* v___f_71_; lean_object* v___x_72_; lean_object* v___x_73_; lean_object* v___x_74_; 
v___f_71_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__0), 4, 3);
lean_closure_set(v___f_71_, 0, v_G_66_);
lean_closure_set(v___f_71_, 1, v_D_67_);
lean_closure_set(v___f_71_, 2, v_q_70_);
v___x_72_ = lean_nat_mul(v_m_68_, v_ds_69_);
v___x_73_ = l_List_finRange(v___x_72_);
v___x_74_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_73_, v___f_71_);
return v___x_74_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__1___boxed(lean_object* v_G_75_, lean_object* v_D_76_, lean_object* v_m_77_, lean_object* v_ds_78_, lean_object* v_q_79_){
_start:
{
lean_object* v_res_80_; 
v_res_80_ = lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__1(v_G_75_, v_D_76_, v_m_77_, v_ds_78_, v_q_79_);
lean_dec(v_ds_78_);
lean_dec(v_m_77_);
return v_res_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__2(lean_object* v_G_81_, lean_object* v_D_82_, lean_object* v_a_83_, lean_object* v_i_84_){
_start:
{
lean_object* v_R_85_; lean_object* v_R_86_; lean_object* v___x_87_; lean_object* v___x_88_; lean_object* v___f_89_; 
v_R_85_ = lean_ctor_get(v_G_81_, 0);
lean_inc(v_R_85_);
lean_dec_ref(v_G_81_);
v_R_86_ = lean_ctor_get(v_D_82_, 0);
lean_inc(v_R_86_);
lean_dec_ref(v_D_82_);
lean_inc(v_i_84_);
lean_inc(v_a_83_);
v___x_87_ = lean_apply_2(v_R_85_, v_a_83_, v_i_84_);
v___x_88_ = lean_apply_2(v_R_86_, v_a_83_, v_i_84_);
v___f_89_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_89_, 0, v___x_87_);
lean_closure_set(v___f_89_, 1, v___x_88_);
return v___f_89_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__3(lean_object* v_G_90_, lean_object* v_D_91_, lean_object* v_m_92_, lean_object* v_ds_93_, lean_object* v_a_94_){
_start:
{
lean_object* v___f_95_; lean_object* v___x_96_; lean_object* v___x_97_; lean_object* v___x_98_; 
v___f_95_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__2), 4, 3);
lean_closure_set(v___f_95_, 0, v_G_90_);
lean_closure_set(v___f_95_, 1, v_D_91_);
lean_closure_set(v___f_95_, 2, v_a_94_);
v___x_96_ = lean_nat_mul(v_m_92_, v_ds_93_);
v___x_97_ = l_List_finRange(v___x_96_);
v___x_98_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_97_, v___f_95_);
return v___x_98_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__3___boxed(lean_object* v_G_99_, lean_object* v_D_100_, lean_object* v_m_101_, lean_object* v_ds_102_, lean_object* v_a_103_){
_start:
{
lean_object* v_res_104_; 
v_res_104_ = lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__3(v_G_99_, v_D_100_, v_m_101_, v_ds_102_, v_a_103_);
lean_dec(v_ds_102_);
lean_dec(v_m_101_);
return v_res_104_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__4(lean_object* v_G_105_, lean_object* v_D_106_, lean_object* v_i_107_, lean_object* v_q_108_){
_start:
{
lean_object* v_W_109_; lean_object* v_W_110_; lean_object* v___x_111_; lean_object* v___x_112_; lean_object* v___f_113_; 
v_W_109_ = lean_ctor_get(v_G_105_, 2);
lean_inc(v_W_109_);
lean_dec_ref(v_G_105_);
v_W_110_ = lean_ctor_get(v_D_106_, 2);
lean_inc(v_W_110_);
lean_dec_ref(v_D_106_);
lean_inc(v_q_108_);
lean_inc(v_i_107_);
v___x_111_ = lean_apply_2(v_W_109_, v_i_107_, v_q_108_);
v___x_112_ = lean_apply_2(v_W_110_, v_i_107_, v_q_108_);
v___f_113_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_113_, 0, v___x_111_);
lean_closure_set(v___f_113_, 1, v___x_112_);
return v___f_113_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__5(lean_object* v_G_114_, lean_object* v_D_115_, lean_object* v___x_116_, lean_object* v_i_117_){
_start:
{
lean_object* v___f_118_; lean_object* v___x_119_; 
v___f_118_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__4), 4, 3);
lean_closure_set(v___f_118_, 0, v_G_114_);
lean_closure_set(v___f_118_, 1, v_D_115_);
lean_closure_set(v___f_118_, 2, v_i_117_);
v___x_119_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_116_, v___f_118_);
return v___x_119_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot(lean_object* v_m_120_, lean_object* v_ds_121_, lean_object* v_df_122_, lean_object* v_N_123_, lean_object* v_G_124_, lean_object* v_D_125_){
_start:
{
lean_object* v___f_126_; lean_object* v___f_127_; lean_object* v___x_128_; lean_object* v___x_129_; lean_object* v___x_130_; lean_object* v___x_131_; lean_object* v___x_132_; lean_object* v___x_133_; lean_object* v___f_134_; lean_object* v___x_135_; lean_object* v___f_136_; lean_object* v___x_137_; lean_object* v___x_138_; lean_object* v___x_139_; lean_object* v___f_140_; 
lean_inc_n(v_ds_121_, 2);
lean_inc_n(v_m_120_, 2);
lean_inc_ref_n(v_D_125_, 2);
lean_inc_ref_n(v_G_124_, 2);
v___f_126_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__1___boxed), 5, 4);
lean_closure_set(v___f_126_, 0, v_G_124_);
lean_closure_set(v___f_126_, 1, v_D_125_);
lean_closure_set(v___f_126_, 2, v_m_120_);
lean_closure_set(v___f_126_, 3, v_ds_121_);
v___f_127_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__3___boxed), 5, 4);
lean_closure_set(v___f_127_, 0, v_G_124_);
lean_closure_set(v___f_127_, 1, v_D_125_);
lean_closure_set(v___f_127_, 2, v_m_120_);
lean_closure_set(v___f_127_, 3, v_ds_121_);
v___x_128_ = lean_nat_mul(v_m_120_, v_N_123_);
v___x_129_ = l_List_finRange(v___x_128_);
v___x_130_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_129_, v___f_127_);
v___x_131_ = lean_nat_mul(v_N_123_, v_df_122_);
v___x_132_ = lean_nat_mul(v_m_120_, v___x_131_);
lean_dec(v___x_131_);
v___x_133_ = l_List_finRange(v___x_132_);
lean_inc(v___x_133_);
v___f_134_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_MW_dot___lam__5), 4, 3);
lean_closure_set(v___f_134_, 0, v_G_124_);
lean_closure_set(v___f_134_, 1, v_D_125_);
lean_closure_set(v___f_134_, 2, v___x_133_);
v___x_135_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_133_, v___f_126_);
v___f_136_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_136_, 0, v___x_130_);
lean_closure_set(v___f_136_, 1, v___x_135_);
v___x_137_ = lean_nat_mul(v_m_120_, v_ds_121_);
lean_dec(v_ds_121_);
lean_dec(v_m_120_);
v___x_138_ = l_List_finRange(v___x_137_);
v___x_139_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_138_, v___f_134_);
v___f_140_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_140_, 0, v___f_136_);
lean_closure_set(v___f_140_, 1, v___x_139_);
return v___f_140_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_MW_dot___boxed(lean_object* v_m_141_, lean_object* v_ds_142_, lean_object* v_df_143_, lean_object* v_N_144_, lean_object* v_G_145_, lean_object* v_D_146_){
_start:
{
lean_object* v_res_147_; 
v_res_147_ = lp_TensorEngine_TensorEngine_Blocks_MW_dot(v_m_141_, v_ds_142_, v_df_143_, v_N_144_, v_G_145_, v_D_146_);
lean_dec(v_N_144_);
lean_dec(v_df_143_);
return v_res_147_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Grad(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeTrainExec(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeTrainGrad(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Grad(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeTrainExec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
