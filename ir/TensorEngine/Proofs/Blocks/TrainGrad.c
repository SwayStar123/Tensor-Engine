// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.TrainGrad
// Imports: public import Init public meta import Init public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Blocks.HeadGrad public import TensorEngine.Proofs.Blocks.TrainAllExec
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__4(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__5(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TW_line___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TW_line___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TW_line___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TW_line___redArg___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TW_line___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TW_line(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TW_line___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__0(lean_object* v_W_1_, lean_object* v_D_2_, lean_object* v_t_3_, lean_object* v_p_4_, lean_object* v_i_5_, lean_object* v_i_x27_6_){
_start:
{
lean_object* v_E_7_; lean_object* v_E_8_; lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___f_11_; lean_object* v___f_12_; 
v_E_7_ = lean_ctor_get(v_W_1_, 0);
lean_inc(v_E_7_);
lean_dec_ref(v_W_1_);
v_E_8_ = lean_ctor_get(v_D_2_, 0);
lean_inc(v_E_8_);
lean_dec_ref(v_D_2_);
lean_inc(v_i_x27_6_);
lean_inc(v_i_5_);
lean_inc(v_p_4_);
v___x_9_ = lean_apply_3(v_E_7_, v_p_4_, v_i_5_, v_i_x27_6_);
v___x_10_ = lean_apply_3(v_E_8_, v_p_4_, v_i_5_, v_i_x27_6_);
v___f_11_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_11_, 0, v_t_3_);
lean_closure_set(v___f_11_, 1, v___x_10_);
v___f_12_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_12_, 0, v___x_9_);
lean_closure_set(v___f_12_, 1, v___f_11_);
return v___f_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__1(lean_object* v_W_13_, lean_object* v_D_14_, lean_object* v_t_15_, lean_object* v_i_16_, lean_object* v_i_x27_17_){
_start:
{
lean_object* v_R_18_; lean_object* v_R_19_; lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___f_22_; lean_object* v___f_23_; 
v_R_18_ = lean_ctor_get(v_W_13_, 1);
lean_inc(v_R_18_);
lean_dec_ref(v_W_13_);
v_R_19_ = lean_ctor_get(v_D_14_, 1);
lean_inc(v_R_19_);
lean_dec_ref(v_D_14_);
lean_inc(v_i_x27_17_);
lean_inc(v_i_16_);
v___x_20_ = lean_apply_2(v_R_18_, v_i_16_, v_i_x27_17_);
v___x_21_ = lean_apply_2(v_R_19_, v_i_16_, v_i_x27_17_);
v___f_22_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_22_, 0, v_t_15_);
lean_closure_set(v___f_22_, 1, v___x_21_);
v___f_23_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_23_, 0, v___x_20_);
lean_closure_set(v___f_23_, 1, v___f_22_);
return v___f_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__2(lean_object* v_W_24_, lean_object* v_D_25_, lean_object* v_t_26_, lean_object* v_i_27_, lean_object* v_i_x27_28_){
_start:
{
lean_object* v_Q_29_; lean_object* v_Q_30_; lean_object* v___x_31_; lean_object* v___x_32_; lean_object* v___f_33_; lean_object* v___f_34_; 
v_Q_29_ = lean_ctor_get(v_W_24_, 2);
lean_inc(v_Q_29_);
lean_dec_ref(v_W_24_);
v_Q_30_ = lean_ctor_get(v_D_25_, 2);
lean_inc(v_Q_30_);
lean_dec_ref(v_D_25_);
lean_inc(v_i_x27_28_);
lean_inc(v_i_27_);
v___x_31_ = lean_apply_2(v_Q_29_, v_i_27_, v_i_x27_28_);
v___x_32_ = lean_apply_2(v_Q_30_, v_i_27_, v_i_x27_28_);
v___f_33_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_33_, 0, v_t_26_);
lean_closure_set(v___f_33_, 1, v___x_32_);
v___f_34_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_34_, 0, v___x_31_);
lean_closure_set(v___f_34_, 1, v___f_33_);
return v___f_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__3(lean_object* v_W_35_, lean_object* v_D_36_, lean_object* v_t_37_, lean_object* v_i_38_, lean_object* v_i_x27_39_){
_start:
{
lean_object* v_K_40_; lean_object* v_K_41_; lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___f_44_; lean_object* v___f_45_; 
v_K_40_ = lean_ctor_get(v_W_35_, 3);
lean_inc(v_K_40_);
lean_dec_ref(v_W_35_);
v_K_41_ = lean_ctor_get(v_D_36_, 3);
lean_inc(v_K_41_);
lean_dec_ref(v_D_36_);
lean_inc(v_i_x27_39_);
lean_inc(v_i_38_);
v___x_42_ = lean_apply_2(v_K_40_, v_i_38_, v_i_x27_39_);
v___x_43_ = lean_apply_2(v_K_41_, v_i_38_, v_i_x27_39_);
v___f_44_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_44_, 0, v_t_37_);
lean_closure_set(v___f_44_, 1, v___x_43_);
v___f_45_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_45_, 0, v___x_42_);
lean_closure_set(v___f_45_, 1, v___f_44_);
return v___f_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__4(lean_object* v_W_46_, lean_object* v_D_47_, lean_object* v_t_48_, lean_object* v_i_49_, lean_object* v_i_x27_50_){
_start:
{
lean_object* v_V_51_; lean_object* v_V_52_; lean_object* v___x_53_; lean_object* v___x_54_; lean_object* v___f_55_; lean_object* v___f_56_; 
v_V_51_ = lean_ctor_get(v_W_46_, 4);
lean_inc(v_V_51_);
lean_dec_ref(v_W_46_);
v_V_52_ = lean_ctor_get(v_D_47_, 4);
lean_inc(v_V_52_);
lean_dec_ref(v_D_47_);
lean_inc(v_i_x27_50_);
lean_inc(v_i_49_);
v___x_53_ = lean_apply_2(v_V_51_, v_i_49_, v_i_x27_50_);
v___x_54_ = lean_apply_2(v_V_52_, v_i_49_, v_i_x27_50_);
v___f_55_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_55_, 0, v_t_48_);
lean_closure_set(v___f_55_, 1, v___x_54_);
v___f_56_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_56_, 0, v___x_53_);
lean_closure_set(v___f_56_, 1, v___f_55_);
return v___f_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__5(lean_object* v_W_57_, lean_object* v_D_58_, lean_object* v_t_59_, lean_object* v_i_60_, lean_object* v_i_x27_61_){
_start:
{
lean_object* v_O_62_; lean_object* v_O_63_; lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___f_66_; lean_object* v___f_67_; 
v_O_62_ = lean_ctor_get(v_W_57_, 5);
lean_inc(v_O_62_);
lean_dec_ref(v_W_57_);
v_O_63_ = lean_ctor_get(v_D_58_, 5);
lean_inc(v_O_63_);
lean_dec_ref(v_D_58_);
lean_inc(v_i_x27_61_);
lean_inc(v_i_60_);
v___x_64_ = lean_apply_2(v_O_62_, v_i_60_, v_i_x27_61_);
v___x_65_ = lean_apply_2(v_O_63_, v_i_60_, v_i_x27_61_);
v___f_66_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_66_, 0, v_t_59_);
lean_closure_set(v___f_66_, 1, v___x_65_);
v___f_67_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_67_, 0, v___x_64_);
lean_closure_set(v___f_67_, 1, v___f_66_);
return v___f_67_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg(lean_object* v_W_68_, lean_object* v_D_69_, lean_object* v_t_70_){
_start:
{
lean_object* v___f_71_; lean_object* v___f_72_; lean_object* v___f_73_; lean_object* v___f_74_; lean_object* v___f_75_; lean_object* v___f_76_; lean_object* v___x_77_; 
lean_inc_n(v_t_70_, 5);
lean_inc_ref_n(v_D_69_, 5);
lean_inc_ref_n(v_W_68_, 5);
v___f_71_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__0), 6, 3);
lean_closure_set(v___f_71_, 0, v_W_68_);
lean_closure_set(v___f_71_, 1, v_D_69_);
lean_closure_set(v___f_71_, 2, v_t_70_);
v___f_72_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__1), 5, 3);
lean_closure_set(v___f_72_, 0, v_W_68_);
lean_closure_set(v___f_72_, 1, v_D_69_);
lean_closure_set(v___f_72_, 2, v_t_70_);
v___f_73_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__2), 5, 3);
lean_closure_set(v___f_73_, 0, v_W_68_);
lean_closure_set(v___f_73_, 1, v_D_69_);
lean_closure_set(v___f_73_, 2, v_t_70_);
v___f_74_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__3), 5, 3);
lean_closure_set(v___f_74_, 0, v_W_68_);
lean_closure_set(v___f_74_, 1, v_D_69_);
lean_closure_set(v___f_74_, 2, v_t_70_);
v___f_75_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__4), 5, 3);
lean_closure_set(v___f_75_, 0, v_W_68_);
lean_closure_set(v___f_75_, 1, v_D_69_);
lean_closure_set(v___f_75_, 2, v_t_70_);
v___f_76_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg___lam__5), 5, 3);
lean_closure_set(v___f_76_, 0, v_W_68_);
lean_closure_set(v___f_76_, 1, v_D_69_);
lean_closure_set(v___f_76_, 2, v_t_70_);
v___x_77_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_77_, 0, v___f_71_);
lean_ctor_set(v___x_77_, 1, v___f_72_);
lean_ctor_set(v___x_77_, 2, v___f_73_);
lean_ctor_set(v___x_77_, 3, v___f_74_);
lean_ctor_set(v___x_77_, 4, v___f_75_);
lean_ctor_set(v___x_77_, 5, v___f_76_);
return v___x_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line(lean_object* v_S_78_, lean_object* v_dh_79_, lean_object* v_m_80_, lean_object* v_W_81_, lean_object* v_D_82_, lean_object* v_t_83_){
_start:
{
lean_object* v___x_84_; 
v___x_84_ = lp_TensorEngine_TensorEngine_Blocks_TWA_line___redArg(v_W_81_, v_D_82_, v_t_83_);
return v___x_84_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TWA_line___boxed(lean_object* v_S_85_, lean_object* v_dh_86_, lean_object* v_m_87_, lean_object* v_W_88_, lean_object* v_D_89_, lean_object* v_t_90_){
_start:
{
lean_object* v_res_91_; 
v_res_91_ = lp_TensorEngine_TensorEngine_Blocks_TWA_line(v_S_85_, v_dh_86_, v_m_87_, v_W_88_, v_D_89_, v_t_90_);
lean_dec(v_m_87_);
lean_dec(v_dh_86_);
lean_dec(v_S_85_);
return v_res_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TW_line___redArg___lam__0(lean_object* v_W_92_, lean_object* v_D_93_, lean_object* v_t_94_, lean_object* v_i_95_, lean_object* v_i_x27_96_){
_start:
{
lean_object* v_Q_97_; lean_object* v_Q_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___f_101_; lean_object* v___f_102_; 
v_Q_97_ = lean_ctor_get(v_W_92_, 0);
lean_inc(v_Q_97_);
lean_dec_ref(v_W_92_);
v_Q_98_ = lean_ctor_get(v_D_93_, 0);
lean_inc(v_Q_98_);
lean_dec_ref(v_D_93_);
lean_inc(v_i_x27_96_);
lean_inc(v_i_95_);
v___x_99_ = lean_apply_2(v_Q_97_, v_i_95_, v_i_x27_96_);
v___x_100_ = lean_apply_2(v_Q_98_, v_i_95_, v_i_x27_96_);
v___f_101_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_101_, 0, v_t_94_);
lean_closure_set(v___f_101_, 1, v___x_100_);
v___f_102_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_102_, 0, v___x_99_);
lean_closure_set(v___f_102_, 1, v___f_101_);
return v___f_102_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TW_line___redArg___lam__1(lean_object* v_W_103_, lean_object* v_D_104_, lean_object* v_t_105_, lean_object* v_i_106_, lean_object* v_i_x27_107_){
_start:
{
lean_object* v_K_108_; lean_object* v_K_109_; lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___f_112_; lean_object* v___f_113_; 
v_K_108_ = lean_ctor_get(v_W_103_, 1);
lean_inc(v_K_108_);
lean_dec_ref(v_W_103_);
v_K_109_ = lean_ctor_get(v_D_104_, 1);
lean_inc(v_K_109_);
lean_dec_ref(v_D_104_);
lean_inc(v_i_x27_107_);
lean_inc(v_i_106_);
v___x_110_ = lean_apply_2(v_K_108_, v_i_106_, v_i_x27_107_);
v___x_111_ = lean_apply_2(v_K_109_, v_i_106_, v_i_x27_107_);
v___f_112_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_112_, 0, v_t_105_);
lean_closure_set(v___f_112_, 1, v___x_111_);
v___f_113_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_113_, 0, v___x_110_);
lean_closure_set(v___f_113_, 1, v___f_112_);
return v___f_113_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TW_line___redArg___lam__2(lean_object* v_W_114_, lean_object* v_D_115_, lean_object* v_t_116_, lean_object* v_i_117_, lean_object* v_i_x27_118_){
_start:
{
lean_object* v_V_119_; lean_object* v_V_120_; lean_object* v___x_121_; lean_object* v___x_122_; lean_object* v___f_123_; lean_object* v___f_124_; 
v_V_119_ = lean_ctor_get(v_W_114_, 2);
lean_inc(v_V_119_);
lean_dec_ref(v_W_114_);
v_V_120_ = lean_ctor_get(v_D_115_, 2);
lean_inc(v_V_120_);
lean_dec_ref(v_D_115_);
lean_inc(v_i_x27_118_);
lean_inc(v_i_117_);
v___x_121_ = lean_apply_2(v_V_119_, v_i_117_, v_i_x27_118_);
v___x_122_ = lean_apply_2(v_V_120_, v_i_117_, v_i_x27_118_);
v___f_123_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_123_, 0, v_t_116_);
lean_closure_set(v___f_123_, 1, v___x_122_);
v___f_124_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_124_, 0, v___x_121_);
lean_closure_set(v___f_124_, 1, v___f_123_);
return v___f_124_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TW_line___redArg___lam__3(lean_object* v_W_125_, lean_object* v_D_126_, lean_object* v_t_127_, lean_object* v_i_128_, lean_object* v_i_x27_129_){
_start:
{
lean_object* v_O_130_; lean_object* v_O_131_; lean_object* v___x_132_; lean_object* v___x_133_; lean_object* v___f_134_; lean_object* v___f_135_; 
v_O_130_ = lean_ctor_get(v_W_125_, 3);
lean_inc(v_O_130_);
lean_dec_ref(v_W_125_);
v_O_131_ = lean_ctor_get(v_D_126_, 3);
lean_inc(v_O_131_);
lean_dec_ref(v_D_126_);
lean_inc(v_i_x27_129_);
lean_inc(v_i_128_);
v___x_132_ = lean_apply_2(v_O_130_, v_i_128_, v_i_x27_129_);
v___x_133_ = lean_apply_2(v_O_131_, v_i_128_, v_i_x27_129_);
v___f_134_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_134_, 0, v_t_127_);
lean_closure_set(v___f_134_, 1, v___x_133_);
v___f_135_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_135_, 0, v___x_132_);
lean_closure_set(v___f_135_, 1, v___f_134_);
return v___f_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TW_line___redArg(lean_object* v_W_136_, lean_object* v_D_137_, lean_object* v_t_138_){
_start:
{
lean_object* v___f_139_; lean_object* v___f_140_; lean_object* v___f_141_; lean_object* v___f_142_; lean_object* v___x_143_; 
lean_inc_n(v_t_138_, 3);
lean_inc_ref_n(v_D_137_, 3);
lean_inc_ref_n(v_W_136_, 3);
v___f_139_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_TW_line___redArg___lam__0), 5, 3);
lean_closure_set(v___f_139_, 0, v_W_136_);
lean_closure_set(v___f_139_, 1, v_D_137_);
lean_closure_set(v___f_139_, 2, v_t_138_);
v___f_140_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_TW_line___redArg___lam__1), 5, 3);
lean_closure_set(v___f_140_, 0, v_W_136_);
lean_closure_set(v___f_140_, 1, v_D_137_);
lean_closure_set(v___f_140_, 2, v_t_138_);
v___f_141_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_TW_line___redArg___lam__2), 5, 3);
lean_closure_set(v___f_141_, 0, v_W_136_);
lean_closure_set(v___f_141_, 1, v_D_137_);
lean_closure_set(v___f_141_, 2, v_t_138_);
v___f_142_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_TW_line___redArg___lam__3), 5, 3);
lean_closure_set(v___f_142_, 0, v_W_136_);
lean_closure_set(v___f_142_, 1, v_D_137_);
lean_closure_set(v___f_142_, 2, v_t_138_);
v___x_143_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_143_, 0, v___f_139_);
lean_ctor_set(v___x_143_, 1, v___f_140_);
lean_ctor_set(v___x_143_, 2, v___f_141_);
lean_ctor_set(v___x_143_, 3, v___f_142_);
return v___x_143_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TW_line(lean_object* v_dh_144_, lean_object* v_m_145_, lean_object* v_W_146_, lean_object* v_D_147_, lean_object* v_t_148_){
_start:
{
lean_object* v___x_149_; 
v___x_149_ = lp_TensorEngine_TensorEngine_Blocks_TW_line___redArg(v_W_146_, v_D_147_, v_t_148_);
return v___x_149_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_TW_line___boxed(lean_object* v_dh_150_, lean_object* v_m_151_, lean_object* v_W_152_, lean_object* v_D_153_, lean_object* v_t_154_){
_start:
{
lean_object* v_res_155_; 
v_res_155_ = lp_TensorEngine_TensorEngine_Blocks_TW_line(v_dh_150_, v_m_151_, v_W_152_, v_D_153_, v_t_154_);
lean_dec(v_m_151_);
lean_dec(v_dh_150_);
return v_res_155_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_HeadGrad(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainAllExec(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainGrad(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_HeadGrad(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainAllExec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
