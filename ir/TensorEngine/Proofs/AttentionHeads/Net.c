// Lean compiler output
// Module: TensorEngine.Proofs.AttentionHeads.Net
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import TensorEngine.OpsReal.Attention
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* lp_mathlib_Equiv_symm___redArg(lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0_spec__0_spec__1_spec__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0_spec__0_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0_spec__0___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_nH___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_nH___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_nH(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_nH___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_mergeH___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_mergeH(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_mergeH___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_woCat___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_woCat(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_woCat___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___redArg___lam__3(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_NW_line(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0_spec__0_spec__1_spec__2(lean_object* v_f_1_, lean_object* v_x_2_, lean_object* v_x_3_){
_start:
{
if (lean_obj_tag(v_x_3_) == 0)
{
lean_dec(v_f_1_);
return v_x_2_;
}
else
{
lean_object* v_head_4_; lean_object* v_tail_5_; lean_object* v___x_6_; lean_object* v___f_7_; 
v_head_4_ = lean_ctor_get(v_x_3_, 0);
lean_inc(v_head_4_);
v_tail_5_ = lean_ctor_get(v_x_3_, 1);
lean_inc(v_tail_5_);
lean_dec_ref_known(v_x_3_, 2);
lean_inc(v_f_1_);
v___x_6_ = lean_apply_1(v_f_1_, v_head_4_);
v___f_7_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_7_, 0, v_x_2_);
lean_closure_set(v___f_7_, 1, v___x_6_);
v_x_2_ = v___f_7_;
v_x_3_ = v_tail_5_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0_spec__0_spec__1(lean_object* v_n_9_, lean_object* v_f_10_){
_start:
{
lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; 
v___x_11_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_12_ = l_List_finRange(v_n_9_);
v___x_13_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0_spec__0_spec__1_spec__2(v_f_10_, v___x_11_, v___x_12_);
return v___x_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0_spec__0___lam__0(lean_object* v_w_14_, lean_object* v_x_15_, lean_object* v_j_16_){
_start:
{
lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___f_19_; 
lean_inc(v_j_16_);
v___x_17_ = lean_apply_1(v_w_14_, v_j_16_);
v___x_18_ = lean_apply_1(v_x_15_, v_j_16_);
v___f_19_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_19_, 0, v___x_17_);
lean_closure_set(v___f_19_, 1, v___x_18_);
return v___f_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0_spec__0(lean_object* v_n_20_, lean_object* v_w_21_, lean_object* v_x_22_){
_start:
{
lean_object* v___f_23_; lean_object* v___x_24_; 
v___f_23_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0_spec__0___lam__0), 3, 2);
lean_closure_set(v___f_23_, 0, v_w_21_);
lean_closure_set(v___f_23_, 1, v_x_22_);
v___x_24_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0_spec__0_spec__1(v_n_20_, v___f_23_);
return v___x_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0___redArg(lean_object* v_n_25_, lean_object* v_factor_26_, lean_object* v_w_27_, lean_object* v_x_28_, lean_object* v_i_29_){
_start:
{
lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___f_32_; 
v___x_30_ = lean_apply_1(v_w_27_, v_i_29_);
v___x_31_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0_spec__0(v_n_25_, v___x_30_, v_x_28_);
v___f_32_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_32_, 0, v___x_31_);
lean_closure_set(v___f_32_, 1, v_factor_26_);
return v___f_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_nH___redArg(lean_object* v_d_33_, lean_object* v_n_34_, lean_object* v_W_35_, lean_object* v_x_36_, lean_object* v_p_37_, lean_object* v_a_38_){
_start:
{
lean_object* v_E_39_; lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; 
v_E_39_ = lean_ctor_get(v_W_35_, 0);
lean_inc(v_E_39_);
lean_dec_ref(v_W_35_);
v___x_40_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_41_ = lean_apply_1(v_x_36_, v_p_37_);
v___x_42_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0___redArg(v_d_33_, v___x_40_, v_E_39_, v___x_41_, v_a_38_);
return v___x_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_nH___redArg___boxed(lean_object* v_d_43_, lean_object* v_n_44_, lean_object* v_W_45_, lean_object* v_x_46_, lean_object* v_p_47_, lean_object* v_a_48_){
_start:
{
lean_object* v_res_49_; 
v_res_49_ = lp_TensorEngine_TensorEngine_Programs_Heads_nH___redArg(v_d_43_, v_n_44_, v_W_45_, v_x_46_, v_p_47_, v_a_48_);
lean_dec(v_n_44_);
return v_res_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_nH(lean_object* v_H_50_, lean_object* v_S_51_, lean_object* v_d_52_, lean_object* v_n_53_, lean_object* v_W_54_, lean_object* v_x_55_, lean_object* v_p_56_, lean_object* v_a_57_){
_start:
{
lean_object* v___x_58_; 
v___x_58_ = lp_TensorEngine_TensorEngine_Programs_Heads_nH___redArg(v_d_52_, v_n_53_, v_W_54_, v_x_55_, v_p_56_, v_a_57_);
return v___x_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_nH___boxed(lean_object* v_H_59_, lean_object* v_S_60_, lean_object* v_d_61_, lean_object* v_n_62_, lean_object* v_W_63_, lean_object* v_x_64_, lean_object* v_p_65_, lean_object* v_a_66_){
_start:
{
lean_object* v_res_67_; 
v_res_67_ = lp_TensorEngine_TensorEngine_Programs_Heads_nH(v_H_59_, v_S_60_, v_d_61_, v_n_62_, v_W_63_, v_x_64_, v_p_65_, v_a_66_);
lean_dec(v_n_62_);
lean_dec(v_S_60_);
lean_dec(v_H_59_);
return v_res_67_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0(lean_object* v_m_68_, lean_object* v_n_69_, lean_object* v_factor_70_, lean_object* v_w_71_, lean_object* v_x_72_, lean_object* v_i_73_){
_start:
{
lean_object* v___x_74_; 
v___x_74_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0___redArg(v_n_69_, v_factor_70_, v_w_71_, v_x_72_, v_i_73_);
return v___x_74_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0___boxed(lean_object* v_m_75_, lean_object* v_n_76_, lean_object* v_factor_77_, lean_object* v_w_78_, lean_object* v_x_79_, lean_object* v_i_80_){
_start:
{
lean_object* v_res_81_; 
v_res_81_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Programs_Heads_nH_spec__0(v_m_75_, v_n_76_, v_factor_77_, v_w_78_, v_x_79_, v_i_80_);
lean_dec(v_m_75_);
return v_res_81_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_mergeH___redArg(lean_object* v_n_82_, lean_object* v_A_83_, lean_object* v_j_84_){
_start:
{
lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v_toFun_87_; lean_object* v___x_88_; lean_object* v_fst_89_; lean_object* v_snd_90_; lean_object* v___x_91_; 
v___x_85_ = lp_mathlib_finProdFinEquiv___redArg(v_n_82_);
v___x_86_ = lp_mathlib_Equiv_symm___redArg(v___x_85_);
v_toFun_87_ = lean_ctor_get(v___x_86_, 0);
lean_inc(v_toFun_87_);
lean_dec_ref(v___x_86_);
v___x_88_ = lean_apply_1(v_toFun_87_, v_j_84_);
v_fst_89_ = lean_ctor_get(v___x_88_, 0);
lean_inc(v_fst_89_);
v_snd_90_ = lean_ctor_get(v___x_88_, 1);
lean_inc(v_snd_90_);
lean_dec_ref(v___x_88_);
v___x_91_ = lean_apply_2(v_A_83_, v_fst_89_, v_snd_90_);
return v___x_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_mergeH(lean_object* v_H_92_, lean_object* v_n_93_, lean_object* v_A_94_, lean_object* v_j_95_){
_start:
{
lean_object* v___x_96_; 
v___x_96_ = lp_TensorEngine_TensorEngine_Programs_Heads_mergeH___redArg(v_n_93_, v_A_94_, v_j_95_);
return v___x_96_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_mergeH___boxed(lean_object* v_H_97_, lean_object* v_n_98_, lean_object* v_A_99_, lean_object* v_j_100_){
_start:
{
lean_object* v_res_101_; 
v_res_101_ = lp_TensorEngine_TensorEngine_Programs_Heads_mergeH(v_H_97_, v_n_98_, v_A_99_, v_j_100_);
lean_dec(v_H_97_);
return v_res_101_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_woCat___redArg(lean_object* v_n_102_, lean_object* v_WO_103_, lean_object* v_i_104_, lean_object* v_j_105_){
_start:
{
lean_object* v___x_106_; lean_object* v___x_107_; lean_object* v_toFun_108_; lean_object* v___x_109_; lean_object* v_fst_110_; lean_object* v_snd_111_; lean_object* v___x_112_; 
v___x_106_ = lp_mathlib_finProdFinEquiv___redArg(v_n_102_);
v___x_107_ = lp_mathlib_Equiv_symm___redArg(v___x_106_);
v_toFun_108_ = lean_ctor_get(v___x_107_, 0);
lean_inc(v_toFun_108_);
lean_dec_ref(v___x_107_);
v___x_109_ = lean_apply_1(v_toFun_108_, v_j_105_);
v_fst_110_ = lean_ctor_get(v___x_109_, 0);
lean_inc(v_fst_110_);
v_snd_111_ = lean_ctor_get(v___x_109_, 1);
lean_inc(v_snd_111_);
lean_dec_ref(v___x_109_);
v___x_112_ = lean_apply_3(v_WO_103_, v_fst_110_, v_i_104_, v_snd_111_);
return v___x_112_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_woCat(lean_object* v_H_113_, lean_object* v_n_114_, lean_object* v_WO_115_, lean_object* v_i_116_, lean_object* v_j_117_){
_start:
{
lean_object* v___x_118_; 
v___x_118_ = lp_TensorEngine_TensorEngine_Programs_Heads_woCat___redArg(v_n_114_, v_WO_115_, v_i_116_, v_j_117_);
return v___x_118_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_woCat___boxed(lean_object* v_H_119_, lean_object* v_n_120_, lean_object* v_WO_121_, lean_object* v_i_122_, lean_object* v_j_123_){
_start:
{
lean_object* v_res_124_; 
v_res_124_ = lp_TensorEngine_TensorEngine_Programs_Heads_woCat(v_H_119_, v_n_120_, v_WO_121_, v_i_122_, v_j_123_);
lean_dec(v_H_119_);
return v_res_124_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___redArg___lam__0(lean_object* v_W_125_, lean_object* v_D_126_, lean_object* v_t_127_, lean_object* v_i_128_, lean_object* v_c_129_){
_start:
{
lean_object* v_E_130_; lean_object* v_E_131_; lean_object* v___x_132_; lean_object* v___x_133_; lean_object* v___f_134_; lean_object* v___f_135_; 
v_E_130_ = lean_ctor_get(v_W_125_, 0);
lean_inc(v_E_130_);
lean_dec_ref(v_W_125_);
v_E_131_ = lean_ctor_get(v_D_126_, 0);
lean_inc(v_E_131_);
lean_dec_ref(v_D_126_);
lean_inc(v_c_129_);
lean_inc(v_i_128_);
v___x_132_ = lean_apply_2(v_E_130_, v_i_128_, v_c_129_);
v___x_133_ = lean_apply_2(v_E_131_, v_i_128_, v_c_129_);
v___f_134_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_134_, 0, v_t_127_);
lean_closure_set(v___f_134_, 1, v___x_133_);
v___f_135_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_135_, 0, v___x_132_);
lean_closure_set(v___f_135_, 1, v___f_134_);
return v___f_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___redArg___lam__1(lean_object* v_W_136_, lean_object* v_D_137_, lean_object* v_t_138_, lean_object* v_k_139_, lean_object* v_hd_140_, lean_object* v_i_141_, lean_object* v_j_142_){
_start:
{
lean_object* v_WZ_143_; lean_object* v_WZ_144_; lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v___f_147_; lean_object* v___f_148_; 
v_WZ_143_ = lean_ctor_get(v_W_136_, 1);
lean_inc(v_WZ_143_);
lean_dec_ref(v_W_136_);
v_WZ_144_ = lean_ctor_get(v_D_137_, 1);
lean_inc(v_WZ_144_);
lean_dec_ref(v_D_137_);
lean_inc(v_j_142_);
lean_inc(v_i_141_);
lean_inc(v_hd_140_);
lean_inc(v_k_139_);
v___x_145_ = lean_apply_4(v_WZ_143_, v_k_139_, v_hd_140_, v_i_141_, v_j_142_);
v___x_146_ = lean_apply_4(v_WZ_144_, v_k_139_, v_hd_140_, v_i_141_, v_j_142_);
v___f_147_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_147_, 0, v_t_138_);
lean_closure_set(v___f_147_, 1, v___x_146_);
v___f_148_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_148_, 0, v___x_145_);
lean_closure_set(v___f_148_, 1, v___f_147_);
return v___f_148_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___redArg___lam__2(lean_object* v_W_149_, lean_object* v_D_150_, lean_object* v_t_151_, lean_object* v_hd_152_, lean_object* v_i_153_, lean_object* v_j_154_){
_start:
{
lean_object* v_WO_155_; lean_object* v_WO_156_; lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___f_159_; lean_object* v___f_160_; 
v_WO_155_ = lean_ctor_get(v_W_149_, 2);
lean_inc(v_WO_155_);
lean_dec_ref(v_W_149_);
v_WO_156_ = lean_ctor_get(v_D_150_, 2);
lean_inc(v_WO_156_);
lean_dec_ref(v_D_150_);
lean_inc(v_j_154_);
lean_inc(v_i_153_);
lean_inc(v_hd_152_);
v___x_157_ = lean_apply_3(v_WO_155_, v_hd_152_, v_i_153_, v_j_154_);
v___x_158_ = lean_apply_3(v_WO_156_, v_hd_152_, v_i_153_, v_j_154_);
v___f_159_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_159_, 0, v_t_151_);
lean_closure_set(v___f_159_, 1, v___x_158_);
v___f_160_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_160_, 0, v___x_157_);
lean_closure_set(v___f_160_, 1, v___f_159_);
return v___f_160_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___redArg___lam__3(lean_object* v_W_161_, lean_object* v_D_162_, lean_object* v_t_163_, lean_object* v_i_164_){
_start:
{
lean_object* v_v_165_; lean_object* v_v_166_; lean_object* v___x_167_; lean_object* v___x_168_; lean_object* v___f_169_; lean_object* v___f_170_; 
v_v_165_ = lean_ctor_get(v_W_161_, 3);
lean_inc(v_v_165_);
lean_dec_ref(v_W_161_);
v_v_166_ = lean_ctor_get(v_D_162_, 3);
lean_inc(v_v_166_);
lean_dec_ref(v_D_162_);
lean_inc(v_i_164_);
v___x_167_ = lean_apply_1(v_v_165_, v_i_164_);
v___x_168_ = lean_apply_1(v_v_166_, v_i_164_);
v___f_169_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_169_, 0, v_t_163_);
lean_closure_set(v___f_169_, 1, v___x_168_);
v___f_170_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_170_, 0, v___x_167_);
lean_closure_set(v___f_170_, 1, v___f_169_);
return v___f_170_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___redArg(lean_object* v_W_171_, lean_object* v_D_172_, lean_object* v_t_173_){
_start:
{
lean_object* v___f_174_; lean_object* v___f_175_; lean_object* v___f_176_; lean_object* v___f_177_; lean_object* v___x_178_; 
lean_inc_n(v_t_173_, 3);
lean_inc_ref_n(v_D_172_, 3);
lean_inc_ref_n(v_W_171_, 3);
v___f_174_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___redArg___lam__0), 5, 3);
lean_closure_set(v___f_174_, 0, v_W_171_);
lean_closure_set(v___f_174_, 1, v_D_172_);
lean_closure_set(v___f_174_, 2, v_t_173_);
v___f_175_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___redArg___lam__1), 7, 3);
lean_closure_set(v___f_175_, 0, v_W_171_);
lean_closure_set(v___f_175_, 1, v_D_172_);
lean_closure_set(v___f_175_, 2, v_t_173_);
v___f_176_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___redArg___lam__2), 6, 3);
lean_closure_set(v___f_176_, 0, v_W_171_);
lean_closure_set(v___f_176_, 1, v_D_172_);
lean_closure_set(v___f_176_, 2, v_t_173_);
v___f_177_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___redArg___lam__3), 4, 3);
lean_closure_set(v___f_177_, 0, v_W_171_);
lean_closure_set(v___f_177_, 1, v_D_172_);
lean_closure_set(v___f_177_, 2, v_t_173_);
v___x_178_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_178_, 0, v___f_174_);
lean_ctor_set(v___x_178_, 1, v___f_175_);
lean_ctor_set(v___x_178_, 2, v___f_176_);
lean_ctor_set(v___x_178_, 3, v___f_177_);
return v___x_178_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_NW_line(lean_object* v_H_179_, lean_object* v_d_180_, lean_object* v_n_181_, lean_object* v_W_182_, lean_object* v_D_183_, lean_object* v_t_184_){
_start:
{
lean_object* v___x_185_; 
v___x_185_ = lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___redArg(v_W_182_, v_D_183_, v_t_184_);
return v___x_185_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Heads_NW_line___boxed(lean_object* v_H_186_, lean_object* v_d_187_, lean_object* v_n_188_, lean_object* v_W_189_, lean_object* v_D_190_, lean_object* v_t_191_){
_start:
{
lean_object* v_res_192_; 
v_res_192_ = lp_TensorEngine_TensorEngine_Programs_Heads_NW_line(v_H_186_, v_d_187_, v_n_188_, v_W_189_, v_D_190_, v_t_191_);
lean_dec(v_n_188_);
lean_dec(v_d_187_);
lean_dec(v_H_186_);
return v_res_192_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_OpsReal_Attention(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_Net(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_Real_Sqrt(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_OpsReal_Attention(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
