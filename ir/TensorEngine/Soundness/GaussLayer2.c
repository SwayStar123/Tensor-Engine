// Lean compiler output
// Module: TensorEngine.Soundness.GaussLayer2
// Imports: public import Init public meta import Init public import TensorEngine.Soundness.BackpropStep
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
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Soundness_rowLin___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_trLin___lam__0(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Soundness_trLin___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Soundness_trLin___lam__0, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Soundness_trLin___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Soundness_trLin___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_trLin(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_trLin___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_perp___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_perp(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__4(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__5(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_stepOut(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_useW___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_useW___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_useW___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_useW___redArg___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_useW___redArg___lam__4(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_useW___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_useW(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_trLin___lam__0(lean_object* v_W_1_, lean_object* v_c_2_){
_start:
{
lean_object* v_fst_3_; lean_object* v_snd_4_; lean_object* v___x_6_; uint8_t v_isShared_7_; uint8_t v_isSharedCheck_12_; 
v_fst_3_ = lean_ctor_get(v_c_2_, 0);
v_snd_4_ = lean_ctor_get(v_c_2_, 1);
v_isSharedCheck_12_ = !lean_is_exclusive(v_c_2_);
if (v_isSharedCheck_12_ == 0)
{
v___x_6_ = v_c_2_;
v_isShared_7_ = v_isSharedCheck_12_;
goto v_resetjp_5_;
}
else
{
lean_inc(v_snd_4_);
lean_inc(v_fst_3_);
lean_dec(v_c_2_);
v___x_6_ = lean_box(0);
v_isShared_7_ = v_isSharedCheck_12_;
goto v_resetjp_5_;
}
v_resetjp_5_:
{
lean_object* v___x_9_; 
if (v_isShared_7_ == 0)
{
lean_ctor_set(v___x_6_, 1, v_fst_3_);
lean_ctor_set(v___x_6_, 0, v_snd_4_);
v___x_9_ = v___x_6_;
goto v_reusejp_8_;
}
else
{
lean_object* v_reuseFailAlloc_11_; 
v_reuseFailAlloc_11_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_11_, 0, v_snd_4_);
lean_ctor_set(v_reuseFailAlloc_11_, 1, v_fst_3_);
v___x_9_ = v_reuseFailAlloc_11_;
goto v_reusejp_8_;
}
v_reusejp_8_:
{
lean_object* v___x_10_; 
v___x_10_ = lean_apply_1(v_W_1_, v___x_9_);
return v___x_10_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_trLin(lean_object* v_n_14_){
_start:
{
lean_object* v___f_15_; 
v___f_15_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Soundness_trLin___closed__0));
return v___f_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_trLin___boxed(lean_object* v_n_16_){
_start:
{
lean_object* v_res_17_; 
v_res_17_ = lp_TensorEngine_TensorEngine_Soundness_trLin(v_n_16_);
lean_dec(v_n_16_);
return v_res_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_perp___lam__0(lean_object* v_u_18_, lean_object* v_a_19_, lean_object* v_l_20_){
_start:
{
lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___f_23_; 
lean_inc(v_l_20_);
v___x_21_ = lean_apply_1(v_u_18_, v_l_20_);
v___x_22_ = lean_apply_1(v_a_19_, v_l_20_);
v___f_23_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_23_, 0, v___x_21_);
lean_closure_set(v___f_23_, 1, v___x_22_);
return v___f_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_perp(lean_object* v_n_24_, lean_object* v_u_25_, lean_object* v_a_26_, lean_object* v_j_27_){
_start:
{
lean_object* v___f_28_; lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___x_32_; lean_object* v___f_33_; lean_object* v___f_34_; lean_object* v___f_35_; 
lean_inc(v_a_26_);
lean_inc(v_u_25_);
v___f_28_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_perp___lam__0), 3, 2);
lean_closure_set(v___f_28_, 0, v_u_25_);
lean_closure_set(v___f_28_, 1, v_a_26_);
lean_inc(v_j_27_);
v___x_29_ = lean_apply_1(v_a_26_, v_j_27_);
v___x_30_ = l_List_finRange(v_n_24_);
v___x_31_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_30_, v___f_28_);
v___x_32_ = lean_apply_1(v_u_25_, v_j_27_);
v___f_33_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_33_, 0, v___x_31_);
lean_closure_set(v___f_33_, 1, v___x_32_);
v___f_34_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_34_, 0, v___f_33_);
v___f_35_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_35_, 0, v___x_29_);
lean_closure_set(v___f_35_, 1, v___f_34_);
return v___f_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__0(lean_object* v_p_36_, lean_object* v_Y_37_, lean_object* v_i_38_){
_start:
{
lean_object* v_snd_39_; lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___f_42_; 
v_snd_39_ = lean_ctor_get(v_p_36_, 1);
lean_inc(v_snd_39_);
lean_inc(v_i_38_);
v___x_40_ = lean_apply_1(v_snd_39_, v_i_38_);
v___x_41_ = lean_apply_2(v_Y_37_, v_p_36_, v_i_38_);
v___f_42_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_42_, 0, v___x_40_);
lean_closure_set(v___f_42_, 1, v___x_41_);
return v___f_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__1(lean_object* v_j_43_, lean_object* v_W_u2080_44_, lean_object* v_Y_45_, lean_object* v_p_46_, lean_object* v_i_47_){
_start:
{
lean_object* v___x_48_; lean_object* v___x_49_; lean_object* v___x_50_; lean_object* v___f_51_; 
lean_inc(v_i_47_);
v___x_48_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_48_, 0, v_i_47_);
lean_ctor_set(v___x_48_, 1, v_j_43_);
v___x_49_ = lean_apply_1(v_W_u2080_44_, v___x_48_);
v___x_50_ = lean_apply_2(v_Y_45_, v_p_46_, v_i_47_);
v___f_51_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_51_, 0, v___x_49_);
lean_closure_set(v___f_51_, 1, v___x_50_);
return v___f_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__2(lean_object* v_p_52_, lean_object* v_W_u2080_53_, lean_object* v_Y_54_, lean_object* v_u_55_, lean_object* v_n_56_, lean_object* v___f_57_, lean_object* v_j_58_){
_start:
{
lean_object* v_fst_59_; lean_object* v___f_60_; lean_object* v___x_61_; lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___f_64_; lean_object* v___x_65_; lean_object* v___f_66_; 
v_fst_59_ = lean_ctor_get(v_p_52_, 0);
lean_inc(v_fst_59_);
lean_inc(v_j_58_);
v___f_60_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__1), 5, 4);
lean_closure_set(v___f_60_, 0, v_j_58_);
lean_closure_set(v___f_60_, 1, v_W_u2080_53_);
lean_closure_set(v___f_60_, 2, v_Y_54_);
lean_closure_set(v___f_60_, 3, v_p_52_);
v___x_61_ = lean_apply_2(v_u_55_, v_fst_59_, v_j_58_);
v___x_62_ = l_List_finRange(v_n_56_);
lean_inc(v___x_62_);
v___x_63_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_62_, v___f_57_);
v___f_64_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_64_, 0, v___x_61_);
lean_closure_set(v___f_64_, 1, v___x_63_);
v___x_65_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_62_, v___f_60_);
v___f_66_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_66_, 0, v___f_64_);
lean_closure_set(v___f_66_, 1, v___x_65_);
return v___f_66_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__3(lean_object* v_p_67_, lean_object* v_u_68_, lean_object* v_U_69_, lean_object* v___x_70_, lean_object* v_l_71_){
_start:
{
lean_object* v_fst_72_; lean_object* v___x_73_; lean_object* v___x_74_; lean_object* v___f_75_; 
v_fst_72_ = lean_ctor_get(v_p_67_, 0);
lean_inc(v_fst_72_);
lean_dec_ref(v_p_67_);
lean_inc(v_l_71_);
v___x_73_ = lean_apply_2(v_u_68_, v_fst_72_, v_l_71_);
v___x_74_ = lean_apply_2(v_U_69_, v___x_70_, v_l_71_);
v___f_75_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_75_, 0, v___x_73_);
lean_closure_set(v___f_75_, 1, v___x_74_);
return v___f_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__4(lean_object* v_i_76_, lean_object* v_W_u2080_77_, lean_object* v_U_78_, lean_object* v___x_79_, lean_object* v_j_80_){
_start:
{
lean_object* v___x_81_; lean_object* v___x_82_; lean_object* v___x_83_; lean_object* v___f_84_; 
lean_inc(v_j_80_);
v___x_81_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_81_, 0, v_i_76_);
lean_ctor_set(v___x_81_, 1, v_j_80_);
v___x_82_ = lean_apply_1(v_W_u2080_77_, v___x_81_);
v___x_83_ = lean_apply_2(v_U_78_, v___x_79_, v_j_80_);
v___f_84_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_84_, 0, v___x_82_);
lean_closure_set(v___f_84_, 1, v___x_83_);
return v___f_84_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__5(lean_object* v_p_85_, lean_object* v_W_u2080_86_, lean_object* v_U_87_, lean_object* v___x_88_, lean_object* v_n_89_, lean_object* v___f_90_, lean_object* v_i_91_){
_start:
{
lean_object* v_snd_92_; lean_object* v___f_93_; lean_object* v___x_94_; lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___f_97_; lean_object* v___x_98_; lean_object* v___f_99_; 
v_snd_92_ = lean_ctor_get(v_p_85_, 1);
lean_inc(v_snd_92_);
lean_dec_ref(v_p_85_);
lean_inc(v_i_91_);
v___f_93_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__4), 5, 4);
lean_closure_set(v___f_93_, 0, v_i_91_);
lean_closure_set(v___f_93_, 1, v_W_u2080_86_);
lean_closure_set(v___f_93_, 2, v_U_87_);
lean_closure_set(v___f_93_, 3, v___x_88_);
v___x_94_ = l_List_finRange(v_n_89_);
lean_inc(v___x_94_);
v___x_95_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_94_, v___f_90_);
v___x_96_ = lean_apply_1(v_snd_92_, v_i_91_);
v___f_97_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_97_, 0, v___x_95_);
lean_closure_set(v___f_97_, 1, v___x_96_);
v___x_98_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_94_, v___f_93_);
v___f_99_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_99_, 0, v___f_97_);
lean_closure_set(v___f_99_, 1, v___x_98_);
return v___f_99_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg(lean_object* v_n_100_, lean_object* v_u_101_, lean_object* v_Y_102_, lean_object* v_U_103_, lean_object* v_p_104_, lean_object* v_W_u2080_105_){
_start:
{
lean_object* v___f_106_; lean_object* v_00_u03be_107_; lean_object* v___x_108_; lean_object* v___f_109_; lean_object* v___f_110_; lean_object* v___x_111_; 
lean_inc(v_Y_102_);
lean_inc_ref_n(v_p_104_, 4);
v___f_106_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__0), 3, 2);
lean_closure_set(v___f_106_, 0, v_p_104_);
lean_closure_set(v___f_106_, 1, v_Y_102_);
lean_inc(v_n_100_);
lean_inc(v_u_101_);
lean_inc(v_W_u2080_105_);
v_00_u03be_107_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__2), 7, 6);
lean_closure_set(v_00_u03be_107_, 0, v_p_104_);
lean_closure_set(v_00_u03be_107_, 1, v_W_u2080_105_);
lean_closure_set(v_00_u03be_107_, 2, v_Y_102_);
lean_closure_set(v_00_u03be_107_, 3, v_u_101_);
lean_closure_set(v_00_u03be_107_, 4, v_n_100_);
lean_closure_set(v_00_u03be_107_, 5, v___f_106_);
v___x_108_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_108_, 0, v_p_104_);
lean_ctor_set(v___x_108_, 1, v_00_u03be_107_);
lean_inc_ref_n(v___x_108_, 2);
lean_inc(v_U_103_);
v___f_109_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__3), 5, 4);
lean_closure_set(v___f_109_, 0, v_p_104_);
lean_closure_set(v___f_109_, 1, v_u_101_);
lean_closure_set(v___f_109_, 2, v_U_103_);
lean_closure_set(v___f_109_, 3, v___x_108_);
v___f_110_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg___lam__5), 7, 6);
lean_closure_set(v___f_110_, 0, v_p_104_);
lean_closure_set(v___f_110_, 1, v_W_u2080_105_);
lean_closure_set(v___f_110_, 2, v_U_103_);
lean_closure_set(v___f_110_, 3, v___x_108_);
lean_closure_set(v___f_110_, 4, v_n_100_);
lean_closure_set(v___f_110_, 5, v___f_109_);
v___x_111_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_111_, 0, v___x_108_);
lean_ctor_set(v___x_111_, 1, v___f_110_);
return v___x_111_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_stepOut(lean_object* v_n_112_, lean_object* v_00_u03a9_x27_113_, lean_object* v_u_114_, lean_object* v_Y_115_, lean_object* v_U_116_, lean_object* v_p_117_, lean_object* v_W_u2080_118_){
_start:
{
lean_object* v___x_119_; 
v___x_119_ = lp_TensorEngine_TensorEngine_Soundness_stepOut___redArg(v_n_112_, v_u_114_, v_Y_115_, v_U_116_, v_p_117_, v_W_u2080_118_);
return v___x_119_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_useW___redArg___lam__0(lean_object* v___x_120_, lean_object* v_n_121_, lean_object* v_snd_122_, lean_object* v___y_123_){
_start:
{
lean_object* v___x_124_; 
v___x_124_ = lp_TensorEngine_TensorEngine_Soundness_rowLin___lam__1(v___x_120_, v_n_121_, v_snd_122_, v___y_123_);
return v___x_124_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_useW___redArg___lam__1(lean_object* v_j_125_, lean_object* v_snd_126_, lean_object* v_fst_127_, lean_object* v_G_128_, lean_object* v_Y_129_, lean_object* v_i_130_){
_start:
{
lean_object* v___x_131_; lean_object* v___x_132_; lean_object* v___x_133_; lean_object* v___x_134_; lean_object* v___f_135_; 
lean_inc(v_i_130_);
v___x_131_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_131_, 0, v_i_130_);
lean_ctor_set(v___x_131_, 1, v_j_125_);
v___x_132_ = lean_apply_1(v_snd_126_, v___x_131_);
v___x_133_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_133_, 0, v_fst_127_);
lean_ctor_set(v___x_133_, 1, v_G_128_);
v___x_134_ = lean_apply_2(v_Y_129_, v___x_133_, v_i_130_);
v___f_135_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_135_, 0, v___x_132_);
lean_closure_set(v___f_135_, 1, v___x_134_);
return v___f_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_useW___redArg___lam__2(lean_object* v_snd_136_, lean_object* v_fst_137_, lean_object* v_G_138_, lean_object* v_Y_139_, lean_object* v_n_140_, lean_object* v_j_141_){
_start:
{
lean_object* v___f_142_; lean_object* v___x_143_; lean_object* v___x_144_; 
v___f_142_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_useW___redArg___lam__1), 6, 5);
lean_closure_set(v___f_142_, 0, v_j_141_);
lean_closure_set(v___f_142_, 1, v_snd_136_);
lean_closure_set(v___f_142_, 2, v_fst_137_);
lean_closure_set(v___f_142_, 3, v_G_138_);
lean_closure_set(v___f_142_, 4, v_Y_139_);
v___x_143_ = l_List_finRange(v_n_140_);
v___x_144_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_143_, v___f_142_);
return v___x_144_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_useW___redArg___lam__3(lean_object* v_i_145_, lean_object* v_snd_146_, lean_object* v_U_147_, lean_object* v___x_148_, lean_object* v_j_149_){
_start:
{
lean_object* v___x_150_; lean_object* v___x_151_; lean_object* v___x_152_; lean_object* v___f_153_; 
lean_inc(v_j_149_);
v___x_150_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_150_, 0, v_i_145_);
lean_ctor_set(v___x_150_, 1, v_j_149_);
v___x_151_ = lean_apply_1(v_snd_146_, v___x_150_);
v___x_152_ = lean_apply_2(v_U_147_, v___x_148_, v_j_149_);
v___f_153_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_153_, 0, v___x_151_);
lean_closure_set(v___f_153_, 1, v___x_152_);
return v___f_153_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_useW___redArg___lam__4(lean_object* v_snd_154_, lean_object* v_U_155_, lean_object* v___x_156_, lean_object* v_n_157_, lean_object* v_i_158_){
_start:
{
lean_object* v___f_159_; lean_object* v___x_160_; lean_object* v___x_161_; 
v___f_159_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_useW___redArg___lam__3), 5, 4);
lean_closure_set(v___f_159_, 0, v_i_158_);
lean_closure_set(v___f_159_, 1, v_snd_154_);
lean_closure_set(v___f_159_, 2, v_U_155_);
lean_closure_set(v___f_159_, 3, v___x_156_);
v___x_160_ = l_List_finRange(v_n_157_);
v___x_161_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_160_, v___f_159_);
return v___x_161_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_useW___redArg(lean_object* v_n_162_, lean_object* v_u_163_, lean_object* v_Y_164_, lean_object* v_U_165_, lean_object* v_p_166_){
_start:
{
lean_object* v_fst_167_; lean_object* v_snd_168_; lean_object* v___x_170_; uint8_t v_isShared_171_; uint8_t v_isSharedCheck_181_; 
v_fst_167_ = lean_ctor_get(v_p_166_, 0);
v_snd_168_ = lean_ctor_get(v_p_166_, 1);
v_isSharedCheck_181_ = !lean_is_exclusive(v_p_166_);
if (v_isSharedCheck_181_ == 0)
{
v___x_170_ = v_p_166_;
v_isShared_171_ = v_isSharedCheck_181_;
goto v_resetjp_169_;
}
else
{
lean_inc(v_snd_168_);
lean_inc(v_fst_167_);
lean_dec(v_p_166_);
v___x_170_ = lean_box(0);
v_isShared_171_ = v_isSharedCheck_181_;
goto v_resetjp_169_;
}
v_resetjp_169_:
{
lean_object* v___x_172_; lean_object* v_G_173_; lean_object* v_00_u03be_174_; lean_object* v___x_176_; 
lean_inc_n(v_fst_167_, 2);
v___x_172_ = lean_apply_1(v_u_163_, v_fst_167_);
lean_inc_n(v_snd_168_, 2);
lean_inc_n(v_n_162_, 2);
v_G_173_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_useW___redArg___lam__0), 4, 3);
lean_closure_set(v_G_173_, 0, v___x_172_);
lean_closure_set(v_G_173_, 1, v_n_162_);
lean_closure_set(v_G_173_, 2, v_snd_168_);
lean_inc_ref(v_G_173_);
v_00_u03be_174_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_useW___redArg___lam__2), 6, 5);
lean_closure_set(v_00_u03be_174_, 0, v_snd_168_);
lean_closure_set(v_00_u03be_174_, 1, v_fst_167_);
lean_closure_set(v_00_u03be_174_, 2, v_G_173_);
lean_closure_set(v_00_u03be_174_, 3, v_Y_164_);
lean_closure_set(v_00_u03be_174_, 4, v_n_162_);
if (v_isShared_171_ == 0)
{
lean_ctor_set(v___x_170_, 1, v_G_173_);
v___x_176_ = v___x_170_;
goto v_reusejp_175_;
}
else
{
lean_object* v_reuseFailAlloc_180_; 
v_reuseFailAlloc_180_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_180_, 0, v_fst_167_);
lean_ctor_set(v_reuseFailAlloc_180_, 1, v_G_173_);
v___x_176_ = v_reuseFailAlloc_180_;
goto v_reusejp_175_;
}
v_reusejp_175_:
{
lean_object* v___x_177_; lean_object* v___f_178_; lean_object* v___x_179_; 
v___x_177_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_177_, 0, v___x_176_);
lean_ctor_set(v___x_177_, 1, v_00_u03be_174_);
lean_inc_ref(v___x_177_);
v___f_178_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_useW___redArg___lam__4), 5, 4);
lean_closure_set(v___f_178_, 0, v_snd_168_);
lean_closure_set(v___f_178_, 1, v_U_165_);
lean_closure_set(v___f_178_, 2, v___x_177_);
lean_closure_set(v___f_178_, 3, v_n_162_);
v___x_179_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_179_, 0, v___x_177_);
lean_ctor_set(v___x_179_, 1, v___f_178_);
return v___x_179_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_useW(lean_object* v_n_182_, lean_object* v_00_u03a9_x27_183_, lean_object* v_u_184_, lean_object* v_Y_185_, lean_object* v_U_186_, lean_object* v_p_187_){
_start:
{
lean_object* v___x_188_; 
v___x_188_ = lp_TensorEngine_TensorEngine_Soundness_useW___redArg(v_n_182_, v_u_184_, v_Y_185_, v_U_186_, v_p_187_);
return v___x_188_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_BackpropStep(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_GaussLayer2(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Soundness_BackpropStep(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
