// Lean compiler output
// Module: TensorEngine.Proofs.Programs.NonSmooth.FrozenPW
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.Degenerate.Frozen public import TensorEngine.Proofs.Programs.NonSmooth.MlpInitThm public import TensorEngine.Proofs.Programs.NonSmooth.RankPWThm public import TensorEngine.Proofs.Programs.NonSmooth.Tent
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
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_cstE___redArg(lean_object*);
lean_object* l_Fin_addCases___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_PExpr_subst___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_PExpr_subst___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_PExpr_subst(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_PExpr_subst___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_FrozenPW_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_subst_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_FrozenPW_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_subst_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_FrozenPW_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_subst_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzRow___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzRow___lam__1(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzRow___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzRow___lam__1, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzRow___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzRow___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzRow(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzRow___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzVar___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzVar___lam__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzVar(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_FrozenPW_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_WF_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_FrozenPW_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_WF_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_FrozenPW_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_WF_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_PExpr_subst___redArg(lean_object* v_x_1_, lean_object* v_x_2_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 0:
{
lean_object* v_j_3_; lean_object* v___x_4_; 
v_j_3_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_j_3_);
lean_dec_ref_known(v_x_1_, 1);
v___x_4_ = lean_apply_1(v_x_2_, v_j_3_);
return v___x_4_;
}
case 1:
{
lean_object* v_r_5_; lean_object* v_g_6_; lean_object* v_args_7_; lean_object* v___x_9_; uint8_t v_isShared_10_; uint8_t v_isSharedCheck_15_; 
v_r_5_ = lean_ctor_get(v_x_1_, 0);
v_g_6_ = lean_ctor_get(v_x_1_, 1);
v_args_7_ = lean_ctor_get(v_x_1_, 2);
v_isSharedCheck_15_ = !lean_is_exclusive(v_x_1_);
if (v_isSharedCheck_15_ == 0)
{
v___x_9_ = v_x_1_;
v_isShared_10_ = v_isSharedCheck_15_;
goto v_resetjp_8_;
}
else
{
lean_inc(v_args_7_);
lean_inc(v_g_6_);
lean_inc(v_r_5_);
lean_dec(v_x_1_);
v___x_9_ = lean_box(0);
v_isShared_10_ = v_isSharedCheck_15_;
goto v_resetjp_8_;
}
v_resetjp_8_:
{
lean_object* v___f_11_; lean_object* v___x_13_; 
v___f_11_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_PExpr_subst___redArg___lam__0), 3, 2);
lean_closure_set(v___f_11_, 0, v_args_7_);
lean_closure_set(v___f_11_, 1, v_x_2_);
if (v_isShared_10_ == 0)
{
lean_ctor_set(v___x_9_, 2, v___f_11_);
v___x_13_ = v___x_9_;
goto v_reusejp_12_;
}
else
{
lean_object* v_reuseFailAlloc_14_; 
v_reuseFailAlloc_14_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v_reuseFailAlloc_14_, 0, v_r_5_);
lean_ctor_set(v_reuseFailAlloc_14_, 1, v_g_6_);
lean_ctor_set(v_reuseFailAlloc_14_, 2, v___f_11_);
v___x_13_ = v_reuseFailAlloc_14_;
goto v_reusejp_12_;
}
v_reusejp_12_:
{
return v___x_13_;
}
}
}
default: 
{
lean_object* v_00_u03ba_16_; lean_object* v___x_18_; uint8_t v_isShared_19_; uint8_t v_isSharedCheck_24_; 
v_00_u03ba_16_ = lean_ctor_get(v_x_1_, 0);
v_isSharedCheck_24_ = !lean_is_exclusive(v_x_1_);
if (v_isSharedCheck_24_ == 0)
{
v___x_18_ = v_x_1_;
v_isShared_19_ = v_isSharedCheck_24_;
goto v_resetjp_17_;
}
else
{
lean_inc(v_00_u03ba_16_);
lean_dec(v_x_1_);
v___x_18_ = lean_box(0);
v_isShared_19_ = v_isSharedCheck_24_;
goto v_resetjp_17_;
}
v_resetjp_17_:
{
lean_object* v___x_20_; lean_object* v___x_22_; 
v___x_20_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_PExpr_subst___redArg(v_00_u03ba_16_, v_x_2_);
if (v_isShared_19_ == 0)
{
lean_ctor_set(v___x_18_, 0, v___x_20_);
v___x_22_ = v___x_18_;
goto v_reusejp_21_;
}
else
{
lean_object* v_reuseFailAlloc_23_; 
v_reuseFailAlloc_23_ = lean_alloc_ctor(2, 1, 0);
lean_ctor_set(v_reuseFailAlloc_23_, 0, v___x_20_);
v___x_22_ = v_reuseFailAlloc_23_;
goto v_reusejp_21_;
}
v_reusejp_21_:
{
return v___x_22_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_PExpr_subst___redArg___lam__0(lean_object* v_args_25_, lean_object* v_x_26_, lean_object* v_i_27_){
_start:
{
lean_object* v___x_28_; lean_object* v___x_29_; 
v___x_28_ = lean_apply_1(v_args_25_, v_i_27_);
v___x_29_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_PExpr_subst___redArg(v___x_28_, v_x_26_);
return v___x_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_PExpr_subst(lean_object* v_d_30_, lean_object* v_d_x27_31_, lean_object* v_x_32_, lean_object* v_x_33_){
_start:
{
lean_object* v___x_34_; 
v___x_34_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_PExpr_subst___redArg(v_x_32_, v_x_33_);
return v___x_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_PExpr_subst___boxed(lean_object* v_d_35_, lean_object* v_d_x27_36_, lean_object* v_x_37_, lean_object* v_x_38_){
_start:
{
lean_object* v_res_39_; 
v_res_39_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_PExpr_subst(v_d_35_, v_d_x27_36_, v_x_37_, v_x_38_);
lean_dec(v_d_x27_36_);
lean_dec(v_d_35_);
return v_res_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_FrozenPW_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_subst_match__1_splitter___redArg(lean_object* v_x_40_, lean_object* v_x_41_, lean_object* v_h__1_42_, lean_object* v_h__2_43_, lean_object* v_h__3_44_){
_start:
{
switch(lean_obj_tag(v_x_40_))
{
case 0:
{
lean_object* v_j_45_; lean_object* v___x_46_; 
lean_dec(v_h__3_44_);
lean_dec(v_h__2_43_);
v_j_45_ = lean_ctor_get(v_x_40_, 0);
lean_inc(v_j_45_);
lean_dec_ref_known(v_x_40_, 1);
v___x_46_ = lean_apply_2(v_h__1_42_, v_j_45_, v_x_41_);
return v___x_46_;
}
case 1:
{
lean_object* v_r_47_; lean_object* v_g_48_; lean_object* v_args_49_; lean_object* v___x_50_; 
lean_dec(v_h__3_44_);
lean_dec(v_h__1_42_);
v_r_47_ = lean_ctor_get(v_x_40_, 0);
lean_inc(v_r_47_);
v_g_48_ = lean_ctor_get(v_x_40_, 1);
lean_inc(v_g_48_);
v_args_49_ = lean_ctor_get(v_x_40_, 2);
lean_inc_ref(v_args_49_);
lean_dec_ref_known(v_x_40_, 3);
v___x_50_ = lean_apply_4(v_h__2_43_, v_r_47_, v_g_48_, v_args_49_, v_x_41_);
return v___x_50_;
}
default: 
{
lean_object* v_00_u03ba_51_; lean_object* v___x_52_; 
lean_dec(v_h__2_43_);
lean_dec(v_h__1_42_);
v_00_u03ba_51_ = lean_ctor_get(v_x_40_, 0);
lean_inc_ref(v_00_u03ba_51_);
lean_dec_ref_known(v_x_40_, 1);
v___x_52_ = lean_apply_2(v_h__3_44_, v_00_u03ba_51_, v_x_41_);
return v___x_52_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_FrozenPW_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_subst_match__1_splitter(lean_object* v_d_53_, lean_object* v_d_x27_54_, lean_object* v_motive_55_, lean_object* v_x_56_, lean_object* v_x_57_, lean_object* v_h__1_58_, lean_object* v_h__2_59_, lean_object* v_h__3_60_){
_start:
{
switch(lean_obj_tag(v_x_56_))
{
case 0:
{
lean_object* v_j_61_; lean_object* v___x_62_; 
lean_dec(v_h__3_60_);
lean_dec(v_h__2_59_);
v_j_61_ = lean_ctor_get(v_x_56_, 0);
lean_inc(v_j_61_);
lean_dec_ref_known(v_x_56_, 1);
v___x_62_ = lean_apply_2(v_h__1_58_, v_j_61_, v_x_57_);
return v___x_62_;
}
case 1:
{
lean_object* v_r_63_; lean_object* v_g_64_; lean_object* v_args_65_; lean_object* v___x_66_; 
lean_dec(v_h__3_60_);
lean_dec(v_h__1_58_);
v_r_63_ = lean_ctor_get(v_x_56_, 0);
lean_inc(v_r_63_);
v_g_64_ = lean_ctor_get(v_x_56_, 1);
lean_inc(v_g_64_);
v_args_65_ = lean_ctor_get(v_x_56_, 2);
lean_inc_ref(v_args_65_);
lean_dec_ref_known(v_x_56_, 3);
v___x_66_ = lean_apply_4(v_h__2_59_, v_r_63_, v_g_64_, v_args_65_, v_x_57_);
return v___x_66_;
}
default: 
{
lean_object* v_00_u03ba_67_; lean_object* v___x_68_; 
lean_dec(v_h__2_59_);
lean_dec(v_h__1_58_);
v_00_u03ba_67_ = lean_ctor_get(v_x_56_, 0);
lean_inc_ref(v_00_u03ba_67_);
lean_dec_ref_known(v_x_56_, 1);
v___x_68_ = lean_apply_2(v_h__3_60_, v_00_u03ba_67_, v_x_57_);
return v___x_68_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_FrozenPW_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_subst_match__1_splitter___boxed(lean_object* v_d_69_, lean_object* v_d_x27_70_, lean_object* v_motive_71_, lean_object* v_x_72_, lean_object* v_x_73_, lean_object* v_h__1_74_, lean_object* v_h__2_75_, lean_object* v_h__3_76_){
_start:
{
lean_object* v_res_77_; 
v_res_77_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_FrozenPW_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_subst_match__1_splitter(v_d_69_, v_d_x27_70_, v_motive_71_, v_x_72_, v_x_73_, v_h__1_74_, v_h__2_75_, v_h__3_76_);
lean_dec(v_d_x27_70_);
lean_dec(v_d_69_);
return v_res_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzRow___lam__0(lean_object* v_m_78_, lean_object* v_b_79_){
_start:
{
lean_object* v___x_80_; lean_object* v___x_81_; 
v___x_80_ = lean_apply_1(v_m_78_, v_b_79_);
v___x_81_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_cstE___redArg(v___x_80_);
return v___x_81_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzRow___lam__1(lean_object* v_c_82_){
_start:
{
lean_object* v___x_83_; 
v___x_83_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_83_, 0, v_c_82_);
return v___x_83_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzRow(lean_object* v_a_85_, lean_object* v_m_86_, lean_object* v_i_87_){
_start:
{
lean_object* v___f_88_; lean_object* v___f_89_; lean_object* v___x_90_; 
v___f_88_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzRow___lam__0), 2, 1);
lean_closure_set(v___f_88_, 0, v_m_86_);
v___f_89_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzRow___closed__0));
v___x_90_ = l_Fin_addCases___redArg(v_a_85_, v___f_88_, v___f_89_, v_i_87_);
return v___x_90_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzRow___boxed(lean_object* v_a_91_, lean_object* v_m_92_, lean_object* v_i_93_){
_start:
{
lean_object* v_res_94_; 
v_res_94_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzRow(v_a_91_, v_m_92_, v_i_93_);
lean_dec(v_a_91_);
return v_res_94_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzVar___lam__1(lean_object* v_a_95_, lean_object* v_c_96_){
_start:
{
lean_object* v___x_97_; lean_object* v___x_98_; 
v___x_97_ = lean_nat_add(v_a_95_, v_c_96_);
v___x_98_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_98_, 0, v___x_97_);
return v___x_98_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzVar___lam__1___boxed(lean_object* v_a_99_, lean_object* v_c_100_){
_start:
{
lean_object* v_res_101_; 
v_res_101_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzVar___lam__1(v_a_99_, v_c_100_);
lean_dec(v_c_100_);
lean_dec(v_a_99_);
return v_res_101_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzVar(lean_object* v_a_102_, lean_object* v_m_103_, lean_object* v_i_104_){
_start:
{
lean_object* v___f_105_; lean_object* v___f_106_; lean_object* v___x_107_; 
v___f_105_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzRow___lam__0), 2, 1);
lean_closure_set(v___f_105_, 0, v_m_103_);
lean_inc(v_a_102_);
v___f_106_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_frzVar___lam__1___boxed), 2, 1);
lean_closure_set(v___f_106_, 0, v_a_102_);
v___x_107_ = l_Fin_addCases___redArg(v_a_102_, v___f_105_, v___f_106_, v_i_104_);
lean_dec(v_a_102_);
return v___x_107_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_FrozenPW_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_WF_match__1_splitter___redArg(lean_object* v_x_108_, lean_object* v_h__1_109_, lean_object* v_h__2_110_, lean_object* v_h__3_111_){
_start:
{
switch(lean_obj_tag(v_x_108_))
{
case 0:
{
lean_object* v_j_112_; lean_object* v___x_113_; 
lean_dec(v_h__3_111_);
lean_dec(v_h__2_110_);
v_j_112_ = lean_ctor_get(v_x_108_, 0);
lean_inc(v_j_112_);
lean_dec_ref_known(v_x_108_, 1);
v___x_113_ = lean_apply_1(v_h__1_109_, v_j_112_);
return v___x_113_;
}
case 1:
{
lean_object* v_r_114_; lean_object* v_g_115_; lean_object* v_args_116_; lean_object* v___x_117_; 
lean_dec(v_h__3_111_);
lean_dec(v_h__1_109_);
v_r_114_ = lean_ctor_get(v_x_108_, 0);
lean_inc(v_r_114_);
v_g_115_ = lean_ctor_get(v_x_108_, 1);
lean_inc(v_g_115_);
v_args_116_ = lean_ctor_get(v_x_108_, 2);
lean_inc_ref(v_args_116_);
lean_dec_ref_known(v_x_108_, 3);
v___x_117_ = lean_apply_3(v_h__2_110_, v_r_114_, v_g_115_, v_args_116_);
return v___x_117_;
}
default: 
{
lean_object* v_00_u03ba_118_; lean_object* v___x_119_; 
lean_dec(v_h__2_110_);
lean_dec(v_h__1_109_);
v_00_u03ba_118_ = lean_ctor_get(v_x_108_, 0);
lean_inc_ref(v_00_u03ba_118_);
lean_dec_ref_known(v_x_108_, 1);
v___x_119_ = lean_apply_1(v_h__3_111_, v_00_u03ba_118_);
return v___x_119_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_FrozenPW_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_WF_match__1_splitter(lean_object* v_d_120_, lean_object* v_motive_121_, lean_object* v_x_122_, lean_object* v_h__1_123_, lean_object* v_h__2_124_, lean_object* v_h__3_125_){
_start:
{
switch(lean_obj_tag(v_x_122_))
{
case 0:
{
lean_object* v_j_126_; lean_object* v___x_127_; 
lean_dec(v_h__3_125_);
lean_dec(v_h__2_124_);
v_j_126_ = lean_ctor_get(v_x_122_, 0);
lean_inc(v_j_126_);
lean_dec_ref_known(v_x_122_, 1);
v___x_127_ = lean_apply_1(v_h__1_123_, v_j_126_);
return v___x_127_;
}
case 1:
{
lean_object* v_r_128_; lean_object* v_g_129_; lean_object* v_args_130_; lean_object* v___x_131_; 
lean_dec(v_h__3_125_);
lean_dec(v_h__1_123_);
v_r_128_ = lean_ctor_get(v_x_122_, 0);
lean_inc(v_r_128_);
v_g_129_ = lean_ctor_get(v_x_122_, 1);
lean_inc(v_g_129_);
v_args_130_ = lean_ctor_get(v_x_122_, 2);
lean_inc_ref(v_args_130_);
lean_dec_ref_known(v_x_122_, 3);
v___x_131_ = lean_apply_3(v_h__2_124_, v_r_128_, v_g_129_, v_args_130_);
return v___x_131_;
}
default: 
{
lean_object* v_00_u03ba_132_; lean_object* v___x_133_; 
lean_dec(v_h__2_124_);
lean_dec(v_h__1_123_);
v_00_u03ba_132_ = lean_ctor_get(v_x_122_, 0);
lean_inc_ref(v_00_u03ba_132_);
lean_dec_ref_known(v_x_122_, 1);
v___x_133_ = lean_apply_1(v_h__3_125_, v_00_u03ba_132_);
return v___x_133_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_FrozenPW_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_WF_match__1_splitter___boxed(lean_object* v_d_134_, lean_object* v_motive_135_, lean_object* v_x_136_, lean_object* v_h__1_137_, lean_object* v_h__2_138_, lean_object* v_h__3_139_){
_start:
{
lean_object* v_res_140_; 
v_res_140_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_FrozenPW_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_WF_match__1_splitter(v_d_134_, v_motive_135_, v_x_136_, v_h__1_137_, v_h__2_138_, v_h__3_139_);
lean_dec(v_d_134_);
return v_res_140_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_Frozen(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_MlpInitThm(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_RankPWThm(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_Tent(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_FrozenPW(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_Frozen(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_MlpInitThm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_RankPWThm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_Tent(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
