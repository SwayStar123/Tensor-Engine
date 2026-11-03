// Lean compiler output
// Module: TensorEngine.Proofs.AdamNet.RowCalc
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamNet.Exec public import TensorEngine.Proofs.Programs.Adam.IdealPL public import TensorEngine.Proofs.Programs.Degenerate.FrozenClose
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_scaleLr___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_scaleLr___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_scaleLr___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_scaleLr(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_scaleLr___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_RowCalc_0__TensorEngine_Programs_AdamNet_Net_rowVal__scaleLr_match__1__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_RowCalc_0__TensorEngine_Programs_AdamNet_Net_rowVal__scaleLr_match__1__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_RowCalc_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_RowCalc_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_RowCalc_0__TensorEngine_Programs_AdamNet_Net_initR_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_RowCalc_0__TensorEngine_Programs_AdamNet_Net_initR_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_RowCalc_0__TensorEngine_Programs_AdamNet_Net_fbR_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_RowCalc_0__TensorEngine_Programs_AdamNet_Net_fbR_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_scaleLr___redArg___lam__0(lean_object* v_mlr_1_, lean_object* v_00_u03b7_2_, lean_object* v_k_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___f_5_; 
v___x_4_ = lean_apply_1(v_mlr_1_, v_k_3_);
v___f_5_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_5_, 0, v_00_u03b7_2_);
lean_closure_set(v___f_5_, 1, v___x_4_);
return v___f_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_scaleLr___redArg___lam__1(lean_object* v_vlr_6_, lean_object* v_00_u03b7_7_, lean_object* v_v_8_){
_start:
{
lean_object* v___x_9_; lean_object* v___f_10_; 
v___x_9_ = lean_apply_1(v_vlr_6_, v_v_8_);
v___f_10_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_10_, 0, v_00_u03b7_7_);
lean_closure_set(v___f_10_, 1, v___x_9_);
return v___f_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_scaleLr___redArg(lean_object* v_net_11_, lean_object* v_00_u03b7_12_){
_start:
{
lean_object* v_N_13_; lean_object* v_ins_14_; lean_object* v_mgrad_15_; lean_object* v_vgrad_16_; lean_object* v_vinit_17_; lean_object* v_00_u03b2_u2081_18_; lean_object* v_00_u03b2_u2082_19_; lean_object* v_mlr_20_; lean_object* v_meps_21_; lean_object* v_vlr_22_; lean_object* v_veps_23_; lean_object* v___x_25_; uint8_t v_isShared_26_; uint8_t v_isSharedCheck_32_; 
v_N_13_ = lean_ctor_get(v_net_11_, 0);
v_ins_14_ = lean_ctor_get(v_net_11_, 1);
v_mgrad_15_ = lean_ctor_get(v_net_11_, 2);
v_vgrad_16_ = lean_ctor_get(v_net_11_, 3);
v_vinit_17_ = lean_ctor_get(v_net_11_, 4);
v_00_u03b2_u2081_18_ = lean_ctor_get(v_net_11_, 5);
v_00_u03b2_u2082_19_ = lean_ctor_get(v_net_11_, 6);
v_mlr_20_ = lean_ctor_get(v_net_11_, 7);
v_meps_21_ = lean_ctor_get(v_net_11_, 8);
v_vlr_22_ = lean_ctor_get(v_net_11_, 9);
v_veps_23_ = lean_ctor_get(v_net_11_, 10);
v_isSharedCheck_32_ = !lean_is_exclusive(v_net_11_);
if (v_isSharedCheck_32_ == 0)
{
v___x_25_ = v_net_11_;
v_isShared_26_ = v_isSharedCheck_32_;
goto v_resetjp_24_;
}
else
{
lean_inc(v_veps_23_);
lean_inc(v_vlr_22_);
lean_inc(v_meps_21_);
lean_inc(v_mlr_20_);
lean_inc(v_00_u03b2_u2082_19_);
lean_inc(v_00_u03b2_u2081_18_);
lean_inc(v_vinit_17_);
lean_inc(v_vgrad_16_);
lean_inc(v_mgrad_15_);
lean_inc(v_ins_14_);
lean_inc(v_N_13_);
lean_dec(v_net_11_);
v___x_25_ = lean_box(0);
v_isShared_26_ = v_isSharedCheck_32_;
goto v_resetjp_24_;
}
v_resetjp_24_:
{
lean_object* v___f_27_; lean_object* v___f_28_; lean_object* v___x_30_; 
lean_inc(v_00_u03b7_12_);
v___f_27_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_scaleLr___redArg___lam__0), 3, 2);
lean_closure_set(v___f_27_, 0, v_mlr_20_);
lean_closure_set(v___f_27_, 1, v_00_u03b7_12_);
v___f_28_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_scaleLr___redArg___lam__1), 3, 2);
lean_closure_set(v___f_28_, 0, v_vlr_22_);
lean_closure_set(v___f_28_, 1, v_00_u03b7_12_);
if (v_isShared_26_ == 0)
{
lean_ctor_set(v___x_25_, 9, v___f_28_);
lean_ctor_set(v___x_25_, 7, v___f_27_);
v___x_30_ = v___x_25_;
goto v_reusejp_29_;
}
else
{
lean_object* v_reuseFailAlloc_31_; 
v_reuseFailAlloc_31_ = lean_alloc_ctor(0, 11, 0);
lean_ctor_set(v_reuseFailAlloc_31_, 0, v_N_13_);
lean_ctor_set(v_reuseFailAlloc_31_, 1, v_ins_14_);
lean_ctor_set(v_reuseFailAlloc_31_, 2, v_mgrad_15_);
lean_ctor_set(v_reuseFailAlloc_31_, 3, v_vgrad_16_);
lean_ctor_set(v_reuseFailAlloc_31_, 4, v_vinit_17_);
lean_ctor_set(v_reuseFailAlloc_31_, 5, v_00_u03b2_u2081_18_);
lean_ctor_set(v_reuseFailAlloc_31_, 6, v_00_u03b2_u2082_19_);
lean_ctor_set(v_reuseFailAlloc_31_, 7, v___f_27_);
lean_ctor_set(v_reuseFailAlloc_31_, 8, v_meps_21_);
lean_ctor_set(v_reuseFailAlloc_31_, 9, v___f_28_);
lean_ctor_set(v_reuseFailAlloc_31_, 10, v_veps_23_);
v___x_30_ = v_reuseFailAlloc_31_;
goto v_reusejp_29_;
}
v_reusejp_29_:
{
return v___x_30_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_scaleLr(lean_object* v_Tag_33_, lean_object* v_Mat_34_, lean_object* v_Vec_35_, lean_object* v_inst_36_, lean_object* v_net_37_, lean_object* v_00_u03b7_38_){
_start:
{
lean_object* v_N_39_; lean_object* v_ins_40_; lean_object* v_mgrad_41_; lean_object* v_vgrad_42_; lean_object* v_vinit_43_; lean_object* v_00_u03b2_u2081_44_; lean_object* v_00_u03b2_u2082_45_; lean_object* v_mlr_46_; lean_object* v_meps_47_; lean_object* v_vlr_48_; lean_object* v_veps_49_; lean_object* v___x_51_; uint8_t v_isShared_52_; uint8_t v_isSharedCheck_58_; 
v_N_39_ = lean_ctor_get(v_net_37_, 0);
v_ins_40_ = lean_ctor_get(v_net_37_, 1);
v_mgrad_41_ = lean_ctor_get(v_net_37_, 2);
v_vgrad_42_ = lean_ctor_get(v_net_37_, 3);
v_vinit_43_ = lean_ctor_get(v_net_37_, 4);
v_00_u03b2_u2081_44_ = lean_ctor_get(v_net_37_, 5);
v_00_u03b2_u2082_45_ = lean_ctor_get(v_net_37_, 6);
v_mlr_46_ = lean_ctor_get(v_net_37_, 7);
v_meps_47_ = lean_ctor_get(v_net_37_, 8);
v_vlr_48_ = lean_ctor_get(v_net_37_, 9);
v_veps_49_ = lean_ctor_get(v_net_37_, 10);
v_isSharedCheck_58_ = !lean_is_exclusive(v_net_37_);
if (v_isSharedCheck_58_ == 0)
{
v___x_51_ = v_net_37_;
v_isShared_52_ = v_isSharedCheck_58_;
goto v_resetjp_50_;
}
else
{
lean_inc(v_veps_49_);
lean_inc(v_vlr_48_);
lean_inc(v_meps_47_);
lean_inc(v_mlr_46_);
lean_inc(v_00_u03b2_u2082_45_);
lean_inc(v_00_u03b2_u2081_44_);
lean_inc(v_vinit_43_);
lean_inc(v_vgrad_42_);
lean_inc(v_mgrad_41_);
lean_inc(v_ins_40_);
lean_inc(v_N_39_);
lean_dec(v_net_37_);
v___x_51_ = lean_box(0);
v_isShared_52_ = v_isSharedCheck_58_;
goto v_resetjp_50_;
}
v_resetjp_50_:
{
lean_object* v___f_53_; lean_object* v___f_54_; lean_object* v___x_56_; 
lean_inc(v_00_u03b7_38_);
v___f_53_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_scaleLr___redArg___lam__0), 3, 2);
lean_closure_set(v___f_53_, 0, v_mlr_46_);
lean_closure_set(v___f_53_, 1, v_00_u03b7_38_);
v___f_54_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_scaleLr___redArg___lam__1), 3, 2);
lean_closure_set(v___f_54_, 0, v_vlr_48_);
lean_closure_set(v___f_54_, 1, v_00_u03b7_38_);
if (v_isShared_52_ == 0)
{
lean_ctor_set(v___x_51_, 9, v___f_54_);
lean_ctor_set(v___x_51_, 7, v___f_53_);
v___x_56_ = v___x_51_;
goto v_reusejp_55_;
}
else
{
lean_object* v_reuseFailAlloc_57_; 
v_reuseFailAlloc_57_ = lean_alloc_ctor(0, 11, 0);
lean_ctor_set(v_reuseFailAlloc_57_, 0, v_N_39_);
lean_ctor_set(v_reuseFailAlloc_57_, 1, v_ins_40_);
lean_ctor_set(v_reuseFailAlloc_57_, 2, v_mgrad_41_);
lean_ctor_set(v_reuseFailAlloc_57_, 3, v_vgrad_42_);
lean_ctor_set(v_reuseFailAlloc_57_, 4, v_vinit_43_);
lean_ctor_set(v_reuseFailAlloc_57_, 5, v_00_u03b2_u2081_44_);
lean_ctor_set(v_reuseFailAlloc_57_, 6, v_00_u03b2_u2082_45_);
lean_ctor_set(v_reuseFailAlloc_57_, 7, v___f_53_);
lean_ctor_set(v_reuseFailAlloc_57_, 8, v_meps_47_);
lean_ctor_set(v_reuseFailAlloc_57_, 9, v___f_54_);
lean_ctor_set(v_reuseFailAlloc_57_, 10, v_veps_49_);
v___x_56_ = v_reuseFailAlloc_57_;
goto v_reusejp_55_;
}
v_reusejp_55_:
{
return v___x_56_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_scaleLr___boxed(lean_object* v_Tag_59_, lean_object* v_Mat_60_, lean_object* v_Vec_61_, lean_object* v_inst_62_, lean_object* v_net_63_, lean_object* v_00_u03b7_64_){
_start:
{
lean_object* v_res_65_; 
v_res_65_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_scaleLr(v_Tag_59_, v_Mat_60_, v_Vec_61_, v_inst_62_, v_net_63_, v_00_u03b7_64_);
lean_dec(v_inst_62_);
return v_res_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_RowCalc_0__TensorEngine_Programs_AdamNet_Net_rowVal__scaleLr_match__1__1_splitter___redArg(lean_object* v_x_66_, lean_object* v_h__1_67_, lean_object* v_h__2_68_, lean_object* v_h__3_69_, lean_object* v_h__4_70_){
_start:
{
switch(lean_obj_tag(v_x_66_))
{
case 0:
{
lean_object* v_k_71_; lean_object* v_e_72_; lean_object* v___x_73_; 
lean_dec(v_h__4_70_);
lean_dec(v_h__2_68_);
lean_dec(v_h__1_67_);
v_k_71_ = lean_ctor_get(v_x_66_, 0);
lean_inc(v_k_71_);
v_e_72_ = lean_ctor_get(v_x_66_, 1);
lean_inc_ref(v_e_72_);
lean_dec_ref_known(v_x_66_, 2);
v___x_73_ = lean_apply_2(v_h__3_69_, v_k_71_, v_e_72_);
return v___x_73_;
}
case 1:
{
lean_object* v_k_74_; lean_object* v_e_75_; lean_object* v___x_76_; 
lean_dec(v_h__3_69_);
lean_dec(v_h__2_68_);
lean_dec(v_h__1_67_);
v_k_74_ = lean_ctor_get(v_x_66_, 0);
lean_inc(v_k_74_);
v_e_75_ = lean_ctor_get(v_x_66_, 1);
lean_inc_ref(v_e_75_);
lean_dec_ref_known(v_x_66_, 2);
v___x_76_ = lean_apply_2(v_h__4_70_, v_k_74_, v_e_75_);
return v___x_76_;
}
case 2:
{
lean_object* v_e_77_; lean_object* v___x_78_; 
lean_dec(v_h__4_70_);
lean_dec(v_h__3_69_);
lean_dec(v_h__2_68_);
v_e_77_ = lean_ctor_get(v_x_66_, 0);
lean_inc_ref(v_e_77_);
lean_dec_ref_known(v_x_66_, 1);
v___x_78_ = lean_apply_1(v_h__1_67_, v_e_77_);
return v___x_78_;
}
default: 
{
lean_object* v_e_79_; lean_object* v_e_x27_80_; lean_object* v___x_81_; 
lean_dec(v_h__4_70_);
lean_dec(v_h__3_69_);
lean_dec(v_h__1_67_);
v_e_79_ = lean_ctor_get(v_x_66_, 0);
lean_inc_ref(v_e_79_);
v_e_x27_80_ = lean_ctor_get(v_x_66_, 1);
lean_inc_ref(v_e_x27_80_);
lean_dec_ref_known(v_x_66_, 2);
v___x_81_ = lean_apply_2(v_h__2_68_, v_e_79_, v_e_x27_80_);
return v___x_81_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_RowCalc_0__TensorEngine_Programs_AdamNet_Net_rowVal__scaleLr_match__1__1_splitter(lean_object* v_Tag_82_, lean_object* v_Mat_83_, lean_object* v_Vec_84_, lean_object* v_motive_85_, lean_object* v_x_86_, lean_object* v_h__1_87_, lean_object* v_h__2_88_, lean_object* v_h__3_89_, lean_object* v_h__4_90_){
_start:
{
switch(lean_obj_tag(v_x_86_))
{
case 0:
{
lean_object* v_k_91_; lean_object* v_e_92_; lean_object* v___x_93_; 
lean_dec(v_h__4_90_);
lean_dec(v_h__2_88_);
lean_dec(v_h__1_87_);
v_k_91_ = lean_ctor_get(v_x_86_, 0);
lean_inc(v_k_91_);
v_e_92_ = lean_ctor_get(v_x_86_, 1);
lean_inc_ref(v_e_92_);
lean_dec_ref_known(v_x_86_, 2);
v___x_93_ = lean_apply_2(v_h__3_89_, v_k_91_, v_e_92_);
return v___x_93_;
}
case 1:
{
lean_object* v_k_94_; lean_object* v_e_95_; lean_object* v___x_96_; 
lean_dec(v_h__3_89_);
lean_dec(v_h__2_88_);
lean_dec(v_h__1_87_);
v_k_94_ = lean_ctor_get(v_x_86_, 0);
lean_inc(v_k_94_);
v_e_95_ = lean_ctor_get(v_x_86_, 1);
lean_inc_ref(v_e_95_);
lean_dec_ref_known(v_x_86_, 2);
v___x_96_ = lean_apply_2(v_h__4_90_, v_k_94_, v_e_95_);
return v___x_96_;
}
case 2:
{
lean_object* v_e_97_; lean_object* v___x_98_; 
lean_dec(v_h__4_90_);
lean_dec(v_h__3_89_);
lean_dec(v_h__2_88_);
v_e_97_ = lean_ctor_get(v_x_86_, 0);
lean_inc_ref(v_e_97_);
lean_dec_ref_known(v_x_86_, 1);
v___x_98_ = lean_apply_1(v_h__1_87_, v_e_97_);
return v___x_98_;
}
default: 
{
lean_object* v_e_99_; lean_object* v_e_x27_100_; lean_object* v___x_101_; 
lean_dec(v_h__4_90_);
lean_dec(v_h__3_89_);
lean_dec(v_h__1_87_);
v_e_99_ = lean_ctor_get(v_x_86_, 0);
lean_inc_ref(v_e_99_);
v_e_x27_100_ = lean_ctor_get(v_x_86_, 1);
lean_inc_ref(v_e_x27_100_);
lean_dec_ref_known(v_x_86_, 2);
v___x_101_ = lean_apply_2(v_h__2_88_, v_e_99_, v_e_x27_100_);
return v___x_101_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_RowCalc_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter___redArg(lean_object* v_x_102_, lean_object* v_h__1_103_, lean_object* v_h__2_104_){
_start:
{
if (lean_obj_tag(v_x_102_) == 3)
{
lean_object* v_e_105_; lean_object* v_e_x27_106_; lean_object* v___x_107_; 
lean_dec(v_h__2_104_);
v_e_105_ = lean_ctor_get(v_x_102_, 0);
lean_inc_ref(v_e_105_);
v_e_x27_106_ = lean_ctor_get(v_x_102_, 1);
lean_inc_ref(v_e_x27_106_);
lean_dec_ref_known(v_x_102_, 2);
v___x_107_ = lean_apply_2(v_h__1_103_, v_e_105_, v_e_x27_106_);
return v___x_107_;
}
else
{
lean_object* v___x_108_; 
lean_dec(v_h__1_103_);
v___x_108_ = lean_apply_2(v_h__2_104_, v_x_102_, lean_box(0));
return v___x_108_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_RowCalc_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter(lean_object* v_Tag_109_, lean_object* v_Mat_110_, lean_object* v_Vec_111_, lean_object* v_motive_112_, lean_object* v_x_113_, lean_object* v_h__1_114_, lean_object* v_h__2_115_){
_start:
{
if (lean_obj_tag(v_x_113_) == 3)
{
lean_object* v_e_116_; lean_object* v_e_x27_117_; lean_object* v___x_118_; 
lean_dec(v_h__2_115_);
v_e_116_ = lean_ctor_get(v_x_113_, 0);
lean_inc_ref(v_e_116_);
v_e_x27_117_ = lean_ctor_get(v_x_113_, 1);
lean_inc_ref(v_e_x27_117_);
lean_dec_ref_known(v_x_113_, 2);
v___x_118_ = lean_apply_2(v_h__1_114_, v_e_116_, v_e_x27_117_);
return v___x_118_;
}
else
{
lean_object* v___x_119_; 
lean_dec(v_h__1_114_);
v___x_119_ = lean_apply_2(v_h__2_115_, v_x_113_, lean_box(0));
return v___x_119_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_RowCalc_0__TensorEngine_Programs_AdamNet_Net_initR_match__1_splitter___redArg(lean_object* v_x_120_, lean_object* v_h__1_121_, lean_object* v_h__2_122_){
_start:
{
if (lean_obj_tag(v_x_120_) == 0)
{
lean_object* v___x_123_; lean_object* v___x_124_; 
lean_dec(v_h__1_121_);
v___x_123_ = lean_box(0);
v___x_124_ = lean_apply_1(v_h__2_122_, v___x_123_);
return v___x_124_;
}
else
{
lean_object* v_val_125_; lean_object* v___x_126_; 
lean_dec(v_h__2_122_);
v_val_125_ = lean_ctor_get(v_x_120_, 0);
lean_inc(v_val_125_);
lean_dec_ref_known(v_x_120_, 1);
v___x_126_ = lean_apply_1(v_h__1_121_, v_val_125_);
return v___x_126_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_RowCalc_0__TensorEngine_Programs_AdamNet_Net_initR_match__1_splitter(lean_object* v_motive_127_, lean_object* v_x_128_, lean_object* v_h__1_129_, lean_object* v_h__2_130_){
_start:
{
if (lean_obj_tag(v_x_128_) == 0)
{
lean_object* v___x_131_; lean_object* v___x_132_; 
lean_dec(v_h__1_129_);
v___x_131_ = lean_box(0);
v___x_132_ = lean_apply_1(v_h__2_130_, v___x_131_);
return v___x_132_;
}
else
{
lean_object* v_val_133_; lean_object* v___x_134_; 
lean_dec(v_h__2_130_);
v_val_133_ = lean_ctor_get(v_x_128_, 0);
lean_inc(v_val_133_);
lean_dec_ref_known(v_x_128_, 1);
v___x_134_ = lean_apply_1(v_h__1_129_, v_val_133_);
return v___x_134_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_RowCalc_0__TensorEngine_Programs_AdamNet_Net_fbR_match__1_splitter___redArg(lean_object* v_x_135_, lean_object* v_h__1_136_, lean_object* v_h__2_137_, lean_object* v_h__3_138_){
_start:
{
switch(lean_obj_tag(v_x_135_))
{
case 0:
{
lean_object* v_k_139_; lean_object* v_e_140_; lean_object* v___x_141_; 
lean_dec(v_h__3_138_);
lean_dec(v_h__2_137_);
v_k_139_ = lean_ctor_get(v_x_135_, 0);
lean_inc(v_k_139_);
v_e_140_ = lean_ctor_get(v_x_135_, 1);
lean_inc_ref(v_e_140_);
lean_dec_ref_known(v_x_135_, 2);
v___x_141_ = lean_apply_2(v_h__1_136_, v_k_139_, v_e_140_);
return v___x_141_;
}
case 1:
{
lean_object* v_k_142_; lean_object* v_e_143_; lean_object* v___x_144_; 
lean_dec(v_h__3_138_);
lean_dec(v_h__1_136_);
v_k_142_ = lean_ctor_get(v_x_135_, 0);
lean_inc(v_k_142_);
v_e_143_ = lean_ctor_get(v_x_135_, 1);
lean_inc_ref(v_e_143_);
lean_dec_ref_known(v_x_135_, 2);
v___x_144_ = lean_apply_2(v_h__2_137_, v_k_142_, v_e_143_);
return v___x_144_;
}
default: 
{
lean_object* v___x_145_; 
lean_dec(v_h__2_137_);
lean_dec(v_h__1_136_);
v___x_145_ = lean_apply_3(v_h__3_138_, v_x_135_, lean_box(0), lean_box(0));
return v___x_145_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_RowCalc_0__TensorEngine_Programs_AdamNet_Net_fbR_match__1_splitter(lean_object* v_Tag_146_, lean_object* v_Mat_147_, lean_object* v_Vec_148_, lean_object* v_motive_149_, lean_object* v_x_150_, lean_object* v_h__1_151_, lean_object* v_h__2_152_, lean_object* v_h__3_153_){
_start:
{
switch(lean_obj_tag(v_x_150_))
{
case 0:
{
lean_object* v_k_154_; lean_object* v_e_155_; lean_object* v___x_156_; 
lean_dec(v_h__3_153_);
lean_dec(v_h__2_152_);
v_k_154_ = lean_ctor_get(v_x_150_, 0);
lean_inc(v_k_154_);
v_e_155_ = lean_ctor_get(v_x_150_, 1);
lean_inc_ref(v_e_155_);
lean_dec_ref_known(v_x_150_, 2);
v___x_156_ = lean_apply_2(v_h__1_151_, v_k_154_, v_e_155_);
return v___x_156_;
}
case 1:
{
lean_object* v_k_157_; lean_object* v_e_158_; lean_object* v___x_159_; 
lean_dec(v_h__3_153_);
lean_dec(v_h__1_151_);
v_k_157_ = lean_ctor_get(v_x_150_, 0);
lean_inc(v_k_157_);
v_e_158_ = lean_ctor_get(v_x_150_, 1);
lean_inc_ref(v_e_158_);
lean_dec_ref_known(v_x_150_, 2);
v___x_159_ = lean_apply_2(v_h__2_152_, v_k_157_, v_e_158_);
return v___x_159_;
}
default: 
{
lean_object* v___x_160_; 
lean_dec(v_h__2_152_);
lean_dec(v_h__1_151_);
v___x_160_ = lean_apply_3(v_h__3_153_, v_x_150_, lean_box(0), lean_box(0));
return v___x_160_;
}
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Exec(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_IdealPL(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenClose(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_RowCalc(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Exec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_IdealPL(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenClose(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
