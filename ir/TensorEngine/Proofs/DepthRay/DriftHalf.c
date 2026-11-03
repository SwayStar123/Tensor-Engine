// Lean compiler output
// Module: TensorEngine.Proofs.DepthRay.DriftHalf
// Imports: public import Init public meta import Init public import Mathlib.Probability.Distributions.Gaussian.Real public import TensorEngine.Proofs.Programs.Gauss public import TensorEngine.Proofs.TrainedRules.WitnessSpace public import TensorEngine.Proofs.Limits.Gaussian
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Multiset_product___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_disjSum___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_filter___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_refl(lean_object*);
lean_object* lp_mathlib_Equiv_prodCongr___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_sumCongr___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(lean_object*, lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_xs_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_xs_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_xs_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_xs_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_bidx___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_bidx___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_bidx(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_bidx___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_row___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_row___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_row(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_row___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_rd___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_rd(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_rd___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_spm___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_spm___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_spm(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_spm___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symIdx___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symIdx___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symIdx___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symIdx(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symIdx___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symSign___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symSign(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symSign___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_bidx_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_bidx_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_bidx_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_frob___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_frob___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_frob(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Tout___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Tout___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Tout(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Trow___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Trow___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Trow(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_xs_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
lean_object* v_zero_4_; uint8_t v_isZero_5_; 
v_zero_4_ = lean_unsigned_to_nat(0u);
v_isZero_5_ = lean_nat_dec_eq(v_x_1_, v_zero_4_);
if (v_isZero_5_ == 1)
{
lean_object* v___x_6_; lean_object* v___x_7_; 
lean_dec(v_h__2_3_);
v___x_6_ = lean_box(0);
v___x_7_ = lean_apply_1(v_h__1_2_, v___x_6_);
return v___x_7_;
}
else
{
lean_object* v_one_8_; lean_object* v_n_9_; lean_object* v___x_10_; 
lean_dec(v_h__1_2_);
v_one_8_ = lean_unsigned_to_nat(1u);
v_n_9_ = lean_nat_sub(v_x_1_, v_one_8_);
v___x_10_ = lean_apply_1(v_h__2_3_, v_n_9_);
return v___x_10_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_xs_match__1_splitter___redArg___boxed(lean_object* v_x_11_, lean_object* v_h__1_12_, lean_object* v_h__2_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_xs_match__1_splitter___redArg(v_x_11_, v_h__1_12_, v_h__2_13_);
lean_dec(v_x_11_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_xs_match__1_splitter(lean_object* v_motive_15_, lean_object* v_x_16_, lean_object* v_h__1_17_, lean_object* v_h__2_18_){
_start:
{
lean_object* v_zero_19_; uint8_t v_isZero_20_; 
v_zero_19_ = lean_unsigned_to_nat(0u);
v_isZero_20_ = lean_nat_dec_eq(v_x_16_, v_zero_19_);
if (v_isZero_20_ == 1)
{
lean_object* v___x_21_; lean_object* v___x_22_; 
lean_dec(v_h__2_18_);
v___x_21_ = lean_box(0);
v___x_22_ = lean_apply_1(v_h__1_17_, v___x_21_);
return v___x_22_;
}
else
{
lean_object* v_one_23_; lean_object* v_n_24_; lean_object* v___x_25_; 
lean_dec(v_h__1_17_);
v_one_23_ = lean_unsigned_to_nat(1u);
v_n_24_ = lean_nat_sub(v_x_16_, v_one_23_);
v___x_25_ = lean_apply_1(v_h__2_18_, v_n_24_);
return v___x_25_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_xs_match__1_splitter___boxed(lean_object* v_motive_26_, lean_object* v_x_27_, lean_object* v_h__1_28_, lean_object* v_h__2_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_xs_match__1_splitter(v_motive_26_, v_x_27_, v_h__1_28_, v_h__2_29_);
lean_dec(v_x_27_);
return v_res_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_bidx___redArg(lean_object* v_L_31_, lean_object* v_x_32_){
_start:
{
if (lean_obj_tag(v_x_32_) == 0)
{
lean_object* v_val_33_; lean_object* v_fst_34_; 
v_val_33_ = lean_ctor_get(v_x_32_, 0);
v_fst_34_ = lean_ctor_get(v_val_33_, 0);
lean_inc(v_fst_34_);
return v_fst_34_;
}
else
{
lean_inc(v_L_31_);
return v_L_31_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_bidx___redArg___boxed(lean_object* v_L_35_, lean_object* v_x_36_){
_start:
{
lean_object* v_res_37_; 
v_res_37_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_bidx___redArg(v_L_35_, v_x_36_);
lean_dec_ref(v_x_36_);
lean_dec(v_L_35_);
return v_res_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_bidx(lean_object* v_n_38_, lean_object* v_L_39_, lean_object* v_x_40_){
_start:
{
lean_object* v___x_41_; 
v___x_41_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_bidx___redArg(v_L_39_, v_x_40_);
return v___x_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_bidx___boxed(lean_object* v_n_42_, lean_object* v_L_43_, lean_object* v_x_44_){
_start:
{
lean_object* v_res_45_; 
v_res_45_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_bidx(v_n_42_, v_L_43_, v_x_44_);
lean_dec_ref(v_x_44_);
lean_dec(v_L_43_);
lean_dec(v_n_42_);
return v_res_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_row___redArg(lean_object* v_x_46_){
_start:
{
if (lean_obj_tag(v_x_46_) == 0)
{
lean_object* v_val_47_; lean_object* v_snd_48_; lean_object* v_fst_49_; 
v_val_47_ = lean_ctor_get(v_x_46_, 0);
v_snd_48_ = lean_ctor_get(v_val_47_, 1);
v_fst_49_ = lean_ctor_get(v_snd_48_, 0);
lean_inc(v_fst_49_);
return v_fst_49_;
}
else
{
lean_object* v_val_50_; 
v_val_50_ = lean_ctor_get(v_x_46_, 0);
lean_inc(v_val_50_);
return v_val_50_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_row___redArg___boxed(lean_object* v_x_51_){
_start:
{
lean_object* v_res_52_; 
v_res_52_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_row___redArg(v_x_51_);
lean_dec_ref(v_x_51_);
return v_res_52_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_row(lean_object* v_n_53_, lean_object* v_L_54_, lean_object* v_x_55_){
_start:
{
lean_object* v___x_56_; 
v___x_56_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_row___redArg(v_x_55_);
return v___x_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_row___boxed(lean_object* v_n_57_, lean_object* v_L_58_, lean_object* v_x_59_){
_start:
{
lean_object* v_res_60_; 
v_res_60_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_row(v_n_57_, v_L_58_, v_x_59_);
lean_dec_ref(v_x_59_);
lean_dec(v_L_58_);
lean_dec(v_n_57_);
return v_res_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_rd___redArg(lean_object* v_00_u03c9_61_, lean_object* v_i_62_){
_start:
{
lean_object* v___x_63_; lean_object* v___x_64_; 
v___x_63_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_63_, 0, v_i_62_);
v___x_64_ = lean_apply_1(v_00_u03c9_61_, v___x_63_);
return v___x_64_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_rd(lean_object* v_n_65_, lean_object* v_L_66_, lean_object* v_00_u03c9_67_, lean_object* v_i_68_){
_start:
{
lean_object* v___x_69_; 
v___x_69_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_rd___redArg(v_00_u03c9_67_, v_i_68_);
return v___x_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_rd___boxed(lean_object* v_n_70_, lean_object* v_L_71_, lean_object* v_00_u03c9_72_, lean_object* v_i_73_){
_start:
{
lean_object* v_res_74_; 
v_res_74_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_rd(v_n_70_, v_L_71_, v_00_u03c9_72_, v_i_73_);
lean_dec(v_L_71_);
lean_dec(v_n_70_);
return v_res_74_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_spm___redArg(lean_object* v_00_u03c4_75_, lean_object* v_d_76_, lean_object* v_i_77_, lean_object* v_k_78_){
_start:
{
lean_object* v_toFun_79_; lean_object* v___x_80_; uint8_t v___x_81_; 
v_toFun_79_ = lean_ctor_get(v_00_u03c4_75_, 0);
lean_inc(v_toFun_79_);
lean_dec_ref(v_00_u03c4_75_);
lean_inc(v_i_77_);
v___x_80_ = lean_apply_1(v_toFun_79_, v_i_77_);
v___x_81_ = lean_nat_dec_eq(v_k_78_, v___x_80_);
lean_dec(v___x_80_);
if (v___x_81_ == 0)
{
lean_object* v___x_82_; 
lean_dec(v_i_77_);
lean_dec(v_d_76_);
v___x_82_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_82_;
}
else
{
lean_object* v___x_83_; 
v___x_83_ = lean_apply_1(v_d_76_, v_i_77_);
return v___x_83_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_spm___redArg___boxed(lean_object* v_00_u03c4_84_, lean_object* v_d_85_, lean_object* v_i_86_, lean_object* v_k_87_){
_start:
{
lean_object* v_res_88_; 
v_res_88_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_spm___redArg(v_00_u03c4_84_, v_d_85_, v_i_86_, v_k_87_);
lean_dec(v_k_87_);
return v_res_88_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_spm(lean_object* v_n_89_, lean_object* v_00_u03c4_90_, lean_object* v_d_91_, lean_object* v_i_92_, lean_object* v_k_93_){
_start:
{
lean_object* v___x_94_; 
v___x_94_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_spm___redArg(v_00_u03c4_90_, v_d_91_, v_i_92_, v_k_93_);
return v___x_94_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_spm___boxed(lean_object* v_n_95_, lean_object* v_00_u03c4_96_, lean_object* v_d_97_, lean_object* v_i_98_, lean_object* v_k_99_){
_start:
{
lean_object* v_res_100_; 
v_res_100_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_spm(v_n_95_, v_00_u03c4_96_, v_d_97_, v_i_98_, v_k_99_);
lean_dec(v_k_99_);
lean_dec(v_n_95_);
return v_res_100_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symIdx___redArg___closed__0(void){
_start:
{
lean_object* v___x_101_; 
v___x_101_ = lp_mathlib_Equiv_refl(lean_box(0));
return v___x_101_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symIdx___redArg(lean_object* v_00_u03c4_102_){
_start:
{
lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; lean_object* v___x_106_; 
v___x_103_ = lean_obj_once(&lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symIdx___redArg___closed__0, &lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symIdx___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symIdx___redArg___closed__0);
lean_inc_ref_n(v_00_u03c4_102_, 2);
v___x_104_ = lp_mathlib_Equiv_prodCongr___redArg(v_00_u03c4_102_, v_00_u03c4_102_);
v___x_105_ = lp_mathlib_Equiv_prodCongr___redArg(v___x_103_, v___x_104_);
v___x_106_ = lp_mathlib_Equiv_sumCongr___redArg(v___x_105_, v_00_u03c4_102_);
return v___x_106_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symIdx(lean_object* v_n_107_, lean_object* v_L_108_, lean_object* v_00_u03c4_109_){
_start:
{
lean_object* v___x_110_; 
v___x_110_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symIdx___redArg(v_00_u03c4_109_);
return v___x_110_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symIdx___boxed(lean_object* v_n_111_, lean_object* v_L_112_, lean_object* v_00_u03c4_113_){
_start:
{
lean_object* v_res_114_; 
v_res_114_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symIdx(v_n_111_, v_L_112_, v_00_u03c4_113_);
lean_dec(v_L_112_);
lean_dec(v_n_111_);
return v_res_114_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symSign___redArg(lean_object* v_d_115_, lean_object* v_x_116_){
_start:
{
if (lean_obj_tag(v_x_116_) == 0)
{
lean_object* v_val_117_; lean_object* v_snd_118_; lean_object* v_fst_119_; lean_object* v_snd_120_; lean_object* v___x_121_; lean_object* v___x_122_; lean_object* v___f_123_; 
v_val_117_ = lean_ctor_get(v_x_116_, 0);
lean_inc(v_val_117_);
lean_dec_ref_known(v_x_116_, 1);
v_snd_118_ = lean_ctor_get(v_val_117_, 1);
lean_inc(v_snd_118_);
lean_dec(v_val_117_);
v_fst_119_ = lean_ctor_get(v_snd_118_, 0);
lean_inc(v_fst_119_);
v_snd_120_ = lean_ctor_get(v_snd_118_, 1);
lean_inc(v_snd_120_);
lean_dec(v_snd_118_);
lean_inc(v_d_115_);
v___x_121_ = lean_apply_1(v_d_115_, v_fst_119_);
v___x_122_ = lean_apply_1(v_d_115_, v_snd_120_);
v___f_123_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_123_, 0, v___x_121_);
lean_closure_set(v___f_123_, 1, v___x_122_);
return v___f_123_;
}
else
{
lean_object* v_val_124_; lean_object* v___x_125_; 
v_val_124_ = lean_ctor_get(v_x_116_, 0);
lean_inc(v_val_124_);
lean_dec_ref_known(v_x_116_, 1);
v___x_125_ = lean_apply_1(v_d_115_, v_val_124_);
return v___x_125_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symSign(lean_object* v_n_126_, lean_object* v_L_127_, lean_object* v_d_128_, lean_object* v_x_129_){
_start:
{
lean_object* v___x_130_; 
v___x_130_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symSign___redArg(v_d_128_, v_x_129_);
return v___x_130_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symSign___boxed(lean_object* v_n_131_, lean_object* v_L_132_, lean_object* v_d_133_, lean_object* v_x_134_){
_start:
{
lean_object* v_res_135_; 
v_res_135_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_symSign(v_n_131_, v_L_132_, v_d_133_, v_x_134_);
lean_dec(v_L_132_);
lean_dec(v_n_131_);
return v_res_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_bidx_match__1_splitter___redArg(lean_object* v_x_136_, lean_object* v_h__1_137_, lean_object* v_h__2_138_){
_start:
{
if (lean_obj_tag(v_x_136_) == 0)
{
lean_object* v_val_139_; lean_object* v___x_140_; 
lean_dec(v_h__2_138_);
v_val_139_ = lean_ctor_get(v_x_136_, 0);
lean_inc(v_val_139_);
lean_dec_ref_known(v_x_136_, 1);
v___x_140_ = lean_apply_1(v_h__1_137_, v_val_139_);
return v___x_140_;
}
else
{
lean_object* v_val_141_; lean_object* v___x_142_; 
lean_dec(v_h__1_137_);
v_val_141_ = lean_ctor_get(v_x_136_, 0);
lean_inc(v_val_141_);
lean_dec_ref_known(v_x_136_, 1);
v___x_142_ = lean_apply_1(v_h__2_138_, v_val_141_);
return v___x_142_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_bidx_match__1_splitter(lean_object* v_n_143_, lean_object* v_L_144_, lean_object* v_motive_145_, lean_object* v_x_146_, lean_object* v_h__1_147_, lean_object* v_h__2_148_){
_start:
{
if (lean_obj_tag(v_x_146_) == 0)
{
lean_object* v_val_149_; lean_object* v___x_150_; 
lean_dec(v_h__2_148_);
v_val_149_ = lean_ctor_get(v_x_146_, 0);
lean_inc(v_val_149_);
lean_dec_ref_known(v_x_146_, 1);
v___x_150_ = lean_apply_1(v_h__1_147_, v_val_149_);
return v___x_150_;
}
else
{
lean_object* v_val_151_; lean_object* v___x_152_; 
lean_dec(v_h__1_147_);
v_val_151_ = lean_ctor_get(v_x_146_, 0);
lean_inc(v_val_151_);
lean_dec_ref_known(v_x_146_, 1);
v___x_152_ = lean_apply_1(v_h__2_148_, v_val_151_);
return v___x_152_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_bidx_match__1_splitter___boxed(lean_object* v_n_153_, lean_object* v_L_154_, lean_object* v_motive_155_, lean_object* v_x_156_, lean_object* v_h__1_157_, lean_object* v_h__2_158_){
_start:
{
lean_object* v_res_159_; 
v_res_159_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_DriftHalf_0__TensorEngine_DepthRay_DriftHalf_bidx_match__1_splitter(v_n_153_, v_L_154_, v_motive_155_, v_x_156_, v_h__1_157_, v_h__2_158_);
lean_dec(v_L_154_);
lean_dec(v_n_153_);
return v_res_159_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip___redArg___closed__0(void){
_start:
{
lean_object* v___x_160_; lean_object* v___f_161_; 
v___x_160_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___f_161_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_161_, 0, v___x_160_);
return v___f_161_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip___redArg(lean_object* v_L_162_, lean_object* v_m_163_, lean_object* v_00_u03c9_164_, lean_object* v_i_165_){
_start:
{
lean_object* v___y_167_; lean_object* v___x_170_; uint8_t v___x_171_; 
v___x_170_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_bidx___redArg(v_L_162_, v_i_165_);
v___x_171_ = lean_nat_dec_eq(v___x_170_, v_m_163_);
lean_dec(v___x_170_);
if (v___x_171_ == 0)
{
lean_object* v___x_172_; 
v___x_172_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___y_167_ = v___x_172_;
goto v___jp_166_;
}
else
{
lean_object* v___f_173_; 
v___f_173_ = lean_obj_once(&lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip___redArg___closed__0, &lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip___redArg___closed__0);
v___y_167_ = v___f_173_;
goto v___jp_166_;
}
v___jp_166_:
{
lean_object* v___x_168_; lean_object* v___f_169_; 
v___x_168_ = lean_apply_1(v_00_u03c9_164_, v_i_165_);
lean_inc(v___y_167_);
v___f_169_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_169_, 0, v___y_167_);
lean_closure_set(v___f_169_, 1, v___x_168_);
return v___f_169_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip___redArg___boxed(lean_object* v_L_174_, lean_object* v_m_175_, lean_object* v_00_u03c9_176_, lean_object* v_i_177_){
_start:
{
lean_object* v_res_178_; 
v_res_178_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip___redArg(v_L_174_, v_m_175_, v_00_u03c9_176_, v_i_177_);
lean_dec(v_m_175_);
lean_dec(v_L_174_);
return v_res_178_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip(lean_object* v_n_179_, lean_object* v_L_180_, lean_object* v_m_181_, lean_object* v_00_u03c9_182_, lean_object* v_i_183_){
_start:
{
lean_object* v___x_184_; 
v___x_184_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip___redArg(v_L_180_, v_m_181_, v_00_u03c9_182_, v_i_183_);
return v___x_184_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip___boxed(lean_object* v_n_185_, lean_object* v_L_186_, lean_object* v_m_187_, lean_object* v_00_u03c9_188_, lean_object* v_i_189_){
_start:
{
lean_object* v_res_190_; 
v_res_190_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_flip(v_n_185_, v_L_186_, v_m_187_, v_00_u03c9_188_, v_i_189_);
lean_dec(v_m_187_);
lean_dec(v_L_186_);
lean_dec(v_n_185_);
return v_res_190_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_frob___lam__0(lean_object* v_A_191_, lean_object* v_i_192_, lean_object* v_k_193_){
_start:
{
lean_object* v___x_194_; lean_object* v___x_195_; lean_object* v___x_196_; 
v___x_194_ = lean_apply_2(v_A_191_, v_i_192_, v_k_193_);
v___x_195_ = lean_unsigned_to_nat(2u);
v___x_196_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_195_, v___x_194_);
return v___x_196_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_frob___lam__1(lean_object* v_A_197_, lean_object* v___x_198_, lean_object* v_i_199_){
_start:
{
lean_object* v___f_200_; lean_object* v___x_201_; 
v___f_200_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_frob___lam__0), 3, 2);
lean_closure_set(v___f_200_, 0, v_A_197_);
lean_closure_set(v___f_200_, 1, v_i_199_);
v___x_201_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_198_, v___f_200_);
return v___x_201_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_frob(lean_object* v_n_202_, lean_object* v_A_203_){
_start:
{
lean_object* v___x_204_; lean_object* v___f_205_; lean_object* v___x_206_; 
v___x_204_ = l_List_finRange(v_n_202_);
lean_inc(v___x_204_);
v___f_205_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_frob___lam__1), 3, 2);
lean_closure_set(v___f_205_, 0, v_A_203_);
lean_closure_set(v___f_205_, 1, v___x_204_);
v___x_206_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_204_, v___f_205_);
return v___x_206_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Tout___lam__0(lean_object* v_L_207_, lean_object* v_l_208_, lean_object* v_a_209_){
_start:
{
lean_object* v___x_210_; uint8_t v___x_211_; 
v___x_210_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_bidx___redArg(v_L_207_, v_a_209_);
v___x_211_ = lean_nat_dec_eq(v___x_210_, v_l_208_);
lean_dec(v___x_210_);
if (v___x_211_ == 0)
{
uint8_t v___x_212_; 
v___x_212_ = 1;
return v___x_212_;
}
else
{
uint8_t v___x_213_; 
v___x_213_ = 0;
return v___x_213_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Tout___lam__0___boxed(lean_object* v_L_214_, lean_object* v_l_215_, lean_object* v_a_216_){
_start:
{
uint8_t v_res_217_; lean_object* v_r_218_; 
v_res_217_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Tout___lam__0(v_L_214_, v_l_215_, v_a_216_);
lean_dec_ref(v_a_216_);
lean_dec(v_l_215_);
lean_dec(v_L_214_);
v_r_218_ = lean_box(v_res_217_);
return v_r_218_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Tout(lean_object* v_n_219_, lean_object* v_L_220_, lean_object* v_l_221_){
_start:
{
lean_object* v___f_222_; lean_object* v___x_223_; lean_object* v___x_224_; lean_object* v___x_225_; lean_object* v___x_226_; lean_object* v___x_227_; lean_object* v___x_228_; 
lean_inc(v_L_220_);
v___f_222_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Tout___lam__0___boxed), 3, 2);
lean_closure_set(v___f_222_, 0, v_L_220_);
lean_closure_set(v___f_222_, 1, v_l_221_);
v___x_223_ = l_List_finRange(v_L_220_);
v___x_224_ = l_List_finRange(v_n_219_);
lean_inc_n(v___x_224_, 2);
v___x_225_ = lp_mathlib_Multiset_product___redArg(v___x_224_, v___x_224_);
v___x_226_ = lp_mathlib_Multiset_product___redArg(v___x_223_, v___x_225_);
v___x_227_ = lp_mathlib_Multiset_disjSum___redArg(v___x_226_, v___x_224_);
v___x_228_ = lp_mathlib_Multiset_filter___redArg(v___f_222_, v___x_227_);
return v___x_228_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Trow___lam__0(lean_object* v_L_229_, lean_object* v_l_230_, lean_object* v_r_231_, lean_object* v_a_232_){
_start:
{
lean_object* v___x_233_; uint8_t v___x_234_; 
v___x_233_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_bidx___redArg(v_L_229_, v_a_232_);
v___x_234_ = lean_nat_dec_eq(v___x_233_, v_l_230_);
lean_dec(v___x_233_);
if (v___x_234_ == 0)
{
uint8_t v___x_235_; 
v___x_235_ = 1;
return v___x_235_;
}
else
{
lean_object* v___x_236_; uint8_t v___x_237_; 
v___x_236_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_row___redArg(v_a_232_);
v___x_237_ = lean_nat_dec_eq(v___x_236_, v_r_231_);
lean_dec(v___x_236_);
return v___x_237_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Trow___lam__0___boxed(lean_object* v_L_238_, lean_object* v_l_239_, lean_object* v_r_240_, lean_object* v_a_241_){
_start:
{
uint8_t v_res_242_; lean_object* v_r_243_; 
v_res_242_ = lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Trow___lam__0(v_L_238_, v_l_239_, v_r_240_, v_a_241_);
lean_dec_ref(v_a_241_);
lean_dec(v_r_240_);
lean_dec(v_l_239_);
lean_dec(v_L_238_);
v_r_243_ = lean_box(v_res_242_);
return v_r_243_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Trow(lean_object* v_n_244_, lean_object* v_L_245_, lean_object* v_l_246_, lean_object* v_r_247_){
_start:
{
lean_object* v___f_248_; lean_object* v___x_249_; lean_object* v___x_250_; lean_object* v___x_251_; lean_object* v___x_252_; lean_object* v___x_253_; lean_object* v___x_254_; 
lean_inc(v_L_245_);
v___f_248_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_DepthRay_DriftHalf_Trow___lam__0___boxed), 4, 3);
lean_closure_set(v___f_248_, 0, v_L_245_);
lean_closure_set(v___f_248_, 1, v_l_246_);
lean_closure_set(v___f_248_, 2, v_r_247_);
v___x_249_ = l_List_finRange(v_L_245_);
v___x_250_ = l_List_finRange(v_n_244_);
lean_inc_n(v___x_250_, 2);
v___x_251_ = lp_mathlib_Multiset_product___redArg(v___x_250_, v___x_250_);
v___x_252_ = lp_mathlib_Multiset_product___redArg(v___x_249_, v___x_251_);
v___x_253_ = lp_mathlib_Multiset_disjSum___redArg(v___x_252_, v___x_250_);
v___x_254_ = lp_mathlib_Multiset_filter___redArg(v___f_248_, v___x_253_);
return v___x_254_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Gauss(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_WitnessSpace(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Limits_Gaussian(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_DriftHalf(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Gauss(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_WitnessSpace(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Limits_Gaussian(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
