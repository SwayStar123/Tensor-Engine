// Lean compiler output
// Module: TensorEngine.Proofs.DepthRay.Sphere
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.DepthRay.Basic public import TensorEngine.Proofs.DepthRay.OpBounds public import TensorEngine.Proofs.TrainedStack.MlpSub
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1259013419____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_Sphere_0__TensorEngine_DepthRay_ngptStream_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_Sphere_0__TensorEngine_DepthRay_ngptStream_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_Sphere_0__TensorEngine_DepthRay_ngptStream_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_Sphere_0__TensorEngine_DepthRay_ngptStream_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu___at___00TensorEngine_DepthRay_ngptMlp_spec__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0_spec__1_spec__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3_spec__6___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3_spec__6(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3_spec__6___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_ngptMlp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_Sphere_0__TensorEngine_DepthRay_ngptStream_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_Sphere_0__TensorEngine_DepthRay_ngptStream_match__1_splitter___redArg___boxed(lean_object* v_x_11_, lean_object* v_h__1_12_, lean_object* v_h__2_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_Sphere_0__TensorEngine_DepthRay_ngptStream_match__1_splitter___redArg(v_x_11_, v_h__1_12_, v_h__2_13_);
lean_dec(v_x_11_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_Sphere_0__TensorEngine_DepthRay_ngptStream_match__1_splitter(lean_object* v_motive_15_, lean_object* v_x_16_, lean_object* v_h__1_17_, lean_object* v_h__2_18_){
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_Sphere_0__TensorEngine_DepthRay_ngptStream_match__1_splitter___boxed(lean_object* v_motive_26_, lean_object* v_x_27_, lean_object* v_h__1_28_, lean_object* v_h__2_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_Sphere_0__TensorEngine_DepthRay_ngptStream_match__1_splitter(v_motive_26_, v_x_27_, v_h__1_28_, v_h__2_29_);
lean_dec(v_x_27_);
return v_res_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu___at___00TensorEngine_DepthRay_ngptMlp_spec__1(lean_object* v_x_31_){
_start:
{
lean_object* v___x_32_; lean_object* v___f_33_; 
v___x_32_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___f_33_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1259013419____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_33_, 0, v_x_31_);
lean_closure_set(v___f_33_, 1, v___x_32_);
return v___f_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0_spec__1_spec__3(lean_object* v_f_34_, lean_object* v_x_35_, lean_object* v_x_36_){
_start:
{
if (lean_obj_tag(v_x_36_) == 0)
{
lean_dec(v_f_34_);
return v_x_35_;
}
else
{
lean_object* v_head_37_; lean_object* v_tail_38_; lean_object* v___x_39_; lean_object* v___f_40_; 
v_head_37_ = lean_ctor_get(v_x_36_, 0);
lean_inc(v_head_37_);
v_tail_38_ = lean_ctor_get(v_x_36_, 1);
lean_inc(v_tail_38_);
lean_dec_ref_known(v_x_36_, 2);
lean_inc(v_f_34_);
v___x_39_ = lean_apply_1(v_f_34_, v_head_37_);
v___f_40_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_40_, 0, v_x_35_);
lean_closure_set(v___f_40_, 1, v___x_39_);
v_x_35_ = v___f_40_;
v_x_36_ = v_tail_38_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0_spec__1(lean_object* v_n_42_, lean_object* v_f_43_){
_start:
{
lean_object* v___x_44_; lean_object* v___x_45_; lean_object* v___x_46_; 
v___x_44_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_45_ = l_List_finRange(v_n_42_);
v___x_46_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0_spec__1_spec__3(v_f_43_, v___x_44_, v___x_45_);
return v___x_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0___lam__0(lean_object* v_w_47_, lean_object* v_x_48_, lean_object* v_j_49_){
_start:
{
lean_object* v___x_50_; lean_object* v___x_51_; lean_object* v___f_52_; 
lean_inc(v_j_49_);
v___x_50_ = lean_apply_1(v_w_47_, v_j_49_);
v___x_51_ = lean_apply_1(v_x_48_, v_j_49_);
v___f_52_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_52_, 0, v___x_50_);
lean_closure_set(v___f_52_, 1, v___x_51_);
return v___f_52_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0(lean_object* v_n_53_, lean_object* v_w_54_, lean_object* v_x_55_){
_start:
{
lean_object* v___f_56_; lean_object* v___x_57_; 
v___f_56_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0___lam__0), 3, 2);
lean_closure_set(v___f_56_, 0, v_w_54_);
lean_closure_set(v___f_56_, 1, v_x_55_);
v___x_57_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0_spec__1(v_n_53_, v___f_56_);
return v___x_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___redArg(lean_object* v_n_58_, lean_object* v_factor_59_, lean_object* v_w_60_, lean_object* v_x_61_, lean_object* v_i_62_){
_start:
{
lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___f_65_; 
v___x_63_ = lean_apply_1(v_w_60_, v_i_62_);
v___x_64_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0(v_n_58_, v___x_63_, v_x_61_);
v___f_65_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_65_, 0, v___x_64_);
lean_closure_set(v___f_65_, 1, v_factor_59_);
return v___f_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0(lean_object* v_m_66_, lean_object* v_n_67_, lean_object* v_factor_68_, lean_object* v_w_69_, lean_object* v_x_70_, lean_object* v_i_71_){
_start:
{
lean_object* v___x_72_; 
v___x_72_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___redArg(v_n_67_, v_factor_68_, v_w_69_, v_x_70_, v_i_71_);
return v___x_72_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___boxed(lean_object* v_m_73_, lean_object* v_n_74_, lean_object* v_factor_75_, lean_object* v_w_76_, lean_object* v_x_77_, lean_object* v_i_78_){
_start:
{
lean_object* v_res_79_; 
v_res_79_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0(v_m_73_, v_n_74_, v_factor_75_, v_w_76_, v_x_77_, v_i_78_);
lean_dec(v_m_73_);
return v_res_79_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3_spec__6___lam__0(lean_object* v_w_80_, lean_object* v_n_81_, lean_object* v_ka_82_, lean_object* v_Wa_83_, lean_object* v_x_84_, lean_object* v_j_85_){
_start:
{
lean_object* v___x_86_; lean_object* v___x_87_; lean_object* v___x_88_; lean_object* v___f_89_; 
lean_inc(v_j_85_);
v___x_86_ = lean_apply_1(v_w_80_, v_j_85_);
v___x_87_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___redArg(v_n_81_, v_ka_82_, v_Wa_83_, v_x_84_, v_j_85_);
v___x_88_ = lp_TensorEngine_TensorEngine_Ops_relu___at___00TensorEngine_DepthRay_ngptMlp_spec__1(v___x_87_);
v___f_89_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_89_, 0, v___x_86_);
lean_closure_set(v___f_89_, 1, v___x_88_);
return v___f_89_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3_spec__6(lean_object* v_m_90_, lean_object* v_n_91_, lean_object* v_ka_92_, lean_object* v_Wa_93_, lean_object* v_x_94_, lean_object* v_n_95_, lean_object* v_w_96_){
_start:
{
lean_object* v___f_97_; lean_object* v___x_98_; 
v___f_97_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3_spec__6___lam__0), 6, 5);
lean_closure_set(v___f_97_, 0, v_w_96_);
lean_closure_set(v___f_97_, 1, v_n_91_);
lean_closure_set(v___f_97_, 2, v_ka_92_);
lean_closure_set(v___f_97_, 3, v_Wa_93_);
lean_closure_set(v___f_97_, 4, v_x_94_);
v___x_98_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0_spec__1(v_n_95_, v___f_97_);
return v___x_98_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3_spec__6___boxed(lean_object* v_m_99_, lean_object* v_n_100_, lean_object* v_ka_101_, lean_object* v_Wa_102_, lean_object* v_x_103_, lean_object* v_n_104_, lean_object* v_w_105_){
_start:
{
lean_object* v_res_106_; 
v_res_106_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3_spec__6(v_m_99_, v_n_100_, v_ka_101_, v_Wa_102_, v_x_103_, v_n_104_, v_w_105_);
lean_dec(v_m_99_);
return v_res_106_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3___redArg(lean_object* v_Wb_107_, lean_object* v_m_108_, lean_object* v_n_109_, lean_object* v_ka_110_, lean_object* v_Wa_111_, lean_object* v_x_112_, lean_object* v_n_113_, lean_object* v_factor_114_, lean_object* v_i_115_){
_start:
{
lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___f_118_; 
v___x_116_ = lean_apply_1(v_Wb_107_, v_i_115_);
v___x_117_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0_spec__0___at___00TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3_spec__6(v_m_108_, v_n_109_, v_ka_110_, v_Wa_111_, v_x_112_, v_n_113_, v___x_116_);
v___f_118_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_118_, 0, v___x_117_);
lean_closure_set(v___f_118_, 1, v_factor_114_);
return v___f_118_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3___redArg___boxed(lean_object* v_Wb_119_, lean_object* v_m_120_, lean_object* v_n_121_, lean_object* v_ka_122_, lean_object* v_Wa_123_, lean_object* v_x_124_, lean_object* v_n_125_, lean_object* v_factor_126_, lean_object* v_i_127_){
_start:
{
lean_object* v_res_128_; 
v_res_128_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3___redArg(v_Wb_119_, v_m_120_, v_n_121_, v_ka_122_, v_Wa_123_, v_x_124_, v_n_125_, v_factor_126_, v_i_127_);
lean_dec(v_m_120_);
return v_res_128_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_ngptMlp(lean_object* v_n_129_, lean_object* v_m_130_, lean_object* v_ka_131_, lean_object* v_kb_132_, lean_object* v_Wa_133_, lean_object* v_Wb_134_, lean_object* v_x_135_, lean_object* v_a_136_){
_start:
{
lean_object* v___x_137_; 
lean_inc(v_m_130_);
v___x_137_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3___redArg(v_Wb_134_, v_m_130_, v_n_129_, v_ka_131_, v_Wa_133_, v_x_135_, v_m_130_, v_kb_132_, v_a_136_);
lean_dec(v_m_130_);
return v___x_137_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3(lean_object* v_Wb_138_, lean_object* v_m_139_, lean_object* v_n_140_, lean_object* v_ka_141_, lean_object* v_Wa_142_, lean_object* v_x_143_, lean_object* v_m_144_, lean_object* v_n_145_, lean_object* v_factor_146_, lean_object* v_i_147_){
_start:
{
lean_object* v___x_148_; 
v___x_148_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3___redArg(v_Wb_138_, v_m_139_, v_n_140_, v_ka_141_, v_Wa_142_, v_x_143_, v_n_145_, v_factor_146_, v_i_147_);
return v___x_148_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3___boxed(lean_object* v_Wb_149_, lean_object* v_m_150_, lean_object* v_n_151_, lean_object* v_ka_152_, lean_object* v_Wa_153_, lean_object* v_x_154_, lean_object* v_m_155_, lean_object* v_n_156_, lean_object* v_factor_157_, lean_object* v_i_158_){
_start:
{
lean_object* v_res_159_; 
v_res_159_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_DepthRay_ngptMlp_spec__0___at___00TensorEngine_DepthRay_ngptMlp_spec__3(v_Wb_149_, v_m_150_, v_n_151_, v_ka_152_, v_Wa_153_, v_x_154_, v_m_155_, v_n_156_, v_factor_157_, v_i_158_);
lean_dec(v_m_155_);
lean_dec(v_m_150_);
return v_res_159_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_OpBounds(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_MlpSub(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Sphere(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_OpBounds(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedStack_MlpSub(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
