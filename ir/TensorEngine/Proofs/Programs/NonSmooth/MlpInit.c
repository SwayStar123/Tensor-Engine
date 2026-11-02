// Lean compiler output
// Module: TensorEngine.Proofs.Programs.NonSmooth.MlpInit
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.ActLower.Gaussian public import TensorEngine.Proofs.ElementwiseBasic public import TensorEngine.Proofs.Programs.NonSmooth.MlpDefs public import TensorEngine.Proofs.Programs.NonSmooth.Reg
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_eval_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_eval_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_eval_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_mlpEll_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_mlpEll_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_mlpEll_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_mlpEll_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_eval_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_x_2_, lean_object* v_h__1_3_, lean_object* v_h__2_4_, lean_object* v_h__3_5_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 0:
{
lean_object* v_j_6_; lean_object* v___x_7_; 
lean_dec(v_h__3_5_);
lean_dec(v_h__2_4_);
v_j_6_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_j_6_);
lean_dec_ref_known(v_x_1_, 1);
v___x_7_ = lean_apply_2(v_h__1_3_, v_j_6_, v_x_2_);
return v___x_7_;
}
case 1:
{
lean_object* v_r_8_; lean_object* v_g_9_; lean_object* v_args_10_; lean_object* v___x_11_; 
lean_dec(v_h__3_5_);
lean_dec(v_h__1_3_);
v_r_8_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_r_8_);
v_g_9_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_g_9_);
v_args_10_ = lean_ctor_get(v_x_1_, 2);
lean_inc_ref(v_args_10_);
lean_dec_ref_known(v_x_1_, 3);
v___x_11_ = lean_apply_4(v_h__2_4_, v_r_8_, v_g_9_, v_args_10_, v_x_2_);
return v___x_11_;
}
default: 
{
lean_object* v_00_u03ba_12_; lean_object* v___x_13_; 
lean_dec(v_h__2_4_);
lean_dec(v_h__1_3_);
v_00_u03ba_12_ = lean_ctor_get(v_x_1_, 0);
lean_inc_ref(v_00_u03ba_12_);
lean_dec_ref_known(v_x_1_, 1);
v___x_13_ = lean_apply_2(v_h__3_5_, v_00_u03ba_12_, v_x_2_);
return v___x_13_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_eval_match__1_splitter(lean_object* v_d_14_, lean_object* v_motive_15_, lean_object* v_x_16_, lean_object* v_x_17_, lean_object* v_h__1_18_, lean_object* v_h__2_19_, lean_object* v_h__3_20_){
_start:
{
switch(lean_obj_tag(v_x_16_))
{
case 0:
{
lean_object* v_j_21_; lean_object* v___x_22_; 
lean_dec(v_h__3_20_);
lean_dec(v_h__2_19_);
v_j_21_ = lean_ctor_get(v_x_16_, 0);
lean_inc(v_j_21_);
lean_dec_ref_known(v_x_16_, 1);
v___x_22_ = lean_apply_2(v_h__1_18_, v_j_21_, v_x_17_);
return v___x_22_;
}
case 1:
{
lean_object* v_r_23_; lean_object* v_g_24_; lean_object* v_args_25_; lean_object* v___x_26_; 
lean_dec(v_h__3_20_);
lean_dec(v_h__1_18_);
v_r_23_ = lean_ctor_get(v_x_16_, 0);
lean_inc(v_r_23_);
v_g_24_ = lean_ctor_get(v_x_16_, 1);
lean_inc(v_g_24_);
v_args_25_ = lean_ctor_get(v_x_16_, 2);
lean_inc_ref(v_args_25_);
lean_dec_ref_known(v_x_16_, 3);
v___x_26_ = lean_apply_4(v_h__2_19_, v_r_23_, v_g_24_, v_args_25_, v_x_17_);
return v___x_26_;
}
default: 
{
lean_object* v_00_u03ba_27_; lean_object* v___x_28_; 
lean_dec(v_h__2_19_);
lean_dec(v_h__1_18_);
v_00_u03ba_27_ = lean_ctor_get(v_x_16_, 0);
lean_inc_ref(v_00_u03ba_27_);
lean_dec_ref_known(v_x_16_, 1);
v___x_28_ = lean_apply_2(v_h__3_20_, v_00_u03ba_27_, v_x_17_);
return v___x_28_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_eval_match__1_splitter___boxed(lean_object* v_d_29_, lean_object* v_motive_30_, lean_object* v_x_31_, lean_object* v_x_32_, lean_object* v_h__1_33_, lean_object* v_h__2_34_, lean_object* v_h__3_35_){
_start:
{
lean_object* v_res_36_; 
v_res_36_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_PExpr_eval_match__1_splitter(v_d_29_, v_motive_30_, v_x_31_, v_x_32_, v_h__1_33_, v_h__2_34_, v_h__3_35_);
lean_dec(v_d_29_);
return v_res_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_mlpEll_match__1_splitter___redArg(lean_object* v_x_37_, lean_object* v_h__1_38_, lean_object* v_h__2_39_, lean_object* v_h__3_40_){
_start:
{
lean_object* v_zero_41_; uint8_t v_isZero_42_; 
v_zero_41_ = lean_unsigned_to_nat(0u);
v_isZero_42_ = lean_nat_dec_eq(v_x_37_, v_zero_41_);
if (v_isZero_42_ == 1)
{
lean_object* v___x_43_; lean_object* v___x_44_; 
lean_dec(v_h__3_40_);
lean_dec(v_h__2_39_);
v___x_43_ = lean_box(0);
v___x_44_ = lean_apply_1(v_h__1_38_, v___x_43_);
return v___x_44_;
}
else
{
lean_object* v_one_45_; lean_object* v_n_46_; uint8_t v_isZero_47_; 
lean_dec(v_h__1_38_);
v_one_45_ = lean_unsigned_to_nat(1u);
v_n_46_ = lean_nat_sub(v_x_37_, v_one_45_);
v_isZero_47_ = lean_nat_dec_eq(v_n_46_, v_zero_41_);
if (v_isZero_47_ == 1)
{
lean_object* v___x_48_; lean_object* v___x_49_; 
lean_dec(v_n_46_);
lean_dec(v_h__3_40_);
v___x_48_ = lean_box(0);
v___x_49_ = lean_apply_1(v_h__2_39_, v___x_48_);
return v___x_49_;
}
else
{
lean_object* v_n_50_; lean_object* v___x_51_; 
lean_dec(v_h__2_39_);
v_n_50_ = lean_nat_sub(v_n_46_, v_one_45_);
lean_dec(v_n_46_);
v___x_51_ = lean_apply_1(v_h__3_40_, v_n_50_);
return v___x_51_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_mlpEll_match__1_splitter___redArg___boxed(lean_object* v_x_52_, lean_object* v_h__1_53_, lean_object* v_h__2_54_, lean_object* v_h__3_55_){
_start:
{
lean_object* v_res_56_; 
v_res_56_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_mlpEll_match__1_splitter___redArg(v_x_52_, v_h__1_53_, v_h__2_54_, v_h__3_55_);
lean_dec(v_x_52_);
return v_res_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_mlpEll_match__1_splitter(lean_object* v_motive_57_, lean_object* v_x_58_, lean_object* v_h__1_59_, lean_object* v_h__2_60_, lean_object* v_h__3_61_){
_start:
{
lean_object* v_zero_62_; uint8_t v_isZero_63_; 
v_zero_62_ = lean_unsigned_to_nat(0u);
v_isZero_63_ = lean_nat_dec_eq(v_x_58_, v_zero_62_);
if (v_isZero_63_ == 1)
{
lean_object* v___x_64_; lean_object* v___x_65_; 
lean_dec(v_h__3_61_);
lean_dec(v_h__2_60_);
v___x_64_ = lean_box(0);
v___x_65_ = lean_apply_1(v_h__1_59_, v___x_64_);
return v___x_65_;
}
else
{
lean_object* v_one_66_; lean_object* v_n_67_; uint8_t v_isZero_68_; 
lean_dec(v_h__1_59_);
v_one_66_ = lean_unsigned_to_nat(1u);
v_n_67_ = lean_nat_sub(v_x_58_, v_one_66_);
v_isZero_68_ = lean_nat_dec_eq(v_n_67_, v_zero_62_);
if (v_isZero_68_ == 1)
{
lean_object* v___x_69_; lean_object* v___x_70_; 
lean_dec(v_n_67_);
lean_dec(v_h__3_61_);
v___x_69_ = lean_box(0);
v___x_70_ = lean_apply_1(v_h__2_60_, v___x_69_);
return v___x_70_;
}
else
{
lean_object* v_n_71_; lean_object* v___x_72_; 
lean_dec(v_h__2_60_);
v_n_71_ = lean_nat_sub(v_n_67_, v_one_66_);
lean_dec(v_n_67_);
v___x_72_ = lean_apply_1(v_h__3_61_, v_n_71_);
return v___x_72_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_mlpEll_match__1_splitter___boxed(lean_object* v_motive_73_, lean_object* v_x_74_, lean_object* v_h__1_75_, lean_object* v_h__2_76_, lean_object* v_h__3_77_){
_start:
{
lean_object* v_res_78_; 
v_res_78_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_MlpInit_0__TensorEngine_Programs_GenX_NonSmooth_mlpEll_match__1_splitter(v_motive_73_, v_x_74_, v_h__1_75_, v_h__2_76_, v_h__3_77_);
lean_dec(v_x_74_);
return v_res_78_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ActLower_Gaussian(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ElementwiseBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_MlpDefs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_Reg(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_MlpInit(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_ActLower_Gaussian(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ElementwiseBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_MlpDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_Reg(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
