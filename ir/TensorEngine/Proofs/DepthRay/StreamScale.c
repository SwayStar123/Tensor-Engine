// Lean compiler output
// Module: TensorEngine.Proofs.DepthRay.StreamScale
// Imports: public import Init public meta import Init public import Mathlib.Probability.Independence.Integration public import Mathlib.Probability.Moments.Variance public import TensorEngine.Proofs.Programs.Gauss public import TensorEngine.Proofs.Programs.Stability.Defs public import TensorEngine.Proofs.TrainedRules.WitnessSpace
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
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_TensorEngine_TensorEngine_Programs_blk___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wOf___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wOf___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wOf(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wOf___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_StreamScale_0__TensorEngine_DepthRay_gstream_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_StreamScale_0__TensorEngine_DepthRay_gstream_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_StreamScale_0__TensorEngine_DepthRay_gstream_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_StreamScale_0__TensorEngine_DepthRay_gstream_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_bq___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_bq(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_bq___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wOf___redArg(lean_object* v_M_1_, lean_object* v_Ws_2_, lean_object* v_k_3_, lean_object* v_a_4_, lean_object* v_a_5_){
_start:
{
uint8_t v___x_6_; 
v___x_6_ = lean_nat_dec_lt(v_k_3_, v_M_1_);
if (v___x_6_ == 0)
{
lean_object* v___x_7_; 
lean_dec(v_a_5_);
lean_dec(v_a_4_);
lean_dec(v_k_3_);
lean_dec(v_Ws_2_);
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_7_;
}
else
{
lean_object* v___x_8_; 
v___x_8_ = lp_TensorEngine_TensorEngine_Programs_blk___redArg(v_Ws_2_, v_k_3_, v_a_4_, v_a_5_);
return v___x_8_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wOf___redArg___boxed(lean_object* v_M_9_, lean_object* v_Ws_10_, lean_object* v_k_11_, lean_object* v_a_12_, lean_object* v_a_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine_TensorEngine_DepthRay_wOf___redArg(v_M_9_, v_Ws_10_, v_k_11_, v_a_12_, v_a_13_);
lean_dec(v_M_9_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wOf(lean_object* v_M_15_, lean_object* v_n_16_, lean_object* v_Ws_17_, lean_object* v_k_18_, lean_object* v_a_19_, lean_object* v_a_20_){
_start:
{
lean_object* v___x_21_; 
v___x_21_ = lp_TensorEngine_TensorEngine_DepthRay_wOf___redArg(v_M_15_, v_Ws_17_, v_k_18_, v_a_19_, v_a_20_);
return v___x_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_wOf___boxed(lean_object* v_M_22_, lean_object* v_n_23_, lean_object* v_Ws_24_, lean_object* v_k_25_, lean_object* v_a_26_, lean_object* v_a_27_){
_start:
{
lean_object* v_res_28_; 
v_res_28_ = lp_TensorEngine_TensorEngine_DepthRay_wOf(v_M_22_, v_n_23_, v_Ws_24_, v_k_25_, v_a_26_, v_a_27_);
lean_dec(v_n_23_);
lean_dec(v_M_22_);
return v_res_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_StreamScale_0__TensorEngine_DepthRay_gstream_match__1_splitter___redArg(lean_object* v_x_29_, lean_object* v_h__1_30_, lean_object* v_h__2_31_){
_start:
{
lean_object* v_zero_32_; uint8_t v_isZero_33_; 
v_zero_32_ = lean_unsigned_to_nat(0u);
v_isZero_33_ = lean_nat_dec_eq(v_x_29_, v_zero_32_);
if (v_isZero_33_ == 1)
{
lean_object* v___x_34_; lean_object* v___x_35_; 
lean_dec(v_h__2_31_);
v___x_34_ = lean_box(0);
v___x_35_ = lean_apply_1(v_h__1_30_, v___x_34_);
return v___x_35_;
}
else
{
lean_object* v_one_36_; lean_object* v_n_37_; lean_object* v___x_38_; 
lean_dec(v_h__1_30_);
v_one_36_ = lean_unsigned_to_nat(1u);
v_n_37_ = lean_nat_sub(v_x_29_, v_one_36_);
v___x_38_ = lean_apply_1(v_h__2_31_, v_n_37_);
return v___x_38_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_StreamScale_0__TensorEngine_DepthRay_gstream_match__1_splitter___redArg___boxed(lean_object* v_x_39_, lean_object* v_h__1_40_, lean_object* v_h__2_41_){
_start:
{
lean_object* v_res_42_; 
v_res_42_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_StreamScale_0__TensorEngine_DepthRay_gstream_match__1_splitter___redArg(v_x_39_, v_h__1_40_, v_h__2_41_);
lean_dec(v_x_39_);
return v_res_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_StreamScale_0__TensorEngine_DepthRay_gstream_match__1_splitter(lean_object* v_motive_43_, lean_object* v_x_44_, lean_object* v_h__1_45_, lean_object* v_h__2_46_){
_start:
{
lean_object* v_zero_47_; uint8_t v_isZero_48_; 
v_zero_47_ = lean_unsigned_to_nat(0u);
v_isZero_48_ = lean_nat_dec_eq(v_x_44_, v_zero_47_);
if (v_isZero_48_ == 1)
{
lean_object* v___x_49_; lean_object* v___x_50_; 
lean_dec(v_h__2_46_);
v___x_49_ = lean_box(0);
v___x_50_ = lean_apply_1(v_h__1_45_, v___x_49_);
return v___x_50_;
}
else
{
lean_object* v_one_51_; lean_object* v_n_52_; lean_object* v___x_53_; 
lean_dec(v_h__1_45_);
v_one_51_ = lean_unsigned_to_nat(1u);
v_n_52_ = lean_nat_sub(v_x_44_, v_one_51_);
v___x_53_ = lean_apply_1(v_h__2_46_, v_n_52_);
return v___x_53_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_StreamScale_0__TensorEngine_DepthRay_gstream_match__1_splitter___boxed(lean_object* v_motive_54_, lean_object* v_x_55_, lean_object* v_h__1_56_, lean_object* v_h__2_57_){
_start:
{
lean_object* v_res_58_; 
v_res_58_ = lp_TensorEngine___private_TensorEngine_Proofs_DepthRay_StreamScale_0__TensorEngine_DepthRay_gstream_match__1_splitter(v_motive_54_, v_x_55_, v_h__1_56_, v_h__2_57_);
lean_dec(v_x_55_);
return v_res_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_bq___redArg(lean_object* v_k_59_, lean_object* v_i_60_, lean_object* v_j_61_){
_start:
{
lean_object* v___x_62_; lean_object* v___x_63_; 
v___x_62_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_62_, 0, v_i_60_);
lean_ctor_set(v___x_62_, 1, v_j_61_);
v___x_63_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_63_, 0, v_k_59_);
lean_ctor_set(v___x_63_, 1, v___x_62_);
return v___x_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_bq(lean_object* v_L_64_, lean_object* v_n_65_, lean_object* v_k_66_, lean_object* v_hk_67_, lean_object* v_i_68_, lean_object* v_j_69_){
_start:
{
lean_object* v___x_70_; lean_object* v___x_71_; 
v___x_70_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_70_, 0, v_i_68_);
lean_ctor_set(v___x_70_, 1, v_j_69_);
v___x_71_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_71_, 0, v_k_66_);
lean_ctor_set(v___x_71_, 1, v___x_70_);
return v___x_71_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_bq___boxed(lean_object* v_L_72_, lean_object* v_n_73_, lean_object* v_k_74_, lean_object* v_hk_75_, lean_object* v_i_76_, lean_object* v_j_77_){
_start:
{
lean_object* v_res_78_; 
v_res_78_ = lp_TensorEngine_TensorEngine_DepthRay_bq(v_L_72_, v_n_73_, v_k_74_, v_hk_75_, v_i_76_, v_j_77_);
lean_dec(v_n_73_);
lean_dec(v_L_72_);
return v_res_78_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Integration(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Variance(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Gauss(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Defs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_WitnessSpace(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_StreamScale(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Independence_Integration(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_Variance(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Gauss(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_WitnessSpace(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
