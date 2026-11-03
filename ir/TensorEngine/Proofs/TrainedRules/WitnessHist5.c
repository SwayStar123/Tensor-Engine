// Lean compiler output
// Module: TensorEngine.Proofs.TrainedRules.WitnessHist5
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.TrainedRules.WitnessHist3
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Actions_mom1_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Actions_mom1_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Actions_mom1_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Actions_mom1_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Trained_Witness_pt_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Trained_Witness_pt_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Trained_Witness_pt_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Actions_mom1_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Actions_mom1_match__1_splitter___redArg___boxed(lean_object* v_x_11_, lean_object* v_h__1_12_, lean_object* v_h__2_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Actions_mom1_match__1_splitter___redArg(v_x_11_, v_h__1_12_, v_h__2_13_);
lean_dec(v_x_11_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Actions_mom1_match__1_splitter(lean_object* v_motive_15_, lean_object* v_x_16_, lean_object* v_h__1_17_, lean_object* v_h__2_18_){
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Actions_mom1_match__1_splitter___boxed(lean_object* v_motive_26_, lean_object* v_x_27_, lean_object* v_h__1_28_, lean_object* v_h__2_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Actions_mom1_match__1_splitter(v_motive_26_, v_x_27_, v_h__1_28_, v_h__2_29_);
lean_dec(v_x_27_);
return v_res_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Trained_Witness_pt_match__1_splitter___redArg(lean_object* v_s_31_, lean_object* v_h__1_32_, lean_object* v_h__2_33_, lean_object* v_h__3_34_){
_start:
{
if (lean_obj_tag(v_s_31_) == 0)
{
lean_object* v_val_35_; lean_object* v_fst_36_; lean_object* v_snd_37_; lean_object* v___x_38_; 
lean_dec(v_h__3_34_);
lean_dec(v_h__2_33_);
v_val_35_ = lean_ctor_get(v_s_31_, 0);
lean_inc(v_val_35_);
lean_dec_ref_known(v_s_31_, 1);
v_fst_36_ = lean_ctor_get(v_val_35_, 0);
lean_inc(v_fst_36_);
v_snd_37_ = lean_ctor_get(v_val_35_, 1);
lean_inc(v_snd_37_);
lean_dec(v_val_35_);
v___x_38_ = lean_apply_2(v_h__1_32_, v_fst_36_, v_snd_37_);
return v___x_38_;
}
else
{
lean_object* v_val_39_; 
lean_dec(v_h__1_32_);
v_val_39_ = lean_ctor_get(v_s_31_, 0);
lean_inc(v_val_39_);
lean_dec_ref_known(v_s_31_, 1);
if (lean_obj_tag(v_val_39_) == 0)
{
lean_object* v_val_40_; lean_object* v_fst_41_; lean_object* v_snd_42_; lean_object* v___x_43_; 
lean_dec(v_h__3_34_);
v_val_40_ = lean_ctor_get(v_val_39_, 0);
lean_inc(v_val_40_);
lean_dec_ref_known(v_val_39_, 1);
v_fst_41_ = lean_ctor_get(v_val_40_, 0);
lean_inc(v_fst_41_);
v_snd_42_ = lean_ctor_get(v_val_40_, 1);
lean_inc(v_snd_42_);
lean_dec(v_val_40_);
v___x_43_ = lean_apply_2(v_h__2_33_, v_fst_41_, v_snd_42_);
return v___x_43_;
}
else
{
lean_object* v_val_44_; lean_object* v_fst_45_; lean_object* v_snd_46_; lean_object* v___x_47_; 
lean_dec(v_h__2_33_);
v_val_44_ = lean_ctor_get(v_val_39_, 0);
lean_inc(v_val_44_);
lean_dec_ref_known(v_val_39_, 1);
v_fst_45_ = lean_ctor_get(v_val_44_, 0);
lean_inc(v_fst_45_);
v_snd_46_ = lean_ctor_get(v_val_44_, 1);
lean_inc(v_snd_46_);
lean_dec(v_val_44_);
v___x_47_ = lean_apply_2(v_h__3_34_, v_fst_45_, v_snd_46_);
return v___x_47_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Trained_Witness_pt_match__1_splitter(lean_object* v_N_48_, lean_object* v_motive_49_, lean_object* v_s_50_, lean_object* v_h__1_51_, lean_object* v_h__2_52_, lean_object* v_h__3_53_){
_start:
{
if (lean_obj_tag(v_s_50_) == 0)
{
lean_object* v_val_54_; lean_object* v_fst_55_; lean_object* v_snd_56_; lean_object* v___x_57_; 
lean_dec(v_h__3_53_);
lean_dec(v_h__2_52_);
v_val_54_ = lean_ctor_get(v_s_50_, 0);
lean_inc(v_val_54_);
lean_dec_ref_known(v_s_50_, 1);
v_fst_55_ = lean_ctor_get(v_val_54_, 0);
lean_inc(v_fst_55_);
v_snd_56_ = lean_ctor_get(v_val_54_, 1);
lean_inc(v_snd_56_);
lean_dec(v_val_54_);
v___x_57_ = lean_apply_2(v_h__1_51_, v_fst_55_, v_snd_56_);
return v___x_57_;
}
else
{
lean_object* v_val_58_; 
lean_dec(v_h__1_51_);
v_val_58_ = lean_ctor_get(v_s_50_, 0);
lean_inc(v_val_58_);
lean_dec_ref_known(v_s_50_, 1);
if (lean_obj_tag(v_val_58_) == 0)
{
lean_object* v_val_59_; lean_object* v_fst_60_; lean_object* v_snd_61_; lean_object* v___x_62_; 
lean_dec(v_h__3_53_);
v_val_59_ = lean_ctor_get(v_val_58_, 0);
lean_inc(v_val_59_);
lean_dec_ref_known(v_val_58_, 1);
v_fst_60_ = lean_ctor_get(v_val_59_, 0);
lean_inc(v_fst_60_);
v_snd_61_ = lean_ctor_get(v_val_59_, 1);
lean_inc(v_snd_61_);
lean_dec(v_val_59_);
v___x_62_ = lean_apply_2(v_h__2_52_, v_fst_60_, v_snd_61_);
return v___x_62_;
}
else
{
lean_object* v_val_63_; lean_object* v_fst_64_; lean_object* v_snd_65_; lean_object* v___x_66_; 
lean_dec(v_h__2_52_);
v_val_63_ = lean_ctor_get(v_val_58_, 0);
lean_inc(v_val_63_);
lean_dec_ref_known(v_val_58_, 1);
v_fst_64_ = lean_ctor_get(v_val_63_, 0);
lean_inc(v_fst_64_);
v_snd_65_ = lean_ctor_get(v_val_63_, 1);
lean_inc(v_snd_65_);
lean_dec(v_val_63_);
v___x_66_ = lean_apply_2(v_h__3_53_, v_fst_64_, v_snd_65_);
return v___x_66_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Trained_Witness_pt_match__1_splitter___boxed(lean_object* v_N_67_, lean_object* v_motive_68_, lean_object* v_s_69_, lean_object* v_h__1_70_, lean_object* v_h__2_71_, lean_object* v_h__3_72_){
_start:
{
lean_object* v_res_73_; 
v_res_73_ = lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_WitnessHist5_0__TensorEngine_Rules_Trained_Witness_pt_match__1_splitter(v_N_67_, v_motive_68_, v_s_69_, v_h__1_70_, v_h__2_71_, v_h__3_72_);
lean_dec(v_N_67_);
return v_res_73_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_WitnessHist3(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_WitnessHist5(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_WitnessHist3(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
