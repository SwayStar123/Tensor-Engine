// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.TrainWit
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Blocks.AttnWitness public import TensorEngine.Proofs.Blocks.Train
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
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lean_nat_sub(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twCol(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twCol___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twO(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twO___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twColF___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twColF___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twColF(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twColF___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twV0___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twV0___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twV0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twV0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainWit_0__TensorEngine_Blocks_stateAt_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainWit_0__TensorEngine_Blocks_stateAt_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainWit_0__TensorEngine_Blocks_stateAt_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainWit_0__TensorEngine_Blocks_stateAt_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twGram___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twGram___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twGram(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twGram___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twCol(lean_object* v_S_1_, lean_object* v_t_2_){
_start:
{
uint8_t v___x_3_; 
v___x_3_ = lean_nat_dec_lt(v_t_2_, v_S_1_);
if (v___x_3_ == 0)
{
lean_object* v___x_4_; 
v___x_4_ = lean_nat_mod(v_t_2_, v_S_1_);
return v___x_4_;
}
else
{
lean_object* v___x_5_; 
v___x_5_ = lean_unsigned_to_nat(0u);
return v___x_5_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twCol___boxed(lean_object* v_S_6_, lean_object* v_t_7_){
_start:
{
lean_object* v_res_8_; 
v_res_8_ = lp_TensorEngine_TensorEngine_Blocks_twCol(v_S_6_, v_t_7_);
lean_dec(v_t_7_);
lean_dec(v_S_6_);
return v_res_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twO(lean_object* v_S_9_){
_start:
{
lean_object* v___x_10_; lean_object* v___x_11_; 
v___x_10_ = lean_unsigned_to_nat(3u);
v___x_11_ = lean_nat_add(v_S_9_, v___x_10_);
return v___x_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twO___boxed(lean_object* v_S_12_){
_start:
{
lean_object* v_res_13_; 
v_res_13_ = lp_TensorEngine_TensorEngine_Blocks_twO(v_S_12_);
lean_dec(v_S_12_);
return v_res_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twColF___redArg(lean_object* v_S_14_, lean_object* v_t_15_){
_start:
{
lean_object* v___x_16_; 
v___x_16_ = lp_TensorEngine_TensorEngine_Blocks_twCol(v_S_14_, v_t_15_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twColF___redArg___boxed(lean_object* v_S_17_, lean_object* v_t_18_){
_start:
{
lean_object* v_res_19_; 
v_res_19_ = lp_TensorEngine_TensorEngine_Blocks_twColF___redArg(v_S_17_, v_t_18_);
lean_dec(v_t_18_);
lean_dec(v_S_17_);
return v_res_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twColF(lean_object* v_S_20_, lean_object* v_dh_21_, lean_object* v_hS_22_, lean_object* v_hSd_23_, lean_object* v_t_24_){
_start:
{
lean_object* v___x_25_; 
v___x_25_ = lp_TensorEngine_TensorEngine_Blocks_twCol(v_S_20_, v_t_24_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twColF___boxed(lean_object* v_S_26_, lean_object* v_dh_27_, lean_object* v_hS_28_, lean_object* v_hSd_29_, lean_object* v_t_30_){
_start:
{
lean_object* v_res_31_; 
v_res_31_ = lp_TensorEngine_TensorEngine_Blocks_twColF(v_S_26_, v_dh_27_, v_hS_28_, v_hSd_29_, v_t_30_);
lean_dec(v_t_30_);
lean_dec(v_dh_27_);
lean_dec(v_S_26_);
return v_res_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twV0___redArg(lean_object* v_S_32_, lean_object* v_dh_33_, lean_object* v_q_34_){
_start:
{
lean_object* v___x_35_; lean_object* v_toFun_36_; lean_object* v___x_38_; uint8_t v_isShared_39_; uint8_t v_isSharedCheck_50_; 
v___x_35_ = lp_mathlib_finProdFinEquiv___redArg(v_dh_33_);
v_toFun_36_ = lean_ctor_get(v___x_35_, 0);
v_isSharedCheck_50_ = !lean_is_exclusive(v___x_35_);
if (v_isSharedCheck_50_ == 0)
{
lean_object* v_unused_51_; 
v_unused_51_ = lean_ctor_get(v___x_35_, 1);
lean_dec(v_unused_51_);
v___x_38_ = v___x_35_;
v_isShared_39_ = v_isSharedCheck_50_;
goto v_resetjp_37_;
}
else
{
lean_inc(v_toFun_36_);
lean_dec(v___x_35_);
v___x_38_ = lean_box(0);
v_isShared_39_ = v_isSharedCheck_50_;
goto v_resetjp_37_;
}
v_resetjp_37_:
{
lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___x_44_; 
v___x_40_ = lean_unsigned_to_nat(4u);
v___x_41_ = lean_nat_mul(v___x_40_, v_S_32_);
v___x_42_ = lean_unsigned_to_nat(0u);
if (v_isShared_39_ == 0)
{
lean_ctor_set(v___x_38_, 1, v___x_42_);
lean_ctor_set(v___x_38_, 0, v___x_41_);
v___x_44_ = v___x_38_;
goto v_reusejp_43_;
}
else
{
lean_object* v_reuseFailAlloc_49_; 
v_reuseFailAlloc_49_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_49_, 0, v___x_41_);
lean_ctor_set(v_reuseFailAlloc_49_, 1, v___x_42_);
v___x_44_ = v_reuseFailAlloc_49_;
goto v_reusejp_43_;
}
v_reusejp_43_:
{
lean_object* v___x_45_; uint8_t v___x_46_; 
v___x_45_ = lean_apply_1(v_toFun_36_, v___x_44_);
v___x_46_ = lean_nat_dec_eq(v_q_34_, v___x_45_);
lean_dec(v___x_45_);
if (v___x_46_ == 0)
{
lean_object* v___x_47_; 
v___x_47_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_47_;
}
else
{
lean_object* v___x_48_; 
v___x_48_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_48_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twV0___redArg___boxed(lean_object* v_S_52_, lean_object* v_dh_53_, lean_object* v_q_54_){
_start:
{
lean_object* v_res_55_; 
v_res_55_ = lp_TensorEngine_TensorEngine_Blocks_twV0___redArg(v_S_52_, v_dh_53_, v_q_54_);
lean_dec(v_q_54_);
lean_dec(v_S_52_);
return v_res_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twV0(lean_object* v_S_56_, lean_object* v_dh_57_, lean_object* v_hdh_58_, lean_object* v_q_59_){
_start:
{
lean_object* v___x_60_; 
v___x_60_ = lp_TensorEngine_TensorEngine_Blocks_twV0___redArg(v_S_56_, v_dh_57_, v_q_59_);
return v___x_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twV0___boxed(lean_object* v_S_61_, lean_object* v_dh_62_, lean_object* v_hdh_63_, lean_object* v_q_64_){
_start:
{
lean_object* v_res_65_; 
v_res_65_ = lp_TensorEngine_TensorEngine_Blocks_twV0(v_S_61_, v_dh_62_, v_hdh_63_, v_q_64_);
lean_dec(v_q_64_);
lean_dec(v_S_61_);
return v_res_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainWit_0__TensorEngine_Blocks_stateAt_match__1_splitter___redArg(lean_object* v_x_66_, lean_object* v_h__1_67_, lean_object* v_h__2_68_){
_start:
{
lean_object* v_zero_69_; uint8_t v_isZero_70_; 
v_zero_69_ = lean_unsigned_to_nat(0u);
v_isZero_70_ = lean_nat_dec_eq(v_x_66_, v_zero_69_);
if (v_isZero_70_ == 1)
{
lean_object* v___x_71_; lean_object* v___x_72_; 
lean_dec(v_h__2_68_);
v___x_71_ = lean_box(0);
v___x_72_ = lean_apply_1(v_h__1_67_, v___x_71_);
return v___x_72_;
}
else
{
lean_object* v_one_73_; lean_object* v_n_74_; lean_object* v___x_75_; 
lean_dec(v_h__1_67_);
v_one_73_ = lean_unsigned_to_nat(1u);
v_n_74_ = lean_nat_sub(v_x_66_, v_one_73_);
v___x_75_ = lean_apply_1(v_h__2_68_, v_n_74_);
return v___x_75_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainWit_0__TensorEngine_Blocks_stateAt_match__1_splitter___redArg___boxed(lean_object* v_x_76_, lean_object* v_h__1_77_, lean_object* v_h__2_78_){
_start:
{
lean_object* v_res_79_; 
v_res_79_ = lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainWit_0__TensorEngine_Blocks_stateAt_match__1_splitter___redArg(v_x_76_, v_h__1_77_, v_h__2_78_);
lean_dec(v_x_76_);
return v_res_79_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainWit_0__TensorEngine_Blocks_stateAt_match__1_splitter(lean_object* v_motive_80_, lean_object* v_x_81_, lean_object* v_h__1_82_, lean_object* v_h__2_83_){
_start:
{
lean_object* v_zero_84_; uint8_t v_isZero_85_; 
v_zero_84_ = lean_unsigned_to_nat(0u);
v_isZero_85_ = lean_nat_dec_eq(v_x_81_, v_zero_84_);
if (v_isZero_85_ == 1)
{
lean_object* v___x_86_; lean_object* v___x_87_; 
lean_dec(v_h__2_83_);
v___x_86_ = lean_box(0);
v___x_87_ = lean_apply_1(v_h__1_82_, v___x_86_);
return v___x_87_;
}
else
{
lean_object* v_one_88_; lean_object* v_n_89_; lean_object* v___x_90_; 
lean_dec(v_h__1_82_);
v_one_88_ = lean_unsigned_to_nat(1u);
v_n_89_ = lean_nat_sub(v_x_81_, v_one_88_);
v___x_90_ = lean_apply_1(v_h__2_83_, v_n_89_);
return v___x_90_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainWit_0__TensorEngine_Blocks_stateAt_match__1_splitter___boxed(lean_object* v_motive_91_, lean_object* v_x_92_, lean_object* v_h__1_93_, lean_object* v_h__2_94_){
_start:
{
lean_object* v_res_95_; 
v_res_95_ = lp_TensorEngine___private_TensorEngine_Proofs_Blocks_TrainWit_0__TensorEngine_Blocks_stateAt_match__1_splitter(v_motive_91_, v_x_92_, v_h__1_93_, v_h__2_94_);
lean_dec(v_x_92_);
return v_res_95_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twGram___redArg(lean_object* v_p_96_, lean_object* v_p_x27_97_){
_start:
{
uint8_t v___x_98_; 
v___x_98_ = lean_nat_dec_eq(v_p_96_, v_p_x27_97_);
if (v___x_98_ == 0)
{
lean_object* v___x_99_; 
v___x_99_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_99_;
}
else
{
lean_object* v___x_100_; 
v___x_100_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_100_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twGram___redArg___boxed(lean_object* v_p_101_, lean_object* v_p_x27_102_){
_start:
{
lean_object* v_res_103_; 
v_res_103_ = lp_TensorEngine_TensorEngine_Blocks_twGram___redArg(v_p_101_, v_p_x27_102_);
lean_dec(v_p_x27_102_);
lean_dec(v_p_101_);
return v_res_103_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twGram(lean_object* v_S_104_, lean_object* v_p_105_, lean_object* v_p_x27_106_){
_start:
{
lean_object* v___x_107_; 
v___x_107_ = lp_TensorEngine_TensorEngine_Blocks_twGram___redArg(v_p_105_, v_p_x27_106_);
return v___x_107_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_twGram___boxed(lean_object* v_S_108_, lean_object* v_p_109_, lean_object* v_p_x27_110_){
_start:
{
lean_object* v_res_111_; 
v_res_111_ = lp_TensorEngine_TensorEngine_Blocks_twGram(v_S_108_, v_p_109_, v_p_x27_110_);
lean_dec(v_p_x27_110_);
lean_dec(v_p_109_);
lean_dec(v_S_108_);
return v_res_111_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_AttnWitness(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Train(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainWit(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_AttnWitness(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Train(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
