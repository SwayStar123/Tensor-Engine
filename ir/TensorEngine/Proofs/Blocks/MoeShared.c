// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.MoeShared
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Blocks.FixedKV public import TensorEngine.Proofs.Blocks.TopK public import TensorEngine.Proofs.Programs.NonSmooth.MlpInit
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rStar___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rStar___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rStar(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rStar___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rStar___redArg(lean_object* v_e0_1_, lean_object* v_s_2_, lean_object* v_p_3_){
_start:
{
lean_object* v_fst_4_; lean_object* v_snd_5_; lean_object* v___x_6_; uint8_t v___x_7_; 
v_fst_4_ = lean_ctor_get(v_p_3_, 0);
v_snd_5_ = lean_ctor_get(v_p_3_, 1);
v___x_6_ = lean_unsigned_to_nat(0u);
v___x_7_ = lean_nat_dec_eq(v_snd_5_, v___x_6_);
if (v___x_7_ == 0)
{
lean_object* v___x_8_; 
v___x_8_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_8_;
}
else
{
uint8_t v___x_9_; 
v___x_9_ = lean_nat_dec_eq(v_fst_4_, v_e0_1_);
if (v___x_9_ == 0)
{
lean_inc(v_s_2_);
return v_s_2_;
}
else
{
lean_object* v___x_10_; 
v___x_10_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_10_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rStar___redArg___boxed(lean_object* v_e0_11_, lean_object* v_s_12_, lean_object* v_p_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine_TensorEngine_Blocks_rStar___redArg(v_e0_11_, v_s_12_, v_p_13_);
lean_dec_ref(v_p_13_);
lean_dec(v_s_12_);
lean_dec(v_e0_11_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rStar(lean_object* v_N_15_, lean_object* v_d_16_, lean_object* v_e0_17_, lean_object* v_hd_18_, lean_object* v_s_19_, lean_object* v_p_20_){
_start:
{
lean_object* v___x_21_; 
v___x_21_ = lp_TensorEngine_TensorEngine_Blocks_rStar___redArg(v_e0_17_, v_s_19_, v_p_20_);
return v___x_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rStar___boxed(lean_object* v_N_22_, lean_object* v_d_23_, lean_object* v_e0_24_, lean_object* v_hd_25_, lean_object* v_s_26_, lean_object* v_p_27_){
_start:
{
lean_object* v_res_28_; 
v_res_28_ = lp_TensorEngine_TensorEngine_Blocks_rStar(v_N_22_, v_d_23_, v_e0_24_, v_hd_25_, v_s_26_, v_p_27_);
lean_dec_ref(v_p_27_);
lean_dec(v_s_26_);
lean_dec(v_e0_24_);
lean_dec(v_d_23_);
lean_dec(v_N_22_);
return v_res_28_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_FixedKV(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TopK(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_MlpInit(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeShared(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_FixedKV(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_TopK(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_MlpInit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
