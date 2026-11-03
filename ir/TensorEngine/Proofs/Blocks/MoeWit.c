// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.MoeWit
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Blocks.MoeTopK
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
lean_object* lean_nat_mul(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_moePt___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_moePt___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_moePt(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_moePt___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_moePt___redArg(lean_object* v_D_1_, lean_object* v_a_2_, lean_object* v_c_3_, lean_object* v_k_4_){
_start:
{
lean_object* v___x_5_; uint8_t v___x_6_; 
v___x_5_ = lean_nat_mul(v_D_1_, v_D_1_);
v___x_6_ = lean_nat_dec_eq(v_k_4_, v___x_5_);
if (v___x_6_ == 0)
{
lean_object* v___x_7_; lean_object* v___x_8_; uint8_t v___x_9_; 
v___x_7_ = lean_unsigned_to_nat(2u);
v___x_8_ = lean_nat_mul(v___x_7_, v___x_5_);
lean_dec(v___x_5_);
v___x_9_ = lean_nat_dec_eq(v_k_4_, v___x_8_);
lean_dec(v___x_8_);
if (v___x_9_ == 0)
{
lean_object* v___x_10_; 
v___x_10_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_10_;
}
else
{
lean_inc(v_c_3_);
return v_c_3_;
}
}
else
{
lean_dec(v___x_5_);
lean_inc(v_a_2_);
return v_a_2_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_moePt___redArg___boxed(lean_object* v_D_11_, lean_object* v_a_12_, lean_object* v_c_13_, lean_object* v_k_14_){
_start:
{
lean_object* v_res_15_; 
v_res_15_ = lp_TensorEngine_TensorEngine_Blocks_moePt___redArg(v_D_11_, v_a_12_, v_c_13_, v_k_14_);
lean_dec(v_k_14_);
lean_dec(v_c_13_);
lean_dec(v_a_12_);
lean_dec(v_D_11_);
return v_res_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_moePt(lean_object* v_D_16_, lean_object* v_n_17_, lean_object* v_a_18_, lean_object* v_c_19_, lean_object* v_k_20_){
_start:
{
lean_object* v___x_21_; 
v___x_21_ = lp_TensorEngine_TensorEngine_Blocks_moePt___redArg(v_D_16_, v_a_18_, v_c_19_, v_k_20_);
return v___x_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_moePt___boxed(lean_object* v_D_22_, lean_object* v_n_23_, lean_object* v_a_24_, lean_object* v_c_25_, lean_object* v_k_26_){
_start:
{
lean_object* v_res_27_; 
v_res_27_ = lp_TensorEngine_TensorEngine_Blocks_moePt(v_D_22_, v_n_23_, v_a_24_, v_c_25_, v_k_26_);
lean_dec(v_k_26_);
lean_dec(v_c_25_);
lean_dec(v_a_24_);
lean_dec(v_n_23_);
lean_dec(v_D_22_);
return v_res_27_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeTopK(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeWit(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeTopK(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
