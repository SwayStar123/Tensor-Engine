// Lean compiler output
// Module: TensorEngine.Proofs.AdamBatch.GramThm
// Imports: public import Init public meta import Init public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.AdamBatch.SepThm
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_basisXs___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_basisXs___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_basisXs(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_basisXs___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_basisXs___redArg(lean_object* v_b_1_, lean_object* v_k_2_){
_start:
{
uint8_t v___x_3_; 
v___x_3_ = lean_nat_dec_eq(v_k_2_, v_b_1_);
if (v___x_3_ == 0)
{
lean_object* v___x_4_; 
v___x_4_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_4_;
}
else
{
lean_object* v___x_5_; 
v___x_5_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_5_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_basisXs___redArg___boxed(lean_object* v_b_6_, lean_object* v_k_7_){
_start:
{
lean_object* v_res_8_; 
v_res_8_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_basisXs___redArg(v_b_6_, v_k_7_);
lean_dec(v_k_7_);
lean_dec(v_b_6_);
return v_res_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_basisXs(lean_object* v_B_9_, lean_object* v_b_10_, lean_object* v_k_11_){
_start:
{
lean_object* v___x_12_; 
v___x_12_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_basisXs___redArg(v_b_10_, v_k_11_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_basisXs___boxed(lean_object* v_B_13_, lean_object* v_b_14_, lean_object* v_k_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_basisXs(v_B_13_, v_b_14_, v_k_15_);
lean_dec(v_k_15_);
lean_dec(v_b_14_);
lean_dec(v_B_13_);
return v_res_16_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_SepThm(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_GramThm(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_SepThm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
