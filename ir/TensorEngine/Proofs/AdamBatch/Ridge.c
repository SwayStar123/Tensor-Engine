// Lean compiler output
// Module: TensorEngine.Proofs.AdamBatch.Ridge
// Imports: public import Init public meta import Init public import Mathlib.Algebra.Module.Submodule.Union public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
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
lean_object* lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4(lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00TensorEngine_Programs_AdamBatch_depXs_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_depXs___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_depXs(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_depXs___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00TensorEngine_Programs_AdamBatch_depXs_spec__0(lean_object* v_a_1_){
_start:
{
lean_object* v___x_2_; 
v___x_2_ = lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4(v_a_1_);
return v___x_2_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_depXs___redArg(lean_object* v_b_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___f_6_; 
v___x_4_ = lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4(v_b_3_);
v___x_5_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___f_6_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_6_, 0, v___x_4_);
lean_closure_set(v___f_6_, 1, v___x_5_);
return v___f_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_depXs(lean_object* v_b_7_, lean_object* v_x_8_){
_start:
{
lean_object* v___x_9_; 
v___x_9_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_depXs___redArg(v_b_7_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_depXs___boxed(lean_object* v_b_10_, lean_object* v_x_11_){
_start:
{
lean_object* v_res_12_; 
v_res_12_ = lp_TensorEngine_TensorEngine_Programs_AdamBatch_depXs(v_b_10_, v_x_11_);
lean_dec(v_x_11_);
return v_res_12_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_Module_Submodule_Union(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_LinearAlgebra_Matrix_Determinant_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_SpecialFunctions_Trigonometric_Basic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_Ridge(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_Module_Submodule_Union(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_LinearAlgebra_Matrix_Determinant_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Analysis_SpecialFunctions_Trigonometric_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
