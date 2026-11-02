// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Degenerate.Frozen
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.Degenerate.FrozenStab public import TensorEngine.Proofs.Programs.Degenerate.Rank public import TensorEngine.Proofs.Programs.General.X.MCalc public import TensorEngine.Proofs.Programs.General.X.Congr public import TensorEngine.Proofs.Programs.Stability.Program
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_psiCut(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_psiCut___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_psiCut(lean_object* v_00_u03c8_1_, lean_object* v_K_2_, lean_object* v_b_3_, lean_object* v_m_4_, lean_object* v_u_5_){
_start:
{
uint8_t v___x_6_; 
v___x_6_ = lean_nat_dec_lt(v_b_3_, v_K_2_);
if (v___x_6_ == 0)
{
lean_object* v___x_7_; 
lean_dec(v_u_5_);
lean_dec(v_m_4_);
lean_dec(v_b_3_);
lean_dec(v_00_u03c8_1_);
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_7_;
}
else
{
lean_object* v___x_8_; 
v___x_8_ = lean_apply_3(v_00_u03c8_1_, v_b_3_, v_m_4_, v_u_5_);
return v___x_8_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_psiCut___boxed(lean_object* v_00_u03c8_9_, lean_object* v_K_10_, lean_object* v_b_11_, lean_object* v_m_12_, lean_object* v_u_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine_TensorEngine_Programs_GenX_psiCut(v_00_u03c8_9_, v_K_10_, v_b_11_, v_m_12_, v_u_13_);
lean_dec(v_K_10_);
return v_res_14_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenStab(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_Rank(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MCalc(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_Congr(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Program(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_Frozen(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenStab(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_Rank(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MCalc(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_Congr(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Program(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
