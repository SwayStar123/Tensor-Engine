// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.LinkMlp2Basic
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.RuleCheck.Link5Basic public import TensorEngine.Proofs.RuleCheck.LinkNodeBasic public import TensorEngine.Rules.ExamplesBasic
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_noChange(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_noChange___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_noChange(lean_object* v_00_u03a9_1_, lean_object* v_n_2_, lean_object* v_x_3_, lean_object* v_x_4_, lean_object* v_x_5_, lean_object* v_x_6_){
_start:
{
lean_object* v___x_7_; 
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_noChange___boxed(lean_object* v_00_u03a9_8_, lean_object* v_n_9_, lean_object* v_x_10_, lean_object* v_x_11_, lean_object* v_x_12_, lean_object* v_x_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine_TensorEngine_Rules_noChange(v_00_u03a9_8_, v_n_9_, v_x_10_, v_x_11_, v_x_12_, v_x_13_);
lean_dec(v_x_13_);
lean_dec(v_x_12_);
lean_dec(v_x_11_);
lean_dec(v_x_10_);
lean_dec_ref(v_n_9_);
return v_res_14_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link5Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkNodeBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_ExamplesBasic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkMlp2Basic(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link5Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkNodeBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_ExamplesBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
