// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.LinkNodeBasic
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.RuleCheck.Link7 public import TensorEngine.Proofs.RuleCheck.Sizes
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_LinLayer_W0_x27___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_LinLayer_W0_x27(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_LinLayer_W0_x27___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_LinLayer_W0_x27___redArg(lean_object* v_L_1_, lean_object* v_N_2_, lean_object* v_00_u03c9_3_, lean_object* v_i_4_, lean_object* v_j_5_){
_start:
{
lean_object* v_W0_6_; lean_object* v___x_7_; 
v_W0_6_ = lean_ctor_get(v_L_1_, 2);
lean_inc(v_W0_6_);
lean_dec_ref(v_L_1_);
v___x_7_ = lean_apply_4(v_W0_6_, v_N_2_, v_i_4_, v_j_5_, v_00_u03c9_3_);
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_LinLayer_W0_x27(lean_object* v_00_u03a9_8_, lean_object* v_m_9_, lean_object* v_nn_10_, lean_object* v_L_11_, lean_object* v_N_12_, lean_object* v_00_u03c9_13_, lean_object* v_i_14_, lean_object* v_j_15_){
_start:
{
lean_object* v___x_16_; 
v___x_16_ = lp_TensorEngine_TensorEngine_Rules_LinLayer_W0_x27___redArg(v_L_11_, v_N_12_, v_00_u03c9_13_, v_i_14_, v_j_15_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_LinLayer_W0_x27___boxed(lean_object* v_00_u03a9_17_, lean_object* v_m_18_, lean_object* v_nn_19_, lean_object* v_L_20_, lean_object* v_N_21_, lean_object* v_00_u03c9_22_, lean_object* v_i_23_, lean_object* v_j_24_){
_start:
{
lean_object* v_res_25_; 
v_res_25_ = lp_TensorEngine_TensorEngine_Rules_LinLayer_W0_x27(v_00_u03a9_17_, v_m_18_, v_nn_19_, v_L_20_, v_N_21_, v_00_u03c9_22_, v_i_23_, v_j_24_);
lean_dec_ref(v_nn_19_);
lean_dec_ref(v_m_18_);
return v_res_25_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link7(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Sizes(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkNodeBasic(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link7(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Sizes(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
