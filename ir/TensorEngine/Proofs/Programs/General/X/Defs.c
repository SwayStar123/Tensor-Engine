// Lean compiler output
// Module: TensorEngine.Proofs.Programs.General.X.Defs
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.General.Defs public import TensorEngine.Proofs.Programs.General.X.Base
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_colOf___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_colOf___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_colOf(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_colOf___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_colOf___redArg(lean_object* v_k_1_, lean_object* v_A_2_, lean_object* v_s_3_, lean_object* v_i_4_){
_start:
{
uint8_t v___x_5_; 
v___x_5_ = lean_nat_dec_lt(v_s_3_, v_k_1_);
if (v___x_5_ == 0)
{
lean_object* v___x_6_; 
lean_dec(v_i_4_);
lean_dec(v_s_3_);
lean_dec(v_A_2_);
v___x_6_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_6_;
}
else
{
lean_object* v___x_7_; 
v___x_7_ = lean_apply_2(v_A_2_, v_i_4_, v_s_3_);
return v___x_7_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_colOf___redArg___boxed(lean_object* v_k_8_, lean_object* v_A_9_, lean_object* v_s_10_, lean_object* v_i_11_){
_start:
{
lean_object* v_res_12_; 
v_res_12_ = lp_TensorEngine_TensorEngine_Programs_GenX_colOf___redArg(v_k_8_, v_A_9_, v_s_10_, v_i_11_);
lean_dec(v_k_8_);
return v_res_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_colOf(lean_object* v_n_13_, lean_object* v_k_14_, lean_object* v_A_15_, lean_object* v_s_16_, lean_object* v_i_17_){
_start:
{
lean_object* v___x_18_; 
v___x_18_ = lp_TensorEngine_TensorEngine_Programs_GenX_colOf___redArg(v_k_14_, v_A_15_, v_s_16_, v_i_17_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_colOf___boxed(lean_object* v_n_19_, lean_object* v_k_20_, lean_object* v_A_21_, lean_object* v_s_22_, lean_object* v_i_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_TensorEngine_TensorEngine_Programs_GenX_colOf(v_n_19_, v_k_20_, v_A_21_, v_s_22_, v_i_23_);
lean_dec(v_k_20_);
lean_dec(v_n_19_);
return v_res_24_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Defs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_Base(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_Defs(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_Base(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
