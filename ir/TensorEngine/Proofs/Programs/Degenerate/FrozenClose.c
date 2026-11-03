// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Degenerate.FrozenClose
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Degenerate.FrozenRows public import TensorEngine.Proofs.Programs.InProb.Outer public import TensorEngine.Proofs.Programs.InProb.Scalar public import TensorEngine.Proofs.Programs.InProb.Trunc public import TensorEngine.Proofs.Programs.NonSmooth.PB public import TensorEngine.Proofs.Programs.NonSmooth.Tent public import TensorEngine.Proofs.Programs.Outer.Basic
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_rowVal___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_rowVal(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_rowVal___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_rowVal___redArg(lean_object* v_A_1_, lean_object* v_Z_2_, lean_object* v_q_3_, lean_object* v_n_4_, lean_object* v_Ws_5_, lean_object* v_i_6_){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
lean_inc(v_i_6_);
lean_inc(v_Ws_5_);
lean_inc(v_n_4_);
v___x_7_ = lean_apply_3(v_A_1_, v_n_4_, v_Ws_5_, v_i_6_);
v___x_8_ = lean_apply_3(v_Z_2_, v_n_4_, v_Ws_5_, v_i_6_);
v___x_9_ = lean_apply_2(v_q_3_, v___x_7_, v___x_8_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_rowVal(lean_object* v_M_10_, lean_object* v_A_11_, lean_object* v_Z_12_, lean_object* v_q_13_, lean_object* v_n_14_, lean_object* v_Ws_15_, lean_object* v_i_16_){
_start:
{
lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; 
lean_inc(v_i_16_);
lean_inc(v_Ws_15_);
lean_inc(v_n_14_);
v___x_17_ = lean_apply_3(v_A_11_, v_n_14_, v_Ws_15_, v_i_16_);
v___x_18_ = lean_apply_3(v_Z_12_, v_n_14_, v_Ws_15_, v_i_16_);
v___x_19_ = lean_apply_2(v_q_13_, v___x_17_, v___x_18_);
return v___x_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_rowVal___boxed(lean_object* v_M_20_, lean_object* v_A_21_, lean_object* v_Z_22_, lean_object* v_q_23_, lean_object* v_n_24_, lean_object* v_Ws_25_, lean_object* v_i_26_){
_start:
{
lean_object* v_res_27_; 
v_res_27_ = lp_TensorEngine_TensorEngine_Programs_GenX_rowVal(v_M_20_, v_A_21_, v_Z_22_, v_q_23_, v_n_24_, v_Ws_25_, v_i_26_);
lean_dec(v_M_20_);
return v_res_27_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenRows(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_InProb_Outer(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_InProb_Scalar(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_InProb_Trunc(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_PB(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_Tent(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Outer_Basic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenClose(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenRows(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_InProb_Outer(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_InProb_Scalar(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_InProb_Trunc(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_PB(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_Tent(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Outer_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
