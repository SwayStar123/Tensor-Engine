// Lean compiler output
// Module: TensorEngine.Proofs.BatchLimit.Net
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import TensorEngine.Proofs.BatchLimit.Defs public import TensorEngine.Proofs.BatchLimit.Sample public import TensorEngine.Proofs.Programs.General.X.MDefs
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_inp(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_inp(lean_object* v_c_1_, lean_object* v_b_2_, lean_object* v_j_3_){
_start:
{
lean_object* v_X_4_; lean_object* v___x_5_; 
v_X_4_ = lean_ctor_get(v_c_1_, 4);
lean_inc(v_X_4_);
lean_dec_ref(v_c_1_);
v___x_5_ = lean_apply_2(v_X_4_, v_b_2_, v_j_3_);
return v___x_5_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_Defs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_Sample(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MDefs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_Net(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_Sample(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
