// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Degenerate.FrozenRows
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Degenerate.Frozen public import TensorEngine.Proofs.Programs.InProb.Prob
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
lean_object* lp_TensorEngine_TensorEngine_Programs_eg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_rowPhi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_rowPhi(lean_object* v_00_u03a6_1_, lean_object* v_Ev_2_, lean_object* v_k_3_, lean_object* v_m_4_, lean_object* v_u_5_){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
lean_inc_n(v_k_3_, 2);
v___x_6_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_6_, 0, v_k_3_);
lean_closure_set(v___x_6_, 1, v_u_5_);
v___x_7_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_eg___boxed), 3, 2);
lean_closure_set(v___x_7_, 0, v_k_3_);
lean_closure_set(v___x_7_, 1, v_m_4_);
lean_inc_ref(v___x_6_);
v___x_8_ = lean_apply_2(v_Ev_2_, v___x_6_, v___x_7_);
v___x_9_ = lean_apply_3(v_00_u03a6_1_, v_k_3_, v___x_6_, v___x_8_);
return v___x_9_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_Frozen(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_InProb_Prob(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenRows(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_Frozen(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_InProb_Prob(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
