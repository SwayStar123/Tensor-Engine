// Lean compiler output
// Module: TensorEngine.Proofs.StableDegree.Moments.GVar
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Degenerate.Cvp public import TensorEngine.Proofs.Programs.Stability.Tail public import TensorEngine.Proofs.StableDegree.Moments.Det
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_StableDeg_firstCols___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_StableDeg_firstCols(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_StableDeg_firstCols___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_StableDeg_firstCols___redArg(lean_object* v_E_1_, lean_object* v_i_2_, lean_object* v_b_3_){
_start:
{
lean_object* v___x_4_; 
v___x_4_ = lean_apply_2(v_E_1_, v_i_2_, v_b_3_);
return v___x_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_StableDeg_firstCols(lean_object* v_n_5_, lean_object* v_c_6_, lean_object* v_m_7_, lean_object* v_h_8_, lean_object* v_E_9_, lean_object* v_i_10_, lean_object* v_b_11_){
_start:
{
lean_object* v___x_12_; 
v___x_12_ = lean_apply_2(v_E_9_, v_i_10_, v_b_11_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_StableDeg_firstCols___boxed(lean_object* v_n_13_, lean_object* v_c_14_, lean_object* v_m_15_, lean_object* v_h_16_, lean_object* v_E_17_, lean_object* v_i_18_, lean_object* v_b_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_Programs_StableDeg_firstCols(v_n_13_, v_c_14_, v_m_15_, v_h_16_, v_E_17_, v_i_18_, v_b_19_);
lean_dec(v_m_15_);
lean_dec(v_c_14_);
lean_dec(v_n_13_);
return v_res_20_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_Cvp(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Tail(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_StableDegree_Moments_Det(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_StableDegree_Moments_GVar(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_Cvp(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Tail(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_StableDegree_Moments_Det(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
