// Lean compiler output
// Module: TensorEngine.Proofs.NormAdam.Cfg
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Adam.Defs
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_Cfg_adam(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_Cfg_adam___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_Cfg_adam(lean_object* v_c_1_){
_start:
{
lean_object* v_act_2_; lean_object* v_dact_3_; lean_object* v_dl_4_; lean_object* v_00_u03b7_5_; lean_object* v_00_u03b2_u2081_6_; lean_object* v_00_u03b2_u2082_7_; lean_object* v_00_u03b5Adam_8_; lean_object* v___x_9_; 
v_act_2_ = lean_ctor_get(v_c_1_, 0);
v_dact_3_ = lean_ctor_get(v_c_1_, 1);
v_dl_4_ = lean_ctor_get(v_c_1_, 2);
v_00_u03b7_5_ = lean_ctor_get(v_c_1_, 3);
v_00_u03b2_u2081_6_ = lean_ctor_get(v_c_1_, 4);
v_00_u03b2_u2082_7_ = lean_ctor_get(v_c_1_, 5);
v_00_u03b5Adam_8_ = lean_ctor_get(v_c_1_, 6);
lean_inc(v_00_u03b5Adam_8_);
lean_inc(v_00_u03b2_u2082_7_);
lean_inc(v_00_u03b2_u2081_6_);
lean_inc(v_00_u03b7_5_);
lean_inc(v_dl_4_);
lean_inc(v_dact_3_);
lean_inc(v_act_2_);
v___x_9_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v___x_9_, 0, v_act_2_);
lean_ctor_set(v___x_9_, 1, v_dact_3_);
lean_ctor_set(v___x_9_, 2, v_dl_4_);
lean_ctor_set(v___x_9_, 3, v_00_u03b7_5_);
lean_ctor_set(v___x_9_, 4, v_00_u03b2_u2081_6_);
lean_ctor_set(v___x_9_, 5, v_00_u03b2_u2082_7_);
lean_ctor_set(v___x_9_, 6, v_00_u03b5Adam_8_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdam_Cfg_adam___boxed(lean_object* v_c_10_){
_start:
{
lean_object* v_res_11_; 
v_res_11_ = lp_TensorEngine_TensorEngine_Programs_NormAdam_Cfg_adam(v_c_10_);
lean_dec_ref(v_c_10_);
return v_res_11_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Cfg(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
