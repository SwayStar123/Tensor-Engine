// Lean compiler output
// Module: TensorEngine.Proofs.AdamSde.Bounds
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamSde.Basic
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
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_colW___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_colW___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_colW(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_colW___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_colW___redArg___lam__0(lean_object* v_a_1_, lean_object* v_k_2_, lean_object* v_t_3_){
_start:
{
lean_object* v___x_4_; 
v___x_4_ = lean_apply_2(v_a_1_, v_t_3_, v_k_2_);
return v___x_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_colW___redArg(lean_object* v_K_5_, lean_object* v_a_6_, lean_object* v_k_7_){
_start:
{
lean_object* v___f_8_; lean_object* v___x_9_; lean_object* v___x_10_; 
v___f_8_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamSde_colW___redArg___lam__0), 3, 2);
lean_closure_set(v___f_8_, 0, v_a_6_);
lean_closure_set(v___f_8_, 1, v_k_7_);
v___x_9_ = l_List_finRange(v_K_5_);
v___x_10_ = lp_TensorEngine_Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0___redArg(v___x_9_, v___f_8_);
return v___x_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_colW(lean_object* v_n_11_, lean_object* v_K_12_, lean_object* v_a_13_, lean_object* v_k_14_){
_start:
{
lean_object* v___x_15_; 
v___x_15_ = lp_TensorEngine_TensorEngine_AdamSde_colW___redArg(v_K_12_, v_a_13_, v_k_14_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_colW___boxed(lean_object* v_n_16_, lean_object* v_K_17_, lean_object* v_a_18_, lean_object* v_k_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_AdamSde_colW(v_n_16_, v_K_17_, v_a_18_, v_k_19_);
lean_dec(v_n_16_);
return v_res_20_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Basic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Bounds(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
