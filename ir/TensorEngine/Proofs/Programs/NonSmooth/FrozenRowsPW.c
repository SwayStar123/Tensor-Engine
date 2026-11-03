// Lean compiler output
// Module: TensorEngine.Proofs.Programs.NonSmooth.FrozenRowsPW
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Degenerate.FrozenClose public import TensorEngine.Proofs.Programs.NonSmooth.PW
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
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_eg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_momV___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_momV(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_momV___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_rowV___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_rowV___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_rowV(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_atV(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_momV___lam__0(lean_object* v_v_1_, lean_object* v_b_2_){
_start:
{
lean_object* v___x_3_; 
v___x_3_ = lean_apply_1(v_v_1_, v_b_2_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_momV(lean_object* v_a_4_, lean_object* v_v_5_, lean_object* v_s_6_){
_start:
{
lean_object* v___f_7_; lean_object* v___x_8_; 
v___f_7_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_momV___lam__0), 2, 1);
lean_closure_set(v___f_7_, 0, v_v_5_);
v___x_8_ = lp_TensorEngine_TensorEngine_Programs_eg(v_a_4_, v___f_7_, v_s_6_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_momV___boxed(lean_object* v_a_9_, lean_object* v_v_10_, lean_object* v_s_11_){
_start:
{
lean_object* v_res_12_; 
v_res_12_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_momV(v_a_9_, v_v_10_, v_s_11_);
lean_dec(v_a_9_);
return v_res_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_rowV___lam__0(lean_object* v_a_13_, lean_object* v_v_14_, lean_object* v_j_15_){
_start:
{
lean_object* v___x_16_; lean_object* v___x_17_; 
v___x_16_ = lean_nat_add(v_a_13_, v_j_15_);
v___x_17_ = lean_apply_1(v_v_14_, v___x_16_);
return v___x_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_rowV___lam__0___boxed(lean_object* v_a_18_, lean_object* v_v_19_, lean_object* v_j_20_){
_start:
{
lean_object* v_res_21_; 
v_res_21_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_rowV___lam__0(v_a_18_, v_v_19_, v_j_20_);
lean_dec(v_j_20_);
lean_dec(v_a_18_);
return v_res_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_rowV(lean_object* v_a_22_, lean_object* v_v_23_, lean_object* v_s_24_){
_start:
{
lean_object* v___f_25_; lean_object* v___x_26_; 
lean_inc(v_a_22_);
v___f_25_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_rowV___lam__0___boxed), 3, 2);
lean_closure_set(v___f_25_, 0, v_a_22_);
lean_closure_set(v___f_25_, 1, v_v_23_);
v___x_26_ = lp_TensorEngine_TensorEngine_Programs_eg(v_a_22_, v___f_25_, v_s_24_);
lean_dec(v_a_22_);
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_atV(lean_object* v_a_27_, lean_object* v_f_28_, lean_object* v_v_29_){
_start:
{
lean_object* v___f_30_; lean_object* v___f_31_; lean_object* v___x_32_; 
lean_inc(v_v_29_);
v___f_30_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_momV___lam__0), 2, 1);
lean_closure_set(v___f_30_, 0, v_v_29_);
v___f_31_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_rowV___lam__0___boxed), 3, 2);
lean_closure_set(v___f_31_, 0, v_a_27_);
lean_closure_set(v___f_31_, 1, v_v_29_);
v___x_32_ = lean_apply_2(v_f_28_, v___f_30_, v___f_31_);
return v___x_32_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenClose(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_PW(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_FrozenRowsPW(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenClose(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_PW(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
