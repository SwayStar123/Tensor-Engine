// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Adam.Eps0Limit
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.NetLaw.Sym public import TensorEngine.Proofs.Programs.Adam.Eps0Pos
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_flipV___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_flipV___redArg___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_flipV___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_flipV(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_flipV___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_flipV___redArg___lam__0(lean_object* v_mv_1_, lean_object* v___y_2_){
_start:
{
lean_object* v___x_3_; lean_object* v___f_4_; 
v___x_3_ = lean_apply_1(v_mv_1_, v___y_2_);
v___f_4_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_4_, 0, v___x_3_);
return v___f_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_flipV___redArg___lam__1(lean_object* v_v_5_, lean_object* v___y_6_){
_start:
{
lean_object* v___x_7_; lean_object* v___f_8_; 
v___x_7_ = lean_apply_1(v_v_5_, v___y_6_);
v___f_8_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_8_, 0, v___x_7_);
return v___f_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_flipV___redArg(lean_object* v_S_9_){
_start:
{
lean_object* v_U_10_; lean_object* v_W_11_; lean_object* v_v_12_; lean_object* v_mU_13_; lean_object* v_wU_14_; lean_object* v_mW_15_; lean_object* v_wW_16_; lean_object* v_mv_17_; lean_object* v_wv_18_; lean_object* v___x_20_; uint8_t v_isShared_21_; uint8_t v_isSharedCheck_27_; 
v_U_10_ = lean_ctor_get(v_S_9_, 0);
v_W_11_ = lean_ctor_get(v_S_9_, 1);
v_v_12_ = lean_ctor_get(v_S_9_, 2);
v_mU_13_ = lean_ctor_get(v_S_9_, 3);
v_wU_14_ = lean_ctor_get(v_S_9_, 4);
v_mW_15_ = lean_ctor_get(v_S_9_, 5);
v_wW_16_ = lean_ctor_get(v_S_9_, 6);
v_mv_17_ = lean_ctor_get(v_S_9_, 7);
v_wv_18_ = lean_ctor_get(v_S_9_, 8);
v_isSharedCheck_27_ = !lean_is_exclusive(v_S_9_);
if (v_isSharedCheck_27_ == 0)
{
v___x_20_ = v_S_9_;
v_isShared_21_ = v_isSharedCheck_27_;
goto v_resetjp_19_;
}
else
{
lean_inc(v_wv_18_);
lean_inc(v_mv_17_);
lean_inc(v_wW_16_);
lean_inc(v_mW_15_);
lean_inc(v_wU_14_);
lean_inc(v_mU_13_);
lean_inc(v_v_12_);
lean_inc(v_W_11_);
lean_inc(v_U_10_);
lean_dec(v_S_9_);
v___x_20_ = lean_box(0);
v_isShared_21_ = v_isSharedCheck_27_;
goto v_resetjp_19_;
}
v_resetjp_19_:
{
lean_object* v___f_22_; lean_object* v___f_23_; lean_object* v___x_25_; 
v___f_22_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_flipV___redArg___lam__0), 2, 1);
lean_closure_set(v___f_22_, 0, v_mv_17_);
v___f_23_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamMlp_flipV___redArg___lam__1), 2, 1);
lean_closure_set(v___f_23_, 0, v_v_12_);
if (v_isShared_21_ == 0)
{
lean_ctor_set(v___x_20_, 7, v___f_22_);
lean_ctor_set(v___x_20_, 2, v___f_23_);
v___x_25_ = v___x_20_;
goto v_reusejp_24_;
}
else
{
lean_object* v_reuseFailAlloc_26_; 
v_reuseFailAlloc_26_ = lean_alloc_ctor(0, 9, 0);
lean_ctor_set(v_reuseFailAlloc_26_, 0, v_U_10_);
lean_ctor_set(v_reuseFailAlloc_26_, 1, v_W_11_);
lean_ctor_set(v_reuseFailAlloc_26_, 2, v___f_23_);
lean_ctor_set(v_reuseFailAlloc_26_, 3, v_mU_13_);
lean_ctor_set(v_reuseFailAlloc_26_, 4, v_wU_14_);
lean_ctor_set(v_reuseFailAlloc_26_, 5, v_mW_15_);
lean_ctor_set(v_reuseFailAlloc_26_, 6, v_wW_16_);
lean_ctor_set(v_reuseFailAlloc_26_, 7, v___f_22_);
lean_ctor_set(v_reuseFailAlloc_26_, 8, v_wv_18_);
v___x_25_ = v_reuseFailAlloc_26_;
goto v_reusejp_24_;
}
v_reusejp_24_:
{
return v___x_25_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_flipV(lean_object* v_n_28_, lean_object* v_S_29_){
_start:
{
lean_object* v___x_30_; 
v___x_30_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_flipV___redArg(v_S_29_);
return v___x_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamMlp_flipV___boxed(lean_object* v_n_31_, lean_object* v_S_32_){
_start:
{
lean_object* v_res_33_; 
v_res_33_ = lp_TensorEngine_TensorEngine_Programs_AdamMlp_flipV(v_n_31_, v_S_32_);
lean_dec(v_n_31_);
return v_res_33_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_Sym(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Eps0Pos(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Eps0Limit(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_NetLaw_Sym(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Eps0Pos(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
