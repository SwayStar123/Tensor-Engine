// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Restrict
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.Gauss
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_resWs___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_resWs(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_resWs___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_resWs___redArg(lean_object* v_Ws_1_, lean_object* v_x_2_){
_start:
{
lean_object* v_snd_3_; lean_object* v_fst_4_; lean_object* v___x_6_; uint8_t v_isShared_7_; uint8_t v_isSharedCheck_21_; 
v_snd_3_ = lean_ctor_get(v_x_2_, 1);
v_fst_4_ = lean_ctor_get(v_x_2_, 0);
v_isSharedCheck_21_ = !lean_is_exclusive(v_x_2_);
if (v_isSharedCheck_21_ == 0)
{
v___x_6_ = v_x_2_;
v_isShared_7_ = v_isSharedCheck_21_;
goto v_resetjp_5_;
}
else
{
lean_inc(v_snd_3_);
lean_inc(v_fst_4_);
lean_dec(v_x_2_);
v___x_6_ = lean_box(0);
v_isShared_7_ = v_isSharedCheck_21_;
goto v_resetjp_5_;
}
v_resetjp_5_:
{
lean_object* v_fst_8_; lean_object* v_snd_9_; lean_object* v___x_11_; uint8_t v_isShared_12_; uint8_t v_isSharedCheck_20_; 
v_fst_8_ = lean_ctor_get(v_snd_3_, 0);
v_snd_9_ = lean_ctor_get(v_snd_3_, 1);
v_isSharedCheck_20_ = !lean_is_exclusive(v_snd_3_);
if (v_isSharedCheck_20_ == 0)
{
v___x_11_ = v_snd_3_;
v_isShared_12_ = v_isSharedCheck_20_;
goto v_resetjp_10_;
}
else
{
lean_inc(v_snd_9_);
lean_inc(v_fst_8_);
lean_dec(v_snd_3_);
v___x_11_ = lean_box(0);
v_isShared_12_ = v_isSharedCheck_20_;
goto v_resetjp_10_;
}
v_resetjp_10_:
{
lean_object* v___x_14_; 
if (v_isShared_12_ == 0)
{
v___x_14_ = v___x_11_;
goto v_reusejp_13_;
}
else
{
lean_object* v_reuseFailAlloc_19_; 
v_reuseFailAlloc_19_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_19_, 0, v_fst_8_);
lean_ctor_set(v_reuseFailAlloc_19_, 1, v_snd_9_);
v___x_14_ = v_reuseFailAlloc_19_;
goto v_reusejp_13_;
}
v_reusejp_13_:
{
lean_object* v___x_16_; 
if (v_isShared_7_ == 0)
{
lean_ctor_set(v___x_6_, 1, v___x_14_);
v___x_16_ = v___x_6_;
goto v_reusejp_15_;
}
else
{
lean_object* v_reuseFailAlloc_18_; 
v_reuseFailAlloc_18_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_18_, 0, v_fst_4_);
lean_ctor_set(v_reuseFailAlloc_18_, 1, v___x_14_);
v___x_16_ = v_reuseFailAlloc_18_;
goto v_reusejp_15_;
}
v_reusejp_15_:
{
lean_object* v___x_17_; 
v___x_17_ = lean_apply_1(v_Ws_1_, v___x_16_);
return v___x_17_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_resWs(lean_object* v_M_22_, lean_object* v_M_x27_23_, lean_object* v_n_24_, lean_object* v_hM_25_, lean_object* v_Ws_26_, lean_object* v_x_27_){
_start:
{
lean_object* v___x_28_; 
v___x_28_ = lp_TensorEngine_TensorEngine_Programs_resWs___redArg(v_Ws_26_, v_x_27_);
return v___x_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_resWs___boxed(lean_object* v_M_29_, lean_object* v_M_x27_30_, lean_object* v_n_31_, lean_object* v_hM_32_, lean_object* v_Ws_33_, lean_object* v_x_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_Programs_resWs(v_M_29_, v_M_x27_30_, v_n_31_, v_hM_32_, v_Ws_33_, v_x_34_);
lean_dec(v_n_31_);
lean_dec(v_M_x27_30_);
lean_dec(v_M_29_);
return v_res_35_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Gauss(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Restrict(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Gauss(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
