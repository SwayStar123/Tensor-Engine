// Lean compiler output
// Module: TensorEngine.Proofs.AttentionLimit.NetGenEq
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import TensorEngine.Proofs.AttentionLimit.Net public import TensorEngine.Proofs.AttentionLimit.NetFloat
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_toGen___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_toGen(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_toGen___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_toGen___redArg(lean_object* v_W_1_){
_start:
{
lean_object* v_WQ_2_; lean_object* v_WK_3_; lean_object* v_WV_4_; lean_object* v_WO_5_; lean_object* v_v_6_; lean_object* v___x_8_; uint8_t v_isShared_9_; uint8_t v_isSharedCheck_13_; 
v_WQ_2_ = lean_ctor_get(v_W_1_, 0);
v_WK_3_ = lean_ctor_get(v_W_1_, 1);
v_WV_4_ = lean_ctor_get(v_W_1_, 2);
v_WO_5_ = lean_ctor_get(v_W_1_, 3);
v_v_6_ = lean_ctor_get(v_W_1_, 4);
v_isSharedCheck_13_ = !lean_is_exclusive(v_W_1_);
if (v_isSharedCheck_13_ == 0)
{
v___x_8_ = v_W_1_;
v_isShared_9_ = v_isSharedCheck_13_;
goto v_resetjp_7_;
}
else
{
lean_inc(v_v_6_);
lean_inc(v_WO_5_);
lean_inc(v_WV_4_);
lean_inc(v_WK_3_);
lean_inc(v_WQ_2_);
lean_dec(v_W_1_);
v___x_8_ = lean_box(0);
v_isShared_9_ = v_isSharedCheck_13_;
goto v_resetjp_7_;
}
v_resetjp_7_:
{
lean_object* v___x_11_; 
if (v_isShared_9_ == 0)
{
v___x_11_ = v___x_8_;
goto v_reusejp_10_;
}
else
{
lean_object* v_reuseFailAlloc_12_; 
v_reuseFailAlloc_12_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v_reuseFailAlloc_12_, 0, v_WQ_2_);
lean_ctor_set(v_reuseFailAlloc_12_, 1, v_WK_3_);
lean_ctor_set(v_reuseFailAlloc_12_, 2, v_WV_4_);
lean_ctor_set(v_reuseFailAlloc_12_, 3, v_WO_5_);
lean_ctor_set(v_reuseFailAlloc_12_, 4, v_v_6_);
v___x_11_ = v_reuseFailAlloc_12_;
goto v_reusejp_10_;
}
v_reusejp_10_:
{
return v___x_11_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_toGen(lean_object* v_n_14_, lean_object* v_W_15_){
_start:
{
lean_object* v___x_16_; 
v___x_16_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_toGen___redArg(v_W_15_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_toGen___boxed(lean_object* v_n_17_, lean_object* v_W_18_){
_start:
{
lean_object* v_res_19_; 
v_res_19_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_NW_toGen(v_n_17_, v_W_18_);
lean_dec(v_n_17_);
return v_res_19_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Net(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_NetFloat(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_NetGenEq(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Net(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_NetFloat(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
