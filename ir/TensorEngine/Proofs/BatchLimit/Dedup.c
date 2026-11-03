// Lean compiler output
// Module: TensorEngine.Proofs.BatchLimit.Dedup
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.BatchLimit.TanhLogistic public import TensorEngine.Proofs.Programs.Restrict public import TensorEngine.Proofs.Programs.Signs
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_expCfg___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_expCfg___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_expCfg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_expCfg___redArg___lam__0(lean_object* v_s_1_, lean_object* v_00_u03c3_2_, lean_object* v_X_3_, lean_object* v_b_4_, lean_object* v_j_5_){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___f_9_; 
lean_inc(v_b_4_);
v___x_6_ = lean_apply_1(v_s_1_, v_b_4_);
v___x_7_ = lean_apply_1(v_00_u03c3_2_, v_b_4_);
v___x_8_ = lean_apply_2(v_X_3_, v___x_7_, v_j_5_);
v___f_9_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_9_, 0, v___x_6_);
lean_closure_set(v___f_9_, 1, v___x_8_);
return v___f_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_expCfg___redArg(lean_object* v_c_10_, lean_object* v_B_11_, lean_object* v_00_u03c3_12_, lean_object* v_s_13_, lean_object* v_dl_14_){
_start:
{
lean_object* v_d_15_; lean_object* v_T_16_; lean_object* v_X_17_; lean_object* v_act_18_; lean_object* v_dact_19_; lean_object* v_00_u03b7_20_; lean_object* v___x_22_; uint8_t v_isShared_23_; uint8_t v_isSharedCheck_29_; 
v_d_15_ = lean_ctor_get(v_c_10_, 0);
v_T_16_ = lean_ctor_get(v_c_10_, 3);
v_X_17_ = lean_ctor_get(v_c_10_, 4);
v_act_18_ = lean_ctor_get(v_c_10_, 5);
v_dact_19_ = lean_ctor_get(v_c_10_, 6);
v_00_u03b7_20_ = lean_ctor_get(v_c_10_, 8);
v_isSharedCheck_29_ = !lean_is_exclusive(v_c_10_);
if (v_isSharedCheck_29_ == 0)
{
lean_object* v_unused_30_; lean_object* v_unused_31_; lean_object* v_unused_32_; 
v_unused_30_ = lean_ctor_get(v_c_10_, 7);
lean_dec(v_unused_30_);
v_unused_31_ = lean_ctor_get(v_c_10_, 2);
lean_dec(v_unused_31_);
v_unused_32_ = lean_ctor_get(v_c_10_, 1);
lean_dec(v_unused_32_);
v___x_22_ = v_c_10_;
v_isShared_23_ = v_isSharedCheck_29_;
goto v_resetjp_21_;
}
else
{
lean_inc(v_00_u03b7_20_);
lean_inc(v_dact_19_);
lean_inc(v_act_18_);
lean_inc(v_X_17_);
lean_inc(v_T_16_);
lean_inc(v_d_15_);
lean_dec(v_c_10_);
v___x_22_ = lean_box(0);
v_isShared_23_ = v_isSharedCheck_29_;
goto v_resetjp_21_;
}
v_resetjp_21_:
{
lean_object* v___f_24_; lean_object* v___x_25_; lean_object* v___x_27_; 
v___f_24_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_BatchLimit_Cfg_expCfg___redArg___lam__0), 5, 3);
lean_closure_set(v___f_24_, 0, v_s_13_);
lean_closure_set(v___f_24_, 1, v_00_u03c3_12_);
lean_closure_set(v___f_24_, 2, v_X_17_);
v___x_25_ = lean_unsigned_to_nat(0u);
if (v_isShared_23_ == 0)
{
lean_ctor_set(v___x_22_, 7, v_dl_14_);
lean_ctor_set(v___x_22_, 4, v___f_24_);
lean_ctor_set(v___x_22_, 2, v___x_25_);
lean_ctor_set(v___x_22_, 1, v_B_11_);
v___x_27_ = v___x_22_;
goto v_reusejp_26_;
}
else
{
lean_object* v_reuseFailAlloc_28_; 
v_reuseFailAlloc_28_ = lean_alloc_ctor(0, 9, 0);
lean_ctor_set(v_reuseFailAlloc_28_, 0, v_d_15_);
lean_ctor_set(v_reuseFailAlloc_28_, 1, v_B_11_);
lean_ctor_set(v_reuseFailAlloc_28_, 2, v___x_25_);
lean_ctor_set(v_reuseFailAlloc_28_, 3, v_T_16_);
lean_ctor_set(v_reuseFailAlloc_28_, 4, v___f_24_);
lean_ctor_set(v_reuseFailAlloc_28_, 5, v_act_18_);
lean_ctor_set(v_reuseFailAlloc_28_, 6, v_dact_19_);
lean_ctor_set(v_reuseFailAlloc_28_, 7, v_dl_14_);
lean_ctor_set(v_reuseFailAlloc_28_, 8, v_00_u03b7_20_);
v___x_27_ = v_reuseFailAlloc_28_;
goto v_reusejp_26_;
}
v_reusejp_26_:
{
return v___x_27_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_BatchLimit_Cfg_expCfg(lean_object* v_c_33_, lean_object* v_B_34_, lean_object* v_hB_35_, lean_object* v_00_u03c3_36_, lean_object* v_s_37_, lean_object* v_dl_38_){
_start:
{
lean_object* v___x_39_; 
v___x_39_ = lp_TensorEngine_TensorEngine_BatchLimit_Cfg_expCfg___redArg(v_c_33_, v_B_34_, v_00_u03c3_36_, v_s_37_, v_dl_38_);
return v___x_39_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_TanhLogistic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Restrict(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Signs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_Dedup(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_BatchLimit_TanhLogistic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Restrict(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Signs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
