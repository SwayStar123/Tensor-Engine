// Lean compiler output
// Module: TensorEngine.Proofs.TrainedRules.ActionsTrained
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.TrainedRules.Node public import TensorEngine.Proofs.TrainedRules.OpNorm public import TensorEngine.Proofs.UpdateActions.Actions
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit___redArg___lam__0___boxed, .m_arity = 4, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit___redArg___lam__0(lean_object* v_x_1_, lean_object* v_x_2_, lean_object* v_x_3_, lean_object* v_x_4_){
_start:
{
lean_object* v___x_5_; 
v___x_5_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit___redArg___lam__0___boxed(lean_object* v_x_6_, lean_object* v_x_7_, lean_object* v_x_8_, lean_object* v_x_9_){
_start:
{
lean_object* v_res_10_; 
v_res_10_ = lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit___redArg___lam__0(v_x_6_, v_x_7_, v_x_8_, v_x_9_);
lean_dec(v_x_9_);
lean_dec(v_x_8_);
lean_dec(v_x_7_);
lean_dec(v_x_6_);
return v_res_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit___redArg(lean_object* v_L_12_){
_start:
{
lean_object* v_kf_13_; lean_object* v_sd_14_; lean_object* v_G_15_; lean_object* v_00_u0394W_16_; lean_object* v___x_18_; uint8_t v_isShared_19_; uint8_t v_isSharedCheck_24_; 
v_kf_13_ = lean_ctor_get(v_L_12_, 0);
v_sd_14_ = lean_ctor_get(v_L_12_, 1);
v_G_15_ = lean_ctor_get(v_L_12_, 3);
v_00_u0394W_16_ = lean_ctor_get(v_L_12_, 4);
v_isSharedCheck_24_ = !lean_is_exclusive(v_L_12_);
if (v_isSharedCheck_24_ == 0)
{
lean_object* v_unused_25_; 
v_unused_25_ = lean_ctor_get(v_L_12_, 2);
lean_dec(v_unused_25_);
v___x_18_ = v_L_12_;
v_isShared_19_ = v_isSharedCheck_24_;
goto v_resetjp_17_;
}
else
{
lean_inc(v_00_u0394W_16_);
lean_inc(v_G_15_);
lean_inc(v_sd_14_);
lean_inc(v_kf_13_);
lean_dec(v_L_12_);
v___x_18_ = lean_box(0);
v_isShared_19_ = v_isSharedCheck_24_;
goto v_resetjp_17_;
}
v_resetjp_17_:
{
lean_object* v___f_20_; lean_object* v___x_22_; 
v___f_20_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit___redArg___closed__0));
if (v_isShared_19_ == 0)
{
lean_ctor_set(v___x_18_, 2, v___f_20_);
v___x_22_ = v___x_18_;
goto v_reusejp_21_;
}
else
{
lean_object* v_reuseFailAlloc_23_; 
v_reuseFailAlloc_23_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v_reuseFailAlloc_23_, 0, v_kf_13_);
lean_ctor_set(v_reuseFailAlloc_23_, 1, v_sd_14_);
lean_ctor_set(v_reuseFailAlloc_23_, 2, v___f_20_);
lean_ctor_set(v_reuseFailAlloc_23_, 3, v_G_15_);
lean_ctor_set(v_reuseFailAlloc_23_, 4, v_00_u0394W_16_);
v___x_22_ = v_reuseFailAlloc_23_;
goto v_reusejp_21_;
}
v_reusejp_21_:
{
return v___x_22_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit(lean_object* v_00_u03a9_26_, lean_object* v_m_27_, lean_object* v_nn_28_, lean_object* v_L_29_){
_start:
{
lean_object* v___x_30_; 
v___x_30_ = lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit___redArg(v_L_29_);
return v___x_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit___boxed(lean_object* v_00_u03a9_31_, lean_object* v_m_32_, lean_object* v_nn_33_, lean_object* v_L_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_Rules_Trained_zeroInit(v_00_u03a9_31_, v_m_32_, v_nn_33_, v_L_34_);
lean_dec_ref(v_nn_33_);
lean_dec_ref(v_m_32_);
return v_res_35_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_Node(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_OpNorm(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_UpdateActions_Actions(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_ActionsTrained(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_Node(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_OpNorm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_UpdateActions_Actions(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
