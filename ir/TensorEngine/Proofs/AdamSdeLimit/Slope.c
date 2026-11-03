// Lean compiler output
// Module: TensorEngine.Proofs.AdamSdeLimit.Slope
// Imports: public import Init public meta import Init public import Mathlib.Analysis.MeanInequalitiesPow public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus public import TensorEngine.Proofs.AdamSde.Response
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
lean_object* l_instDecidableEqFin___boxed(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Pi_single___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_ek___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_ek___lam__0___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_AdamSdeLimit_ek___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_ek___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_ek(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_ek___lam__0(lean_object* v___x_1_, lean_object* v_i_2_){
_start:
{
lean_inc(v___x_1_);
return v___x_1_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_ek___lam__0___boxed(lean_object* v___x_3_, lean_object* v_i_4_){
_start:
{
lean_object* v_res_5_; 
v_res_5_ = lp_TensorEngine_TensorEngine_AdamSdeLimit_ek___lam__0(v___x_3_, v_i_4_);
lean_dec(v_i_4_);
lean_dec(v___x_3_);
return v_res_5_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_ek___closed__0(void){
_start:
{
lean_object* v___x_6_; lean_object* v___f_7_; 
v___x_6_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___f_7_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamSdeLimit_ek___lam__0___boxed), 2, 1);
lean_closure_set(v___f_7_, 0, v___x_6_);
return v___f_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSdeLimit_ek(lean_object* v_n_8_, lean_object* v_k_9_, lean_object* v_j_10_){
_start:
{
lean_object* v___f_11_; lean_object* v___x_12_; lean_object* v___x_13_; lean_object* v___x_14_; 
v___f_11_ = lean_obj_once(&lp_TensorEngine_TensorEngine_AdamSdeLimit_ek___closed__0, &lp_TensorEngine_TensorEngine_AdamSdeLimit_ek___closed__0_once, _init_lp_TensorEngine_TensorEngine_AdamSdeLimit_ek___closed__0);
v___x_12_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_12_, 0, v_n_8_);
v___x_13_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_14_ = lp_mathlib_Pi_single___redArg(v___f_11_, v___x_12_, v_k_9_, v___x_13_, v_j_10_);
return v___x_14_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_MeanInequalitiesPow(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_IntervalIntegral_FundThmCalculus(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Response(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSdeLimit_Slope(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_MeanInequalitiesPow(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_MeasureTheory_Integral_IntervalIntegral_FundThmCalculus(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Response(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
