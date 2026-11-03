// Lean compiler output
// Module: TensorEngine.Proofs.RatesGeneral.MasterClamp
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RatesGeneral.Param public import TensorEngine.Proofs.Programs.General.X.Congr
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_326038627____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1259013419____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_clampM___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_clampM(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_clampM___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_clampF(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_clampF___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_clampM___redArg(lean_object* v_00_u0398_1_, lean_object* v_m_2_, lean_object* v_b_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___f_5_; lean_object* v___f_6_; lean_object* v___x_7_; lean_object* v___f_8_; lean_object* v___f_9_; 
v___x_4_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___f_5_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_5_, 0, v_00_u0398_1_);
lean_closure_set(v___f_5_, 1, v___x_4_);
lean_inc_ref(v___f_5_);
v___f_6_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_6_, 0, v___f_5_);
v___x_7_ = lean_apply_1(v_m_2_, v_b_3_);
v___f_8_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_326038627____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_8_, 0, v___f_5_);
lean_closure_set(v___f_8_, 1, v___x_7_);
v___f_9_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1259013419____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_9_, 0, v___f_6_);
lean_closure_set(v___f_9_, 1, v___f_8_);
return v___f_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_clampM(lean_object* v_00_u0398_10_, lean_object* v_a_11_, lean_object* v_m_12_, lean_object* v_b_13_){
_start:
{
lean_object* v___x_14_; 
v___x_14_ = lp_TensorEngine_TensorEngine_RatesGen_clampM___redArg(v_00_u0398_10_, v_m_12_, v_b_13_);
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_clampM___boxed(lean_object* v_00_u0398_15_, lean_object* v_a_16_, lean_object* v_m_17_, lean_object* v_b_18_){
_start:
{
lean_object* v_res_19_; 
v_res_19_ = lp_TensorEngine_TensorEngine_RatesGen_clampM(v_00_u0398_15_, v_a_16_, v_m_17_, v_b_18_);
lean_dec(v_a_16_);
return v_res_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_clampF(lean_object* v_00_u0398_20_, lean_object* v_K_21_, lean_object* v_f_22_, lean_object* v_a_23_, lean_object* v_m_24_, lean_object* v_u_25_){
_start:
{
uint8_t v___x_26_; 
v___x_26_ = lean_nat_dec_le(v_a_23_, v_K_21_);
if (v___x_26_ == 0)
{
lean_object* v___x_27_; 
lean_dec(v_u_25_);
lean_dec(v_m_24_);
lean_dec(v_a_23_);
lean_dec(v_f_22_);
lean_dec(v_00_u0398_20_);
v___x_27_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_27_;
}
else
{
lean_object* v___x_28_; lean_object* v___x_29_; 
lean_inc(v_a_23_);
v___x_28_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesGen_clampM___boxed), 4, 3);
lean_closure_set(v___x_28_, 0, v_00_u0398_20_);
lean_closure_set(v___x_28_, 1, v_a_23_);
lean_closure_set(v___x_28_, 2, v_m_24_);
v___x_29_ = lean_apply_3(v_f_22_, v_a_23_, v___x_28_, v_u_25_);
return v___x_29_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_clampF___boxed(lean_object* v_00_u0398_30_, lean_object* v_K_31_, lean_object* v_f_32_, lean_object* v_a_33_, lean_object* v_m_34_, lean_object* v_u_35_){
_start:
{
lean_object* v_res_36_; 
v_res_36_ = lp_TensorEngine_TensorEngine_RatesGen_clampF(v_00_u0398_30_, v_K_31_, v_f_32_, v_a_33_, v_m_34_, v_u_35_);
lean_dec(v_K_31_);
return v_res_36_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RatesGeneral_Param(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_Congr(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RatesGeneral_MasterClamp(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RatesGeneral_Param(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_Congr(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
