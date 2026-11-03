// Lean compiler output
// Module: TensorEngine.Proofs.NormAdam.Network
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.NormAdam.IdealPL public import TensorEngine.Proofs.NormAdam.Run public import TensorEngine.Proofs.NormLimit.ScaleFn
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
lean_object* lp_mathlib_Matrix_vecEmpty___boxed(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_mathlib_Matrix_vecCons___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* l_Fin_cases___redArg(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Matrix_vecEmpty___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___boxed(lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__1(void){
_start:
{
lean_object* v___x_2_; lean_object* v___x_3_; lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_2_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__0));
v___x_3_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_4_ = lean_unsigned_to_nat(0u);
v___x_5_ = lean_alloc_closure((void*)(lp_mathlib_Matrix_vecCons___boxed), 5, 4);
lean_closure_set(v___x_5_, 0, lean_box(0));
lean_closure_set(v___x_5_, 1, v___x_4_);
lean_closure_set(v___x_5_, 2, v___x_3_);
lean_closure_set(v___x_5_, 3, v___x_2_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0(lean_object* v_a_6_){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_8_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__1, &lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___closed__1);
v___x_9_ = l_Fin_cases___redArg(v___x_7_, v___x_8_, v_a_6_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0___boxed(lean_object* v_a_10_){
_start:
{
lean_object* v_res_11_; 
v_res_11_ = lp_TensorEngine_TensorEngine_Programs_NormAdamExec_x0(v_a_10_);
lean_dec(v_a_10_);
return v_res_11_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormAdam_IdealPL(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Run(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormLimit_ScaleFn(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Network(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_NormAdam_IdealPL(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Run(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NormLimit_ScaleFn(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
