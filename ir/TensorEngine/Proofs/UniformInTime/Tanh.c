// Lean compiler output
// Module: TensorEngine.Proofs.UniformInTime.Tanh
// Imports: public import Init public meta import Init public import Mathlib.Analysis.CStarAlgebra.Matrix public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp public import Mathlib.Analysis.SpecialFunctions.Artanh public import TensorEngine.Proofs.UniformInTime.Core public import TensorEngine.Proofs.Programs.General.X.MlpDefs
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
lean_object* l_Fin_cases___redArg(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_A___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_A(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_A___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___lam__0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___lam__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_A___redArg(lean_object* v_00_u03b8_1_, lean_object* v_i_2_, lean_object* v_j_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_4_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_4_, 0, v_i_2_);
lean_ctor_set(v___x_4_, 1, v_j_3_);
v___x_5_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_5_, 0, v___x_4_);
v___x_6_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_6_, 0, v___x_5_);
v___x_7_ = lean_apply_1(v_00_u03b8_1_, v___x_6_);
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_A(lean_object* v_n_8_, lean_object* v_00_u03b8_9_, lean_object* v_i_10_, lean_object* v_j_11_){
_start:
{
lean_object* v___x_12_; 
v___x_12_ = lp_TensorEngine_TensorEngine_UniformInTime_Tanh_A___redArg(v_00_u03b8_9_, v_i_10_, v_j_11_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_A___boxed(lean_object* v_n_13_, lean_object* v_00_u03b8_14_, lean_object* v_i_15_, lean_object* v_j_16_){
_start:
{
lean_object* v_res_17_; 
v_res_17_ = lp_TensorEngine_TensorEngine_UniformInTime_Tanh_A(v_n_13_, v_00_u03b8_14_, v_i_15_, v_j_16_);
lean_dec(v_n_13_);
return v_res_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___lam__0(lean_object* v___y_18_){
_start:
{
lean_internal_panic_unreachable();
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___lam__0___boxed(lean_object* v___y_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___lam__0(v___y_19_);
lean_dec(v___y_19_);
return v_res_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___lam__1(lean_object* v___x_21_, lean_object* v___f_22_, lean_object* v___y_23_){
_start:
{
lean_object* v___x_24_; 
v___x_24_ = l_Fin_cases___redArg(v___x_21_, v___f_22_, v___y_23_);
return v___x_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___lam__1___boxed(lean_object* v___x_25_, lean_object* v___f_26_, lean_object* v___y_27_){
_start:
{
lean_object* v_res_28_; 
v_res_28_ = lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___lam__1(v___x_25_, v___f_26_, v___y_27_);
lean_dec(v___y_27_);
lean_dec(v___x_25_);
return v_res_28_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___closed__1(void){
_start:
{
lean_object* v___f_30_; lean_object* v___x_31_; lean_object* v___f_32_; 
v___f_30_ = ((lean_object*)(lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___closed__0));
v___x_31_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___f_32_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___lam__1___boxed), 3, 2);
lean_closure_set(v___f_32_, 0, v___x_31_);
lean_closure_set(v___f_32_, 1, v___f_30_);
return v___f_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input(lean_object* v_a_33_){
_start:
{
lean_object* v___x_34_; lean_object* v___f_35_; lean_object* v___x_36_; 
v___x_34_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___f_35_ = lean_obj_once(&lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___closed__1, &lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___closed__1_once, _init_lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___closed__1);
v___x_36_ = l_Fin_cases___redArg(v___x_34_, v___f_35_, v_a_33_);
return v___x_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input___boxed(lean_object* v_a_37_){
_start:
{
lean_object* v_res_38_; 
v_res_38_ = lp_TensorEngine_TensorEngine_UniformInTime_Tanh_input(v_a_37_);
lean_dec(v_a_37_);
return v_res_38_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_CStarAlgebra_Matrix(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_SpecialFunctions_Trigonometric_DerivHyp(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_SpecialFunctions_Artanh(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_UniformInTime_Core(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpDefs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_UniformInTime_Tanh(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_CStarAlgebra_Matrix(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Analysis_SpecialFunctions_Trigonometric_DerivHyp(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Analysis_SpecialFunctions_Artanh(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_UniformInTime_Core(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
