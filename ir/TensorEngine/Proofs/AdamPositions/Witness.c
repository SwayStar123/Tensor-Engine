// Lean compiler output
// Module: TensorEngine.Proofs.AdamPositions.Witness
// Imports: public import Init public meta import Init public import Mathlib.Probability.Independence.InfinitePi public import Mathlib.Basic.Real.Sign public import Mathlib.Probability.Distributions.Gaussian.Real public import TensorEngine.Proofs.AdamPositions.Linear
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
lean_object* lp_mathlib_MeasurableSpace_pi(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___lam__1___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___lam__0___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___lam__1___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___closed__0_value)} };
static const lean_object* lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___closed__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_noise___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_noise(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_noise___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___lam__0(lean_object* v___x_1_, lean_object* v_a_2_){
_start:
{
return v___x_1_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___lam__0___boxed(lean_object* v___x_3_, lean_object* v_a_4_){
_start:
{
lean_object* v_res_5_; 
v_res_5_ = lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___lam__0(v___x_3_, v_a_4_);
lean_dec(v_a_4_);
return v_res_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___lam__1(lean_object* v___f_6_, lean_object* v_a_7_){
_start:
{
lean_object* v___x_8_; 
v___x_8_ = lp_mathlib_MeasurableSpace_pi(lean_box(0), lean_box(0), v___f_6_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___lam__1___boxed(lean_object* v___f_9_, lean_object* v_a_10_){
_start:
{
lean_object* v_res_11_; 
v_res_11_ = lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___lam__1(v___f_9_, v_a_10_);
lean_dec(v_a_10_);
lean_dec_ref(v___f_9_);
return v_res_11_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___closed__2(void){
_start:
{
lean_object* v___f_16_; lean_object* v___x_17_; 
v___f_16_ = ((lean_object*)(lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___closed__1));
v___x_17_ = lp_mathlib_MeasurableSpace_pi(lean_box(0), lean_box(0), v___f_16_);
return v___x_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace(lean_object* v_n_18_, lean_object* v_R_19_){
_start:
{
lean_object* v___x_20_; 
v___x_20_ = lean_obj_once(&lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___closed__2, &lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___closed__2_once, _init_lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___closed__2);
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace___boxed(lean_object* v_n_21_, lean_object* v_R_22_){
_start:
{
lean_object* v_res_23_; 
v_res_23_ = lp_TensorEngine_TensorEngine_AdamPositions_instMeasurableSpaceNoiseSpace(v_n_21_, v_R_22_);
lean_dec(v_R_22_);
lean_dec(v_n_21_);
return v_res_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_noise___redArg(lean_object* v_j_24_, lean_object* v_l_25_, lean_object* v_00_u03c9_26_){
_start:
{
lean_object* v___x_27_; 
v___x_27_ = lean_apply_2(v_00_u03c9_26_, v_j_24_, v_l_25_);
return v___x_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_noise(lean_object* v_n_28_, lean_object* v_R_29_, lean_object* v_j_30_, lean_object* v_l_31_, lean_object* v_00_u03c9_32_){
_start:
{
lean_object* v___x_33_; 
v___x_33_ = lean_apply_2(v_00_u03c9_32_, v_j_30_, v_l_31_);
return v___x_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamPositions_noise___boxed(lean_object* v_n_34_, lean_object* v_R_35_, lean_object* v_j_36_, lean_object* v_l_37_, lean_object* v_00_u03c9_38_){
_start:
{
lean_object* v_res_39_; 
v_res_39_ = lp_TensorEngine_TensorEngine_AdamPositions_noise(v_n_34_, v_R_35_, v_j_36_, v_l_37_, v_00_u03c9_38_);
lean_dec(v_R_35_);
lean_dec(v_n_34_);
return v_res_39_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_InfinitePi(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Basic_Real_Sign(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamPositions_Linear(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamPositions_Witness(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Independence_InfinitePi(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Basic_Real_Sign(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamPositions_Linear(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
