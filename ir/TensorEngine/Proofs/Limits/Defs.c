// Lean compiler output
// Module: TensorEngine.Proofs.Limits.Defs
// Imports: public import Init public meta import Init public import Mathlib.Probability.Distributions.Gaussian.Real public import TensorEngine.Ops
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
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_fanIn(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_fanIn___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_Space_measurableSpace___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_Space_measurableSpace___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_Space_measurableSpace(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_Space_measurableSpace___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_instMeasurableSpaceSpace___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_instMeasurableSpaceSpace___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_instMeasurableSpaceSpace(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_instMeasurableSpaceSpace___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_PSpace_measurableSpace___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_PSpace_measurableSpace___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_PSpace_measurableSpace(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_PSpace_measurableSpace___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_instMeasurableSpacePSpace___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_instMeasurableSpacePSpace___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_instMeasurableSpacePSpace(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_instMeasurableSpacePSpace___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_fanIn(lean_object* v_d0_1_, lean_object* v_n_2_, lean_object* v_x_3_){
_start:
{
lean_object* v_zero_4_; uint8_t v_isZero_5_; 
v_zero_4_ = lean_unsigned_to_nat(0u);
v_isZero_5_ = lean_nat_dec_eq(v_x_3_, v_zero_4_);
if (v_isZero_5_ == 1)
{
lean_inc(v_d0_1_);
return v_d0_1_;
}
else
{
lean_inc(v_n_2_);
return v_n_2_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_fanIn___boxed(lean_object* v_d0_6_, lean_object* v_n_7_, lean_object* v_x_8_){
_start:
{
lean_object* v_res_9_; 
v_res_9_ = lp_TensorEngine_TensorEngine_Limits_fanIn(v_d0_6_, v_n_7_, v_x_8_);
lean_dec(v_x_8_);
lean_dec(v_n_7_);
lean_dec(v_d0_6_);
return v_res_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_Space_measurableSpace___redArg(lean_object* v_x_10_){
_start:
{
lean_object* v___x_11_; lean_object* v_zero_12_; uint8_t v_isZero_13_; 
v___x_11_ = lean_box(0);
v_zero_12_ = lean_unsigned_to_nat(0u);
v_isZero_13_ = lean_nat_dec_eq(v_x_10_, v_zero_12_);
return v___x_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_Space_measurableSpace___redArg___boxed(lean_object* v_x_14_){
_start:
{
lean_object* v_res_15_; 
v_res_15_ = lp_TensorEngine_TensorEngine_Limits_Space_measurableSpace___redArg(v_x_14_);
lean_dec(v_x_14_);
return v_res_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_Space_measurableSpace(lean_object* v_d0_16_, lean_object* v_n_17_, lean_object* v_x_18_){
_start:
{
lean_object* v___x_19_; 
v___x_19_ = lp_TensorEngine_TensorEngine_Limits_Space_measurableSpace___redArg(v_x_18_);
return v___x_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_Space_measurableSpace___boxed(lean_object* v_d0_20_, lean_object* v_n_21_, lean_object* v_x_22_){
_start:
{
lean_object* v_res_23_; 
v_res_23_ = lp_TensorEngine_TensorEngine_Limits_Space_measurableSpace(v_d0_20_, v_n_21_, v_x_22_);
lean_dec(v_x_22_);
lean_dec(v_n_21_);
lean_dec(v_d0_20_);
return v_res_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_instMeasurableSpaceSpace___redArg(lean_object* v_l_24_){
_start:
{
lean_object* v___x_25_; 
v___x_25_ = lp_TensorEngine_TensorEngine_Limits_Space_measurableSpace___redArg(v_l_24_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_instMeasurableSpaceSpace___redArg___boxed(lean_object* v_l_26_){
_start:
{
lean_object* v_res_27_; 
v_res_27_ = lp_TensorEngine_TensorEngine_Limits_instMeasurableSpaceSpace___redArg(v_l_26_);
lean_dec(v_l_26_);
return v_res_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_instMeasurableSpaceSpace(lean_object* v_d0_28_, lean_object* v_n_29_, lean_object* v_l_30_){
_start:
{
lean_object* v___x_31_; 
v___x_31_ = lp_TensorEngine_TensorEngine_Limits_Space_measurableSpace___redArg(v_l_30_);
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_instMeasurableSpaceSpace___boxed(lean_object* v_d0_32_, lean_object* v_n_33_, lean_object* v_l_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_Limits_instMeasurableSpaceSpace(v_d0_32_, v_n_33_, v_l_34_);
lean_dec(v_l_34_);
lean_dec(v_n_33_);
lean_dec(v_d0_32_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_PSpace_measurableSpace___redArg(lean_object* v_x_36_){
_start:
{
lean_object* v___x_37_; lean_object* v_zero_38_; uint8_t v_isZero_39_; 
v___x_37_ = lean_box(0);
v_zero_38_ = lean_unsigned_to_nat(0u);
v_isZero_39_ = lean_nat_dec_eq(v_x_36_, v_zero_38_);
return v___x_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_PSpace_measurableSpace___redArg___boxed(lean_object* v_x_40_){
_start:
{
lean_object* v_res_41_; 
v_res_41_ = lp_TensorEngine_TensorEngine_Limits_PSpace_measurableSpace___redArg(v_x_40_);
lean_dec(v_x_40_);
return v_res_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_PSpace_measurableSpace(lean_object* v_n_42_, lean_object* v_x_43_){
_start:
{
lean_object* v___x_44_; 
v___x_44_ = lp_TensorEngine_TensorEngine_Limits_PSpace_measurableSpace___redArg(v_x_43_);
return v___x_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_PSpace_measurableSpace___boxed(lean_object* v_n_45_, lean_object* v_x_46_){
_start:
{
lean_object* v_res_47_; 
v_res_47_ = lp_TensorEngine_TensorEngine_Limits_PSpace_measurableSpace(v_n_45_, v_x_46_);
lean_dec(v_x_46_);
lean_dec(v_n_45_);
return v_res_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_instMeasurableSpacePSpace___redArg(lean_object* v_k_48_){
_start:
{
lean_object* v___x_49_; 
v___x_49_ = lp_TensorEngine_TensorEngine_Limits_PSpace_measurableSpace___redArg(v_k_48_);
return v___x_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_instMeasurableSpacePSpace___redArg___boxed(lean_object* v_k_50_){
_start:
{
lean_object* v_res_51_; 
v_res_51_ = lp_TensorEngine_TensorEngine_Limits_instMeasurableSpacePSpace___redArg(v_k_50_);
lean_dec(v_k_50_);
return v_res_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_instMeasurableSpacePSpace(lean_object* v_n_52_, lean_object* v_k_53_){
_start:
{
lean_object* v___x_54_; 
v___x_54_ = lp_TensorEngine_TensorEngine_Limits_PSpace_measurableSpace___redArg(v_k_53_);
return v___x_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Limits_instMeasurableSpacePSpace___boxed(lean_object* v_n_55_, lean_object* v_k_56_){
_start:
{
lean_object* v_res_57_; 
v_res_57_ = lp_TensorEngine_TensorEngine_Limits_instMeasurableSpacePSpace(v_n_55_, v_k_56_);
lean_dec(v_k_56_);
lean_dec(v_n_55_);
return v_res_57_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Limits_Defs(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
