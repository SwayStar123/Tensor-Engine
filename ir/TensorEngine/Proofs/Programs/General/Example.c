// Lean compiler output
// Module: TensorEngine.Proofs.Programs.General.Example
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.General.Algebra public import TensorEngine.Proofs.Programs.Kernel public import TensorEngine.Proofs.Programs.Transpose.Defs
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
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_matG___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_matG___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_matG___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_matG___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_matG(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_matG___boxed(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_trG(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_trG___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_Example_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_Example_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_Example_0__TensorEngine_Programs_gvarsT_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_Example_0__TensorEngine_Programs_gvarsT_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_matG___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(2u);
v___x_2_ = lean_unsigned_to_nat(1u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_matG___closed__1(void){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_4_ = lean_unsigned_to_nat(2u);
v___x_5_ = lean_unsigned_to_nat(0u);
v___x_6_ = lean_nat_mod(v___x_5_, v___x_4_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_matG(lean_object* v_k_7_){
_start:
{
lean_object* v___x_8_; uint8_t v___x_9_; 
v___x_8_ = lean_unsigned_to_nat(0u);
v___x_9_ = lean_nat_dec_eq(v_k_7_, v___x_8_);
if (v___x_9_ == 0)
{
lean_object* v___x_10_; 
v___x_10_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_matG___closed__0, &lp_TensorEngine_TensorEngine_Programs_matG___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_matG___closed__0);
return v___x_10_;
}
else
{
lean_object* v___x_11_; 
v___x_11_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_matG___closed__1, &lp_TensorEngine_TensorEngine_Programs_matG___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_matG___closed__1);
return v___x_11_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_matG___boxed(lean_object* v_k_12_){
_start:
{
lean_object* v_res_13_; 
v_res_13_ = lp_TensorEngine_TensorEngine_Programs_matG(v_k_12_);
lean_dec(v_k_12_);
return v_res_13_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_trG(lean_object* v_k_14_){
_start:
{
lean_object* v___x_15_; uint8_t v___x_16_; 
v___x_15_ = lean_unsigned_to_nat(2u);
v___x_16_ = lean_nat_dec_eq(v_k_14_, v___x_15_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_trG___boxed(lean_object* v_k_17_){
_start:
{
uint8_t v_res_18_; lean_object* v_r_19_; 
v_res_18_ = lp_TensorEngine_TensorEngine_Programs_trG(v_k_17_);
lean_dec(v_k_17_);
v_r_19_ = lean_box(v_res_18_);
return v_r_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_Example_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg(lean_object* v_x_20_, lean_object* v_h__1_21_, lean_object* v_h__2_22_){
_start:
{
lean_object* v_zero_23_; uint8_t v_isZero_24_; 
v_zero_23_ = lean_unsigned_to_nat(0u);
v_isZero_24_ = lean_nat_dec_eq(v_x_20_, v_zero_23_);
if (v_isZero_24_ == 1)
{
lean_object* v___x_25_; lean_object* v___x_26_; 
lean_dec(v_h__2_22_);
v___x_25_ = lean_box(0);
v___x_26_ = lean_apply_1(v_h__1_21_, v___x_25_);
return v___x_26_;
}
else
{
lean_object* v_one_27_; lean_object* v_n_28_; lean_object* v___x_29_; 
lean_dec(v_h__1_21_);
v_one_27_ = lean_unsigned_to_nat(1u);
v_n_28_ = lean_nat_sub(v_x_20_, v_one_27_);
v___x_29_ = lean_apply_1(v_h__2_22_, v_n_28_);
return v___x_29_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_Example_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg___boxed(lean_object* v_x_30_, lean_object* v_h__1_31_, lean_object* v_h__2_32_){
_start:
{
lean_object* v_res_33_; 
v_res_33_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_Example_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg(v_x_30_, v_h__1_31_, v_h__2_32_);
lean_dec(v_x_30_);
return v_res_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_Example_0__TensorEngine_Programs_gvarsT_match__1_splitter(lean_object* v_motive_34_, lean_object* v_x_35_, lean_object* v_h__1_36_, lean_object* v_h__2_37_){
_start:
{
lean_object* v_zero_38_; uint8_t v_isZero_39_; 
v_zero_38_ = lean_unsigned_to_nat(0u);
v_isZero_39_ = lean_nat_dec_eq(v_x_35_, v_zero_38_);
if (v_isZero_39_ == 1)
{
lean_object* v___x_40_; lean_object* v___x_41_; 
lean_dec(v_h__2_37_);
v___x_40_ = lean_box(0);
v___x_41_ = lean_apply_1(v_h__1_36_, v___x_40_);
return v___x_41_;
}
else
{
lean_object* v_one_42_; lean_object* v_n_43_; lean_object* v___x_44_; 
lean_dec(v_h__1_36_);
v_one_42_ = lean_unsigned_to_nat(1u);
v_n_43_ = lean_nat_sub(v_x_35_, v_one_42_);
v___x_44_ = lean_apply_1(v_h__2_37_, v_n_43_);
return v___x_44_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_Example_0__TensorEngine_Programs_gvarsT_match__1_splitter___boxed(lean_object* v_motive_45_, lean_object* v_x_46_, lean_object* v_h__1_47_, lean_object* v_h__2_48_){
_start:
{
lean_object* v_res_49_; 
v_res_49_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_Example_0__TensorEngine_Programs_gvarsT_match__1_splitter(v_motive_45_, v_x_46_, v_h__1_47_, v_h__2_48_);
lean_dec(v_x_46_);
return v_res_49_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Algebra(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Kernel(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Example(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Algebra(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Kernel(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
