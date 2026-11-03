// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Univ.Haar.Witness
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Degenerate.Transpose public import TensorEngine.Proofs.Programs.Stability.Defs public import TensorEngine.Proofs.Programs.Univ.Haar.Layered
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witMat___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witMat___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witMat(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witMat___boxed(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witTr(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witTr___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witPhi(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witPhi___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Haar_Witness_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Haar_Witness_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Haar_Witness_0__TensorEngine_Programs_gvarsT_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Haar_Witness_0__TensorEngine_Programs_gvarsT_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witMat___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(1u);
v___x_2_ = lean_unsigned_to_nat(0u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witMat(lean_object* v_x_4_){
_start:
{
lean_object* v___x_5_; 
v___x_5_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witMat___closed__0, &lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witMat___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witMat___closed__0);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witMat___boxed(lean_object* v_x_6_){
_start:
{
lean_object* v_res_7_; 
v_res_7_ = lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witMat(v_x_6_);
lean_dec(v_x_6_);
return v_res_7_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witTr(lean_object* v_k_8_){
_start:
{
lean_object* v___x_9_; uint8_t v___x_10_; 
v___x_9_ = lean_unsigned_to_nat(1u);
v___x_10_ = lean_nat_dec_eq(v_k_8_, v___x_9_);
return v___x_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witTr___boxed(lean_object* v_k_11_){
_start:
{
uint8_t v_res_12_; lean_object* v_r_13_; 
v_res_12_ = lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witTr(v_k_11_);
lean_dec(v_k_11_);
v_r_13_ = lean_box(v_res_12_);
return v_r_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witPhi(lean_object* v_k_14_, lean_object* v_u_15_){
_start:
{
lean_object* v___x_16_; uint8_t v___x_17_; 
v___x_16_ = lean_unsigned_to_nat(0u);
v___x_17_ = lean_nat_dec_eq(v_k_14_, v___x_16_);
if (v___x_17_ == 0)
{
lean_object* v___x_18_; 
v___x_18_ = lean_apply_1(v_u_15_, v___x_16_);
return v___x_18_;
}
else
{
lean_object* v___x_19_; 
lean_dec(v_u_15_);
v___x_19_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_19_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witPhi___boxed(lean_object* v_k_20_, lean_object* v_u_21_){
_start:
{
lean_object* v_res_22_; 
v_res_22_ = lp_TensorEngine_TensorEngine_Programs_Univ_Haar_witPhi(v_k_20_, v_u_21_);
lean_dec(v_k_20_);
return v_res_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Haar_Witness_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg(lean_object* v_x_23_, lean_object* v_h__1_24_, lean_object* v_h__2_25_){
_start:
{
lean_object* v_zero_26_; uint8_t v_isZero_27_; 
v_zero_26_ = lean_unsigned_to_nat(0u);
v_isZero_27_ = lean_nat_dec_eq(v_x_23_, v_zero_26_);
if (v_isZero_27_ == 1)
{
lean_object* v___x_28_; lean_object* v___x_29_; 
lean_dec(v_h__2_25_);
v___x_28_ = lean_box(0);
v___x_29_ = lean_apply_1(v_h__1_24_, v___x_28_);
return v___x_29_;
}
else
{
lean_object* v_one_30_; lean_object* v_n_31_; lean_object* v___x_32_; 
lean_dec(v_h__1_24_);
v_one_30_ = lean_unsigned_to_nat(1u);
v_n_31_ = lean_nat_sub(v_x_23_, v_one_30_);
v___x_32_ = lean_apply_1(v_h__2_25_, v_n_31_);
return v___x_32_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Haar_Witness_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg___boxed(lean_object* v_x_33_, lean_object* v_h__1_34_, lean_object* v_h__2_35_){
_start:
{
lean_object* v_res_36_; 
v_res_36_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Haar_Witness_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg(v_x_33_, v_h__1_34_, v_h__2_35_);
lean_dec(v_x_33_);
return v_res_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Haar_Witness_0__TensorEngine_Programs_gvarsT_match__1_splitter(lean_object* v_motive_37_, lean_object* v_x_38_, lean_object* v_h__1_39_, lean_object* v_h__2_40_){
_start:
{
lean_object* v_zero_41_; uint8_t v_isZero_42_; 
v_zero_41_ = lean_unsigned_to_nat(0u);
v_isZero_42_ = lean_nat_dec_eq(v_x_38_, v_zero_41_);
if (v_isZero_42_ == 1)
{
lean_object* v___x_43_; lean_object* v___x_44_; 
lean_dec(v_h__2_40_);
v___x_43_ = lean_box(0);
v___x_44_ = lean_apply_1(v_h__1_39_, v___x_43_);
return v___x_44_;
}
else
{
lean_object* v_one_45_; lean_object* v_n_46_; lean_object* v___x_47_; 
lean_dec(v_h__1_39_);
v_one_45_ = lean_unsigned_to_nat(1u);
v_n_46_ = lean_nat_sub(v_x_38_, v_one_45_);
v___x_47_ = lean_apply_1(v_h__2_40_, v_n_46_);
return v___x_47_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Haar_Witness_0__TensorEngine_Programs_gvarsT_match__1_splitter___boxed(lean_object* v_motive_48_, lean_object* v_x_49_, lean_object* v_h__1_50_, lean_object* v_h__2_51_){
_start:
{
lean_object* v_res_52_; 
v_res_52_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Haar_Witness_0__TensorEngine_Programs_gvarsT_match__1_splitter(v_motive_48_, v_x_49_, v_h__1_50_, v_h__2_51_);
lean_dec(v_x_49_);
return v_res_52_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_Transpose(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Defs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Haar_Layered(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Haar_Witness(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_Transpose(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Haar_Layered(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
