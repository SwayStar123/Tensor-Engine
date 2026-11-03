// Lean compiler output
// Module: TensorEngine.Proofs.StreamTransport.Seg
// Imports: public import Init public meta import Init public import Mathlib.Algebra.Group.Nat.Defs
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
lean_object* lp_mathlib_Monoid_toMulOneClass___redArg(lean_object*);
lean_object* lp_mathlib_MulOneClass_toMulOne___redArg(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_StreamTransport_seg___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_StreamTransport_seg___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_StreamTransport_seg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_StreamTransport_seg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_StreamTransport_seg___redArg(lean_object* v_inst_1_, lean_object* v_A_2_, lean_object* v_l_3_, lean_object* v_x_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v_toOne_7_; lean_object* v_toMul_8_; lean_object* v_zero_9_; uint8_t v_isZero_10_; 
v___x_5_ = lp_mathlib_Monoid_toMulOneClass___redArg(v_inst_1_);
v___x_6_ = lp_mathlib_MulOneClass_toMulOne___redArg(v___x_5_);
v_toOne_7_ = lean_ctor_get(v___x_6_, 0);
lean_inc(v_toOne_7_);
v_toMul_8_ = lean_ctor_get(v___x_6_, 1);
lean_inc(v_toMul_8_);
lean_dec_ref(v___x_6_);
v_zero_9_ = lean_unsigned_to_nat(0u);
v_isZero_10_ = lean_nat_dec_eq(v_x_4_, v_zero_9_);
if (v_isZero_10_ == 1)
{
lean_dec(v_toMul_8_);
lean_dec(v_A_2_);
return v_toOne_7_;
}
else
{
lean_object* v_one_11_; lean_object* v_n_12_; lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___x_16_; 
lean_dec(v_toOne_7_);
v_one_11_ = lean_unsigned_to_nat(1u);
v_n_12_ = lean_nat_sub(v_x_4_, v_one_11_);
v___x_13_ = lean_nat_add(v_l_3_, v_n_12_);
lean_inc(v_A_2_);
v___x_14_ = lean_apply_1(v_A_2_, v___x_13_);
v___x_15_ = lp_TensorEngine_TensorEngine_StreamTransport_seg___redArg(v_inst_1_, v_A_2_, v_l_3_, v_n_12_);
lean_dec(v_n_12_);
v___x_16_ = lean_apply_2(v_toMul_8_, v___x_14_, v___x_15_);
return v___x_16_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_StreamTransport_seg___redArg___boxed(lean_object* v_inst_17_, lean_object* v_A_18_, lean_object* v_l_19_, lean_object* v_x_20_){
_start:
{
lean_object* v_res_21_; 
v_res_21_ = lp_TensorEngine_TensorEngine_StreamTransport_seg___redArg(v_inst_17_, v_A_18_, v_l_19_, v_x_20_);
lean_dec(v_x_20_);
lean_dec(v_l_19_);
lean_dec_ref(v_inst_17_);
return v_res_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_StreamTransport_seg(lean_object* v_R_22_, lean_object* v_inst_23_, lean_object* v_A_24_, lean_object* v_l_25_, lean_object* v_x_26_){
_start:
{
lean_object* v___x_27_; 
v___x_27_ = lp_TensorEngine_TensorEngine_StreamTransport_seg___redArg(v_inst_23_, v_A_24_, v_l_25_, v_x_26_);
return v___x_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_StreamTransport_seg___boxed(lean_object* v_R_28_, lean_object* v_inst_29_, lean_object* v_A_30_, lean_object* v_l_31_, lean_object* v_x_32_){
_start:
{
lean_object* v_res_33_; 
v_res_33_ = lp_TensorEngine_TensorEngine_StreamTransport_seg(v_R_28_, v_inst_29_, v_A_30_, v_l_31_, v_x_32_);
lean_dec(v_x_32_);
lean_dec(v_l_31_);
lean_dec_ref(v_inst_29_);
return v_res_33_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_Group_Nat_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_StreamTransport_Seg(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_Group_Nat_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
