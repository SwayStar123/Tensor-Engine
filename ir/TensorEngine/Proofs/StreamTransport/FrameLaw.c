// Lean compiler output
// Module: TensorEngine.Proofs.StreamTransport.FrameLaw
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.StreamTransport.IndepProduct public import Mathlib.Probability.IdentDistrib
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
lean_object* lean_nat_sub(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_StreamTransport_chainState___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_StreamTransport_chainState___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_StreamTransport_chainState(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_StreamTransport_chainState___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_StreamTransport_chainState___redArg(lean_object* v_s0_1_, lean_object* v_00_u03c4_2_, lean_object* v_W_3_, lean_object* v_x_4_, lean_object* v_a_5_){
_start:
{
lean_object* v_zero_6_; uint8_t v_isZero_7_; 
v_zero_6_ = lean_unsigned_to_nat(0u);
v_isZero_7_ = lean_nat_dec_eq(v_x_4_, v_zero_6_);
if (v_isZero_7_ == 1)
{
lean_dec(v_a_5_);
lean_dec(v_W_3_);
lean_dec(v_00_u03c4_2_);
lean_inc(v_s0_1_);
return v_s0_1_;
}
else
{
lean_object* v_one_8_; lean_object* v_n_9_; lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___x_12_; 
v_one_8_ = lean_unsigned_to_nat(1u);
v_n_9_ = lean_nat_sub(v_x_4_, v_one_8_);
lean_inc(v_a_5_);
lean_inc(v_W_3_);
lean_inc(v_00_u03c4_2_);
v___x_10_ = lp_TensorEngine_TensorEngine_StreamTransport_chainState___redArg(v_s0_1_, v_00_u03c4_2_, v_W_3_, v_n_9_, v_a_5_);
v___x_11_ = lean_apply_2(v_W_3_, v_n_9_, v_a_5_);
v___x_12_ = lean_apply_2(v_00_u03c4_2_, v___x_10_, v___x_11_);
return v___x_12_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_StreamTransport_chainState___redArg___boxed(lean_object* v_s0_13_, lean_object* v_00_u03c4_14_, lean_object* v_W_15_, lean_object* v_x_16_, lean_object* v_a_17_){
_start:
{
lean_object* v_res_18_; 
v_res_18_ = lp_TensorEngine_TensorEngine_StreamTransport_chainState___redArg(v_s0_13_, v_00_u03c4_14_, v_W_15_, v_x_16_, v_a_17_);
lean_dec(v_x_16_);
lean_dec(v_s0_13_);
return v_res_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_StreamTransport_chainState(lean_object* v_00_u03a9_19_, lean_object* v_00_U0001d4ae_20_, lean_object* v_00_U0001d4b2_21_, lean_object* v_s0_22_, lean_object* v_00_u03c4_23_, lean_object* v_W_24_, lean_object* v_x_25_, lean_object* v_a_26_){
_start:
{
lean_object* v___x_27_; 
v___x_27_ = lp_TensorEngine_TensorEngine_StreamTransport_chainState___redArg(v_s0_22_, v_00_u03c4_23_, v_W_24_, v_x_25_, v_a_26_);
return v___x_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_StreamTransport_chainState___boxed(lean_object* v_00_u03a9_28_, lean_object* v_00_U0001d4ae_29_, lean_object* v_00_U0001d4b2_30_, lean_object* v_s0_31_, lean_object* v_00_u03c4_32_, lean_object* v_W_33_, lean_object* v_x_34_, lean_object* v_a_35_){
_start:
{
lean_object* v_res_36_; 
v_res_36_ = lp_TensorEngine_TensorEngine_StreamTransport_chainState(v_00_u03a9_28_, v_00_U0001d4ae_29_, v_00_U0001d4b2_30_, v_s0_31_, v_00_u03c4_32_, v_W_33_, v_x_34_, v_a_35_);
lean_dec(v_x_34_);
lean_dec(v_s0_31_);
return v_res_36_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_StreamTransport_IndepProduct(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_IdentDistrib(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_StreamTransport_FrameLaw(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_StreamTransport_IndepProduct(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_IdentDistrib(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
