// Lean compiler output
// Module: TensorEngine.Proofs.ErfBridge.Chain
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.ErfBridge.Alg public import TensorEngine.Proofs.ErfBridge.Moments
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Chain_0__TensorEngine_ErfBridge_Dq_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Chain_0__TensorEngine_ErfBridge_Dq_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Chain_0__TensorEngine_ErfBridge_Dq_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Chain_0__TensorEngine_ErfBridge_Dq_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Chain_0__TensorEngine_ErfBridge_Dq_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_, lean_object* v_h__3_4_){
_start:
{
lean_object* v_zero_5_; uint8_t v_isZero_6_; 
v_zero_5_ = lean_unsigned_to_nat(0u);
v_isZero_6_ = lean_nat_dec_eq(v_x_1_, v_zero_5_);
if (v_isZero_6_ == 1)
{
lean_object* v___x_7_; lean_object* v___x_8_; 
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
v___x_7_ = lean_box(0);
v___x_8_ = lean_apply_1(v_h__1_2_, v___x_7_);
return v___x_8_;
}
else
{
lean_object* v_one_9_; lean_object* v_n_10_; uint8_t v_isZero_11_; 
lean_dec(v_h__1_2_);
v_one_9_ = lean_unsigned_to_nat(1u);
v_n_10_ = lean_nat_sub(v_x_1_, v_one_9_);
v_isZero_11_ = lean_nat_dec_eq(v_n_10_, v_zero_5_);
if (v_isZero_11_ == 1)
{
lean_object* v___x_12_; lean_object* v___x_13_; 
lean_dec(v_n_10_);
lean_dec(v_h__3_4_);
v___x_12_ = lean_box(0);
v___x_13_ = lean_apply_1(v_h__2_3_, v___x_12_);
return v___x_13_;
}
else
{
lean_object* v_n_14_; lean_object* v___x_15_; 
lean_dec(v_h__2_3_);
v_n_14_ = lean_nat_sub(v_n_10_, v_one_9_);
lean_dec(v_n_10_);
v___x_15_ = lean_apply_1(v_h__3_4_, v_n_14_);
return v___x_15_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Chain_0__TensorEngine_ErfBridge_Dq_match__1_splitter___redArg___boxed(lean_object* v_x_16_, lean_object* v_h__1_17_, lean_object* v_h__2_18_, lean_object* v_h__3_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Chain_0__TensorEngine_ErfBridge_Dq_match__1_splitter___redArg(v_x_16_, v_h__1_17_, v_h__2_18_, v_h__3_19_);
lean_dec(v_x_16_);
return v_res_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Chain_0__TensorEngine_ErfBridge_Dq_match__1_splitter(lean_object* v_motive_21_, lean_object* v_x_22_, lean_object* v_h__1_23_, lean_object* v_h__2_24_, lean_object* v_h__3_25_){
_start:
{
lean_object* v_zero_26_; uint8_t v_isZero_27_; 
v_zero_26_ = lean_unsigned_to_nat(0u);
v_isZero_27_ = lean_nat_dec_eq(v_x_22_, v_zero_26_);
if (v_isZero_27_ == 1)
{
lean_object* v___x_28_; lean_object* v___x_29_; 
lean_dec(v_h__3_25_);
lean_dec(v_h__2_24_);
v___x_28_ = lean_box(0);
v___x_29_ = lean_apply_1(v_h__1_23_, v___x_28_);
return v___x_29_;
}
else
{
lean_object* v_one_30_; lean_object* v_n_31_; uint8_t v_isZero_32_; 
lean_dec(v_h__1_23_);
v_one_30_ = lean_unsigned_to_nat(1u);
v_n_31_ = lean_nat_sub(v_x_22_, v_one_30_);
v_isZero_32_ = lean_nat_dec_eq(v_n_31_, v_zero_26_);
if (v_isZero_32_ == 1)
{
lean_object* v___x_33_; lean_object* v___x_34_; 
lean_dec(v_n_31_);
lean_dec(v_h__3_25_);
v___x_33_ = lean_box(0);
v___x_34_ = lean_apply_1(v_h__2_24_, v___x_33_);
return v___x_34_;
}
else
{
lean_object* v_n_35_; lean_object* v___x_36_; 
lean_dec(v_h__2_24_);
v_n_35_ = lean_nat_sub(v_n_31_, v_one_30_);
lean_dec(v_n_31_);
v___x_36_ = lean_apply_1(v_h__3_25_, v_n_35_);
return v___x_36_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Chain_0__TensorEngine_ErfBridge_Dq_match__1_splitter___boxed(lean_object* v_motive_37_, lean_object* v_x_38_, lean_object* v_h__1_39_, lean_object* v_h__2_40_, lean_object* v_h__3_41_){
_start:
{
lean_object* v_res_42_; 
v_res_42_ = lp_TensorEngine___private_TensorEngine_Proofs_ErfBridge_Chain_0__TensorEngine_ErfBridge_Dq_match__1_splitter(v_motive_37_, v_x_38_, v_h__1_39_, v_h__2_40_, v_h__3_41_);
lean_dec(v_x_38_);
return v_res_42_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ErfBridge_Alg(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ErfBridge_Moments(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_ErfBridge_Chain(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_ErfBridge_Alg(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ErfBridge_Moments(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
