// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.Heads
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Blocks.Attention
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
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rdc(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rdc___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hMat(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hMat___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hDO(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hDO___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hDI(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hDI___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rdc(lean_object* v_D_1_, lean_object* v_k_2_, lean_object* v_u_3_, lean_object* v_t_4_, lean_object* v_c_5_){
_start:
{
uint8_t v___x_6_; 
v___x_6_ = lean_nat_dec_lt(v_t_4_, v_k_2_);
if (v___x_6_ == 0)
{
lean_object* v___x_7_; 
lean_dec(v_c_5_);
lean_dec(v_t_4_);
lean_dec(v_u_3_);
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_7_;
}
else
{
uint8_t v___x_8_; 
v___x_8_ = lean_nat_dec_lt(v_c_5_, v_D_1_);
if (v___x_8_ == 0)
{
lean_object* v___x_9_; 
lean_dec(v_c_5_);
lean_dec(v_t_4_);
lean_dec(v_u_3_);
v___x_9_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_9_;
}
else
{
lean_object* v___x_10_; 
v___x_10_ = lean_apply_2(v_u_3_, v_t_4_, v_c_5_);
return v___x_10_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_rdc___boxed(lean_object* v_D_11_, lean_object* v_k_12_, lean_object* v_u_13_, lean_object* v_t_14_, lean_object* v_c_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Blocks_rdc(v_D_11_, v_k_12_, v_u_13_, v_t_14_, v_c_15_);
lean_dec(v_k_12_);
lean_dec(v_D_11_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hMat(lean_object* v_S_17_, lean_object* v_k_18_){
_start:
{
uint8_t v___x_19_; 
v___x_19_ = lean_nat_dec_lt(v_k_18_, v_S_17_);
if (v___x_19_ == 0)
{
lean_object* v___x_20_; lean_object* v___x_21_; uint8_t v___x_22_; 
v___x_20_ = lean_unsigned_to_nat(2u);
v___x_21_ = lean_nat_mul(v___x_20_, v_S_17_);
v___x_22_ = lean_nat_dec_lt(v_k_18_, v___x_21_);
lean_dec(v___x_21_);
if (v___x_22_ == 0)
{
lean_object* v___x_23_; lean_object* v___x_24_; uint8_t v___x_25_; 
v___x_23_ = lean_unsigned_to_nat(3u);
v___x_24_ = lean_nat_mul(v___x_23_, v_S_17_);
v___x_25_ = lean_nat_dec_lt(v_k_18_, v___x_24_);
lean_dec(v___x_24_);
if (v___x_25_ == 0)
{
lean_object* v___x_26_; lean_object* v___x_27_; uint8_t v___x_28_; 
v___x_26_ = lean_unsigned_to_nat(4u);
v___x_27_ = lean_nat_mul(v___x_26_, v_S_17_);
v___x_28_ = lean_nat_dec_lt(v_k_18_, v___x_27_);
lean_dec(v___x_27_);
if (v___x_28_ == 0)
{
lean_object* v___x_29_; 
v___x_29_ = lean_nat_add(v_S_17_, v___x_23_);
return v___x_29_;
}
else
{
lean_object* v___x_30_; 
v___x_30_ = lean_nat_add(v_S_17_, v___x_20_);
return v___x_30_;
}
}
else
{
lean_object* v___x_31_; lean_object* v___x_32_; 
v___x_31_ = lean_unsigned_to_nat(1u);
v___x_32_ = lean_nat_add(v_S_17_, v___x_31_);
return v___x_32_;
}
}
else
{
lean_inc(v_S_17_);
return v_S_17_;
}
}
else
{
lean_inc(v_k_18_);
return v_k_18_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hMat___boxed(lean_object* v_S_33_, lean_object* v_k_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_Blocks_hMat(v_S_33_, v_k_34_);
lean_dec(v_k_34_);
lean_dec(v_S_33_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hDO(lean_object* v_S_36_, lean_object* v_g_37_, lean_object* v_dh_38_, lean_object* v_w_39_){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; uint8_t v___x_42_; 
v___x_40_ = lean_unsigned_to_nat(1u);
v___x_41_ = lean_nat_add(v_S_36_, v___x_40_);
v___x_42_ = lean_nat_dec_eq(v_w_39_, v___x_41_);
lean_dec(v___x_41_);
if (v___x_42_ == 0)
{
lean_object* v___x_43_; lean_object* v___x_44_; uint8_t v___x_45_; 
v___x_43_ = lean_unsigned_to_nat(2u);
v___x_44_ = lean_nat_add(v_S_36_, v___x_43_);
v___x_45_ = lean_nat_dec_eq(v_w_39_, v___x_44_);
lean_dec(v___x_44_);
if (v___x_45_ == 0)
{
lean_object* v___x_46_; 
v___x_46_ = lean_nat_mul(v_g_37_, v_dh_38_);
return v___x_46_;
}
else
{
lean_inc(v_dh_38_);
return v_dh_38_;
}
}
else
{
lean_inc(v_dh_38_);
return v_dh_38_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hDO___boxed(lean_object* v_S_47_, lean_object* v_g_48_, lean_object* v_dh_49_, lean_object* v_w_50_){
_start:
{
lean_object* v_res_51_; 
v_res_51_ = lp_TensorEngine_TensorEngine_Blocks_hDO(v_S_47_, v_g_48_, v_dh_49_, v_w_50_);
lean_dec(v_w_50_);
lean_dec(v_dh_49_);
lean_dec(v_g_48_);
lean_dec(v_S_47_);
return v_res_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hDI(lean_object* v_S_52_, lean_object* v_g_53_, lean_object* v_dh_54_, lean_object* v_w_55_){
_start:
{
uint8_t v___x_56_; 
v___x_56_ = lean_nat_dec_lt(v_w_55_, v_S_52_);
if (v___x_56_ == 0)
{
lean_object* v___x_57_; 
v___x_57_ = lean_nat_mul(v_g_53_, v_dh_54_);
return v___x_57_;
}
else
{
lean_object* v___x_58_; 
v___x_58_ = lean_unsigned_to_nat(1u);
return v___x_58_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hDI___boxed(lean_object* v_S_59_, lean_object* v_g_60_, lean_object* v_dh_61_, lean_object* v_w_62_){
_start:
{
lean_object* v_res_63_; 
v_res_63_ = lp_TensorEngine_TensorEngine_Blocks_hDI(v_S_59_, v_g_60_, v_dh_61_, v_w_62_);
lean_dec(v_w_62_);
lean_dec(v_dh_61_);
lean_dec(v_g_60_);
lean_dec(v_S_59_);
return v_res_63_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Attention(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Heads(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Attention(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
