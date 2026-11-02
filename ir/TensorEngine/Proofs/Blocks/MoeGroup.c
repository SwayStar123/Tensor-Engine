// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.MoeGroup
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Blocks.Moe public import TensorEngine.Proofs.Blocks.Stat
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
lean_object* lean_nat_mul(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mgDO(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mgDO___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mgDI(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mgDI___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mgDO(lean_object* v_ds_1_, lean_object* v_df_2_, lean_object* v_N_3_, lean_object* v_w_4_){
_start:
{
lean_object* v___x_5_; uint8_t v___x_6_; 
v___x_5_ = lean_unsigned_to_nat(0u);
v___x_6_ = lean_nat_dec_eq(v_w_4_, v___x_5_);
if (v___x_6_ == 0)
{
lean_object* v___x_7_; uint8_t v___x_8_; 
v___x_7_ = lean_unsigned_to_nat(1u);
v___x_8_ = lean_nat_dec_eq(v_w_4_, v___x_7_);
if (v___x_8_ == 0)
{
lean_object* v___x_9_; uint8_t v___x_10_; 
v___x_9_ = lean_unsigned_to_nat(2u);
v___x_10_ = lean_nat_dec_eq(v_w_4_, v___x_9_);
if (v___x_10_ == 0)
{
lean_inc(v_ds_1_);
return v_ds_1_;
}
else
{
lean_object* v___x_11_; 
v___x_11_ = lean_nat_mul(v_N_3_, v_df_2_);
return v___x_11_;
}
}
else
{
lean_inc(v_N_3_);
return v_N_3_;
}
}
else
{
lean_inc(v_ds_1_);
return v_ds_1_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mgDO___boxed(lean_object* v_ds_12_, lean_object* v_df_13_, lean_object* v_N_14_, lean_object* v_w_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Blocks_mgDO(v_ds_12_, v_df_13_, v_N_14_, v_w_15_);
lean_dec(v_w_15_);
lean_dec(v_N_14_);
lean_dec(v_df_13_);
lean_dec(v_ds_12_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mgDI(lean_object* v_ds_17_, lean_object* v_df_18_, lean_object* v_N_19_, lean_object* v_w_20_){
_start:
{
lean_object* v___x_21_; uint8_t v___x_22_; 
v___x_21_ = lean_unsigned_to_nat(0u);
v___x_22_ = lean_nat_dec_eq(v_w_20_, v___x_21_);
if (v___x_22_ == 0)
{
lean_object* v___x_23_; uint8_t v___x_24_; 
v___x_23_ = lean_unsigned_to_nat(3u);
v___x_24_ = lean_nat_dec_eq(v_w_20_, v___x_23_);
if (v___x_24_ == 0)
{
lean_inc(v_ds_17_);
return v_ds_17_;
}
else
{
lean_object* v___x_25_; 
v___x_25_ = lean_nat_mul(v_N_19_, v_df_18_);
return v___x_25_;
}
}
else
{
lean_object* v___x_26_; 
v___x_26_ = lean_unsigned_to_nat(1u);
return v___x_26_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mgDI___boxed(lean_object* v_ds_27_, lean_object* v_df_28_, lean_object* v_N_29_, lean_object* v_w_30_){
_start:
{
lean_object* v_res_31_; 
v_res_31_ = lp_TensorEngine_TensorEngine_Blocks_mgDI(v_ds_27_, v_df_28_, v_N_29_, v_w_30_);
lean_dec(v_w_30_);
lean_dec(v_N_29_);
lean_dec(v_df_28_);
lean_dec(v_ds_27_);
return v_res_31_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Moe(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Stat(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeGroup(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Moe(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Stat(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
