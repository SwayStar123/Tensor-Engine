// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.MoeTrainAE
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Blocks.MoeTrainGrad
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix1___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix2___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix0___redArg(lean_object* v_p_1_, lean_object* v_l_2_){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_3_ = lean_unsigned_to_nat(0u);
v___x_4_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_4_, 0, v_p_1_);
lean_ctor_set(v___x_4_, 1, v_l_2_);
v___x_5_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_5_, 0, v___x_3_);
lean_ctor_set(v___x_5_, 1, v___x_4_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix0(lean_object* v_ds_6_, lean_object* v_df_7_, lean_object* v_N_8_, lean_object* v_hds_9_, lean_object* v_m_10_, lean_object* v_p_11_, lean_object* v_l_12_){
_start:
{
lean_object* v___x_13_; 
v___x_13_ = lp_TensorEngine_TensorEngine_Blocks_ix0___redArg(v_p_11_, v_l_12_);
return v___x_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix0___boxed(lean_object* v_ds_14_, lean_object* v_df_15_, lean_object* v_N_16_, lean_object* v_hds_17_, lean_object* v_m_18_, lean_object* v_p_19_, lean_object* v_l_20_){
_start:
{
lean_object* v_res_21_; 
v_res_21_ = lp_TensorEngine_TensorEngine_Blocks_ix0(v_ds_14_, v_df_15_, v_N_16_, v_hds_17_, v_m_18_, v_p_19_, v_l_20_);
lean_dec(v_m_18_);
lean_dec(v_N_16_);
lean_dec(v_df_15_);
lean_dec(v_ds_14_);
return v_res_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix1___redArg(lean_object* v_a_22_, lean_object* v_i_23_){
_start:
{
lean_object* v___x_24_; lean_object* v___x_25_; lean_object* v___x_26_; 
v___x_24_ = lean_unsigned_to_nat(1u);
v___x_25_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_25_, 0, v_a_22_);
lean_ctor_set(v___x_25_, 1, v_i_23_);
v___x_26_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_26_, 0, v___x_24_);
lean_ctor_set(v___x_26_, 1, v___x_25_);
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix1(lean_object* v_ds_27_, lean_object* v_df_28_, lean_object* v_N_29_, lean_object* v_hds_30_, lean_object* v_m_31_, lean_object* v_a_32_, lean_object* v_i_33_){
_start:
{
lean_object* v___x_34_; 
v___x_34_ = lp_TensorEngine_TensorEngine_Blocks_ix1___redArg(v_a_32_, v_i_33_);
return v___x_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix1___boxed(lean_object* v_ds_35_, lean_object* v_df_36_, lean_object* v_N_37_, lean_object* v_hds_38_, lean_object* v_m_39_, lean_object* v_a_40_, lean_object* v_i_41_){
_start:
{
lean_object* v_res_42_; 
v_res_42_ = lp_TensorEngine_TensorEngine_Blocks_ix1(v_ds_35_, v_df_36_, v_N_37_, v_hds_38_, v_m_39_, v_a_40_, v_i_41_);
lean_dec(v_m_39_);
lean_dec(v_N_37_);
lean_dec(v_df_36_);
lean_dec(v_ds_35_);
return v_res_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix2___redArg(lean_object* v_q_43_, lean_object* v_i_44_){
_start:
{
lean_object* v___x_45_; lean_object* v___x_46_; lean_object* v___x_47_; 
v___x_45_ = lean_unsigned_to_nat(2u);
v___x_46_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_46_, 0, v_q_43_);
lean_ctor_set(v___x_46_, 1, v_i_44_);
v___x_47_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_47_, 0, v___x_45_);
lean_ctor_set(v___x_47_, 1, v___x_46_);
return v___x_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix2(lean_object* v_ds_48_, lean_object* v_df_49_, lean_object* v_N_50_, lean_object* v_hds_51_, lean_object* v_m_52_, lean_object* v_q_53_, lean_object* v_i_54_){
_start:
{
lean_object* v___x_55_; 
v___x_55_ = lp_TensorEngine_TensorEngine_Blocks_ix2___redArg(v_q_53_, v_i_54_);
return v___x_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_ix2___boxed(lean_object* v_ds_56_, lean_object* v_df_57_, lean_object* v_N_58_, lean_object* v_hds_59_, lean_object* v_m_60_, lean_object* v_q_61_, lean_object* v_i_62_){
_start:
{
lean_object* v_res_63_; 
v_res_63_ = lp_TensorEngine_TensorEngine_Blocks_ix2(v_ds_56_, v_df_57_, v_N_58_, v_hds_59_, v_m_60_, v_q_61_, v_i_62_);
lean_dec(v_m_60_);
lean_dec(v_N_58_);
lean_dec(v_df_57_);
lean_dec(v_ds_56_);
return v_res_63_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeTrainGrad(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeTrainAE(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeTrainGrad(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
