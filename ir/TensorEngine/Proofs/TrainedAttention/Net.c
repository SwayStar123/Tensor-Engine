// Lean compiler output
// Module: TensorEngine.Proofs.TrainedAttention.Net
// Imports: public import Init public meta import Init public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.TrainedAttention.Det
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* lp_mathlib_Equiv_symm___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_onehot___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_onehot___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_onehot(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_onehot___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_noIn(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_noIn___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headOf___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headOf(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headOf___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Inst_x___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Inst_x___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Inst_x(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Inst_x___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_onehot___redArg(lean_object* v_t_1_, lean_object* v_j_2_){
_start:
{
uint8_t v___x_3_; 
v___x_3_ = lean_nat_dec_eq(v_j_2_, v_t_1_);
if (v___x_3_ == 0)
{
lean_object* v___x_4_; 
v___x_4_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_4_;
}
else
{
lean_object* v___x_5_; 
v___x_5_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_5_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_onehot___redArg___boxed(lean_object* v_t_6_, lean_object* v_j_7_){
_start:
{
lean_object* v_res_8_; 
v_res_8_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_onehot___redArg(v_t_6_, v_j_7_);
lean_dec(v_j_7_);
lean_dec(v_t_6_);
return v_res_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_onehot(lean_object* v_V_9_, lean_object* v_t_10_, lean_object* v_j_11_){
_start:
{
lean_object* v___x_12_; 
v___x_12_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_onehot___redArg(v_t_10_, v_j_11_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_onehot___boxed(lean_object* v_V_13_, lean_object* v_t_14_, lean_object* v_j_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_onehot(v_V_13_, v_t_14_, v_j_15_);
lean_dec(v_j_15_);
lean_dec(v_t_14_);
lean_dec(v_V_13_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_noIn(lean_object* v_V_17_, lean_object* v_x_18_, lean_object* v_x_19_){
_start:
{
lean_object* v___x_20_; 
v___x_20_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_noIn___boxed(lean_object* v_V_21_, lean_object* v_x_22_, lean_object* v_x_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_noIn(v_V_21_, v_x_22_, v_x_23_);
lean_dec(v_x_23_);
lean_dec(v_x_22_);
lean_dec(v_V_21_);
return v_res_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headOf___redArg(lean_object* v_D_25_, lean_object* v_i_26_){
_start:
{
lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v_toFun_29_; lean_object* v___x_30_; lean_object* v_fst_31_; 
v___x_27_ = lp_mathlib_finProdFinEquiv___redArg(v_D_25_);
v___x_28_ = lp_mathlib_Equiv_symm___redArg(v___x_27_);
v_toFun_29_ = lean_ctor_get(v___x_28_, 0);
lean_inc(v_toFun_29_);
lean_dec_ref(v___x_28_);
v___x_30_ = lean_apply_1(v_toFun_29_, v_i_26_);
v_fst_31_ = lean_ctor_get(v___x_30_, 0);
lean_inc(v_fst_31_);
lean_dec_ref(v___x_30_);
return v_fst_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headOf(lean_object* v_H_32_, lean_object* v_D_33_, lean_object* v_i_34_){
_start:
{
lean_object* v___x_35_; 
v___x_35_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headOf___redArg(v_D_33_, v_i_34_);
return v___x_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headOf___boxed(lean_object* v_H_36_, lean_object* v_D_37_, lean_object* v_i_38_){
_start:
{
lean_object* v_res_39_; 
v_res_39_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_headOf(v_H_36_, v_D_37_, v_i_38_);
lean_dec(v_H_36_);
return v_res_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Inst_x___redArg(lean_object* v_I_40_, lean_object* v_s_41_, lean_object* v_a_42_){
_start:
{
lean_object* v_tok_43_; lean_object* v___x_44_; lean_object* v___x_45_; 
v_tok_43_ = lean_ctor_get(v_I_40_, 0);
lean_inc_ref(v_tok_43_);
lean_dec_ref(v_I_40_);
v___x_44_ = lean_apply_1(v_tok_43_, v_s_41_);
v___x_45_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_onehot___redArg(v___x_44_, v_a_42_);
lean_dec(v___x_44_);
return v___x_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Inst_x___redArg___boxed(lean_object* v_I_46_, lean_object* v_s_47_, lean_object* v_a_48_){
_start:
{
lean_object* v_res_49_; 
v_res_49_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Inst_x___redArg(v_I_46_, v_s_47_, v_a_48_);
lean_dec(v_a_48_);
return v_res_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Inst_x(lean_object* v_V_50_, lean_object* v_H_51_, lean_object* v_D_52_, lean_object* v_T_53_, lean_object* v_I_54_, lean_object* v_s_55_, lean_object* v_a_56_){
_start:
{
lean_object* v___x_57_; 
v___x_57_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Inst_x___redArg(v_I_54_, v_s_55_, v_a_56_);
return v___x_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Inst_x___boxed(lean_object* v_V_58_, lean_object* v_H_59_, lean_object* v_D_60_, lean_object* v_T_61_, lean_object* v_I_62_, lean_object* v_s_63_, lean_object* v_a_64_){
_start:
{
lean_object* v_res_65_; 
v_res_65_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Inst_x(v_V_58_, v_H_59_, v_D_60_, v_T_61_, v_I_62_, v_s_63_, v_a_64_);
lean_dec(v_a_64_);
lean_dec(v_T_61_);
lean_dec(v_D_60_);
lean_dec(v_H_59_);
lean_dec(v_V_58_);
return v_res_65_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_Det(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_Net(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_Det(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
