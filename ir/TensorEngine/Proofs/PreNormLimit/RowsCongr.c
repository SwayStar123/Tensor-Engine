// Lean compiler output
// Module: TensorEngine.Proofs.PreNormLimit.RowsCongr
// Imports: public import Init public meta import Init public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.PreNormLimit.Order public import TensorEngine.Proofs.PreNormLimit.Rows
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
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_jS(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_iS(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_need(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_need___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_need(lean_object* v_L_1_, lean_object* v_T_2_, lean_object* v_t_3_, lean_object* v_s_4_){
_start:
{
uint8_t v___x_5_; 
v___x_5_ = lean_nat_dec_le(v_s_4_, v_L_1_);
if (v___x_5_ == 0)
{
lean_object* v___x_6_; lean_object* v___x_7_; uint8_t v___x_8_; 
v___x_6_ = lean_unsigned_to_nat(1u);
v___x_7_ = lean_nat_add(v_L_1_, v___x_6_);
v___x_8_ = lean_nat_dec_eq(v_s_4_, v___x_7_);
lean_dec(v___x_7_);
if (v___x_8_ == 0)
{
lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; 
v___x_9_ = lean_unsigned_to_nat(2u);
v___x_10_ = lean_nat_mul(v___x_9_, v_L_1_);
v___x_11_ = lean_nat_add(v___x_10_, v___x_9_);
lean_dec(v___x_10_);
v___x_12_ = lean_nat_sub(v___x_11_, v_s_4_);
lean_dec(v___x_11_);
v___x_13_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_jS(v_L_1_, v_T_2_, v___x_12_, v_t_3_);
lean_dec(v___x_12_);
return v___x_13_;
}
else
{
lean_object* v___x_14_; 
v___x_14_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_iS(v_L_1_, v_T_2_, v_L_1_, v_t_3_);
return v___x_14_;
}
}
else
{
lean_object* v___x_15_; 
v___x_15_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_iS(v_L_1_, v_T_2_, v_s_4_, v_t_3_);
return v___x_15_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_PreNorm_need___boxed(lean_object* v_L_16_, lean_object* v_T_17_, lean_object* v_t_18_, lean_object* v_s_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_Programs_PreNorm_need(v_L_16_, v_T_17_, v_t_18_, v_s_19_);
lean_dec(v_s_19_);
lean_dec(v_t_18_);
lean_dec(v_T_17_);
lean_dec(v_L_16_);
return v_res_20_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_PreNormLimit_Order(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_PreNormLimit_Rows(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_PreNormLimit_RowsCongr(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_PreNormLimit_Order(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_PreNormLimit_Rows(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
