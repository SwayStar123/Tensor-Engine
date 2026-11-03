// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Plumbing
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Limits.Defs public import TensorEngine.Proofs.Programs.Gauss public import TensorEngine.Proofs.Programs.Rate.CvI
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
lean_object* lp_mathlib_Fin_snoc___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_snocCol___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_snocCol___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_snocCol(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_snocCol___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_initCol___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_initCol(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_initCol___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_lastCol___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_lastCol(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_lastCol___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_snocCol___redArg(lean_object* v_k_1_, lean_object* v_p_2_, lean_object* v_i_3_, lean_object* v_i_4_){
_start:
{
lean_object* v_fst_5_; lean_object* v_snd_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
v_fst_5_ = lean_ctor_get(v_p_2_, 0);
lean_inc(v_fst_5_);
v_snd_6_ = lean_ctor_get(v_p_2_, 1);
lean_inc(v_snd_6_);
lean_dec_ref(v_p_2_);
lean_inc(v_i_3_);
v___x_7_ = lean_apply_1(v_fst_5_, v_i_3_);
v___x_8_ = lean_apply_1(v_snd_6_, v_i_3_);
v___x_9_ = lp_mathlib_Fin_snoc___redArg(v_k_1_, v___x_7_, v___x_8_, v_i_4_);
lean_dec(v___x_8_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_snocCol___redArg___boxed(lean_object* v_k_10_, lean_object* v_p_11_, lean_object* v_i_12_, lean_object* v_i_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine_TensorEngine_Programs_snocCol___redArg(v_k_10_, v_p_11_, v_i_12_, v_i_13_);
lean_dec(v_k_10_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_snocCol(lean_object* v_n_15_, lean_object* v_k_16_, lean_object* v_p_17_, lean_object* v_i_18_, lean_object* v_i_19_){
_start:
{
lean_object* v___x_20_; 
v___x_20_ = lp_TensorEngine_TensorEngine_Programs_snocCol___redArg(v_k_16_, v_p_17_, v_i_18_, v_i_19_);
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_snocCol___boxed(lean_object* v_n_21_, lean_object* v_k_22_, lean_object* v_p_23_, lean_object* v_i_24_, lean_object* v_i_25_){
_start:
{
lean_object* v_res_26_; 
v_res_26_ = lp_TensorEngine_TensorEngine_Programs_snocCol(v_n_21_, v_k_22_, v_p_23_, v_i_24_, v_i_25_);
lean_dec(v_k_22_);
lean_dec(v_n_21_);
return v_res_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_initCol___redArg(lean_object* v_E_27_, lean_object* v_i_28_, lean_object* v_i_29_){
_start:
{
lean_object* v___x_30_; 
v___x_30_ = lean_apply_2(v_E_27_, v_i_28_, v_i_29_);
return v___x_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_initCol(lean_object* v_n_31_, lean_object* v_k_32_, lean_object* v_E_33_, lean_object* v_i_34_, lean_object* v_i_35_){
_start:
{
lean_object* v___x_36_; 
v___x_36_ = lean_apply_2(v_E_33_, v_i_34_, v_i_35_);
return v___x_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_initCol___boxed(lean_object* v_n_37_, lean_object* v_k_38_, lean_object* v_E_39_, lean_object* v_i_40_, lean_object* v_i_41_){
_start:
{
lean_object* v_res_42_; 
v_res_42_ = lp_TensorEngine_TensorEngine_Programs_initCol(v_n_37_, v_k_38_, v_E_39_, v_i_40_, v_i_41_);
lean_dec(v_k_38_);
lean_dec(v_n_37_);
return v_res_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_lastCol___redArg(lean_object* v_k_43_, lean_object* v_E_44_, lean_object* v_i_45_){
_start:
{
lean_object* v___x_46_; 
v___x_46_ = lean_apply_2(v_E_44_, v_i_45_, v_k_43_);
return v___x_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_lastCol(lean_object* v_n_47_, lean_object* v_k_48_, lean_object* v_E_49_, lean_object* v_i_50_){
_start:
{
lean_object* v___x_51_; 
v___x_51_ = lean_apply_2(v_E_49_, v_i_50_, v_k_48_);
return v___x_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_lastCol___boxed(lean_object* v_n_52_, lean_object* v_k_53_, lean_object* v_E_54_, lean_object* v_i_55_){
_start:
{
lean_object* v_res_56_; 
v_res_56_ = lp_TensorEngine_TensorEngine_Programs_lastCol(v_n_52_, v_k_53_, v_E_54_, v_i_55_);
lean_dec(v_n_52_);
return v_res_56_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Limits_Defs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Gauss(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Rate_CvI(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Plumbing(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Limits_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Gauss(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Rate_CvI(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
