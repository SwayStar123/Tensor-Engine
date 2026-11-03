// Lean compiler output
// Module: TensorEngine.Proofs.TrainingNoAtom.AdamRows
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.TrainingNoAtom.AdamFrozen public import TensorEngine.Proofs.TrainingNoAtom.Piece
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__0(lean_object* v_d_1_, lean_object* v_N_2_, lean_object* v_Nv_3_, lean_object* v___y_4_){
_start:
{
lean_object* v___x_5_; 
v___x_5_ = lp_mathlib_Fin_snoc___redArg(v_d_1_, v_N_2_, v_Nv_3_, v___y_4_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__0___boxed(lean_object* v_d_6_, lean_object* v_N_7_, lean_object* v_Nv_8_, lean_object* v___y_9_){
_start:
{
lean_object* v_res_10_; 
v_res_10_ = lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__0(v_d_6_, v_N_7_, v_Nv_8_, v___y_9_);
lean_dec(v_Nv_8_);
lean_dec(v_d_6_);
return v_res_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__1(lean_object* v_d_11_, lean_object* v_m_12_, lean_object* v_mv_13_, lean_object* v___y_14_){
_start:
{
lean_object* v___x_15_; 
v___x_15_ = lp_mathlib_Fin_snoc___redArg(v_d_11_, v_m_12_, v_mv_13_, v___y_14_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__1___boxed(lean_object* v_d_16_, lean_object* v_m_17_, lean_object* v_mv_18_, lean_object* v___y_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__1(v_d_16_, v_m_17_, v_mv_18_, v___y_19_);
lean_dec(v_mv_18_);
lean_dec(v_d_16_);
return v_res_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__2(lean_object* v_d_21_, lean_object* v_u_22_, lean_object* v_v_23_, lean_object* v___y_24_){
_start:
{
lean_object* v___x_25_; 
v___x_25_ = lp_mathlib_Fin_snoc___redArg(v_d_21_, v_u_22_, v_v_23_, v___y_24_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__2___boxed(lean_object* v_d_26_, lean_object* v_u_27_, lean_object* v_v_28_, lean_object* v___y_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__2(v_d_26_, v_u_27_, v_v_28_, v___y_29_);
lean_dec(v_v_28_);
lean_dec(v_d_26_);
return v_res_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS(lean_object* v_d_31_, lean_object* v_S_32_){
_start:
{
lean_object* v_u_33_; lean_object* v_m_34_; lean_object* v_N_35_; lean_object* v_v_36_; lean_object* v_mv_37_; lean_object* v_Nv_38_; lean_object* v___f_39_; lean_object* v___f_40_; lean_object* v___f_41_; lean_object* v___x_42_; 
v_u_33_ = lean_ctor_get(v_S_32_, 0);
lean_inc(v_u_33_);
v_m_34_ = lean_ctor_get(v_S_32_, 1);
lean_inc(v_m_34_);
v_N_35_ = lean_ctor_get(v_S_32_, 2);
lean_inc(v_N_35_);
v_v_36_ = lean_ctor_get(v_S_32_, 3);
lean_inc(v_v_36_);
v_mv_37_ = lean_ctor_get(v_S_32_, 4);
lean_inc(v_mv_37_);
v_Nv_38_ = lean_ctor_get(v_S_32_, 5);
lean_inc(v_Nv_38_);
lean_dec_ref(v_S_32_);
lean_inc_n(v_d_31_, 2);
v___f_39_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__0___boxed), 4, 3);
lean_closure_set(v___f_39_, 0, v_d_31_);
lean_closure_set(v___f_39_, 1, v_N_35_);
lean_closure_set(v___f_39_, 2, v_Nv_38_);
v___f_40_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__1___boxed), 4, 3);
lean_closure_set(v___f_40_, 0, v_d_31_);
lean_closure_set(v___f_40_, 1, v_m_34_);
lean_closure_set(v___f_40_, 2, v_mv_37_);
v___f_41_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_rowFS___lam__2___boxed), 4, 3);
lean_closure_set(v___f_41_, 0, v_d_31_);
lean_closure_set(v___f_41_, 1, v_u_33_);
lean_closure_set(v___f_41_, 2, v_v_36_);
v___x_42_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_42_, 0, v___f_41_);
lean_ctor_set(v___x_42_, 1, v___f_40_);
lean_ctor_set(v___x_42_, 2, v___f_39_);
return v___x_42_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainingNoAtom_AdamFrozen(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainingNoAtom_Piece(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainingNoAtom_AdamRows(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_TrainingNoAtom_AdamFrozen(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainingNoAtom_Piece(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
