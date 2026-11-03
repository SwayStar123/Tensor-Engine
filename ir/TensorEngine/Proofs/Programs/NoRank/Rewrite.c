// Lean compiler output
// Module: TensorEngine.Proofs.Programs.NoRank.Rewrite
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.General.X.MlpStep public import TensorEngine.Proofs.Programs.NoRank.PLMoments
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_scaleAt___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_scaleAt___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_scaleAt___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_scaleAt(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_scaleAt___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_rewritePsi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_rewritePhi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_scaleAt___redArg___lam__0(lean_object* v_m_1_, lean_object* v_b_2_){
_start:
{
lean_object* v___x_3_; 
v___x_3_ = lean_apply_1(v_m_1_, v_b_2_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_scaleAt___redArg(lean_object* v_u_4_, lean_object* v_c_5_, lean_object* v_m_6_, lean_object* v_v_7_, lean_object* v_j_8_){
_start:
{
uint8_t v___x_9_; 
v___x_9_ = lean_nat_dec_eq(v_j_8_, v_u_4_);
if (v___x_9_ == 0)
{
lean_object* v___x_10_; 
lean_dec(v_m_6_);
lean_dec(v_c_5_);
v___x_10_ = lean_apply_1(v_v_7_, v_j_8_);
return v___x_10_;
}
else
{
lean_object* v___f_11_; lean_object* v___x_12_; lean_object* v___x_13_; lean_object* v___f_14_; 
v___f_11_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_NoRank_scaleAt___redArg___lam__0), 2, 1);
lean_closure_set(v___f_11_, 0, v_m_6_);
v___x_12_ = lean_apply_1(v_c_5_, v___f_11_);
v___x_13_ = lean_apply_1(v_v_7_, v_j_8_);
v___f_14_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_14_, 0, v___x_12_);
lean_closure_set(v___f_14_, 1, v___x_13_);
return v___f_14_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_scaleAt___redArg___boxed(lean_object* v_u_15_, lean_object* v_c_16_, lean_object* v_m_17_, lean_object* v_v_18_, lean_object* v_j_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_Programs_NoRank_scaleAt___redArg(v_u_15_, v_c_16_, v_m_17_, v_v_18_, v_j_19_);
lean_dec(v_u_15_);
return v_res_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_scaleAt(lean_object* v_u_21_, lean_object* v_c_22_, lean_object* v_k_23_, lean_object* v_m_24_, lean_object* v_v_25_, lean_object* v_j_26_){
_start:
{
lean_object* v___x_27_; 
v___x_27_ = lp_TensorEngine_TensorEngine_Programs_NoRank_scaleAt___redArg(v_u_21_, v_c_22_, v_m_24_, v_v_25_, v_j_26_);
return v___x_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_scaleAt___boxed(lean_object* v_u_28_, lean_object* v_c_29_, lean_object* v_k_30_, lean_object* v_m_31_, lean_object* v_v_32_, lean_object* v_j_33_){
_start:
{
lean_object* v_res_34_; 
v_res_34_ = lp_TensorEngine_TensorEngine_Programs_NoRank_scaleAt(v_u_28_, v_c_29_, v_k_30_, v_m_31_, v_v_32_, v_j_33_);
lean_dec(v_k_30_);
lean_dec(v_u_28_);
return v_res_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_rewritePsi(lean_object* v_u_35_, lean_object* v_c_36_, lean_object* v_00_u03c8_37_, lean_object* v_k_38_, lean_object* v_m_39_, lean_object* v_v_40_){
_start:
{
lean_object* v___x_41_; lean_object* v___x_42_; 
lean_inc(v_m_39_);
lean_inc(v_k_38_);
v___x_41_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_NoRank_scaleAt___boxed), 6, 5);
lean_closure_set(v___x_41_, 0, v_u_35_);
lean_closure_set(v___x_41_, 1, v_c_36_);
lean_closure_set(v___x_41_, 2, v_k_38_);
lean_closure_set(v___x_41_, 3, v_m_39_);
lean_closure_set(v___x_41_, 4, v_v_40_);
v___x_42_ = lean_apply_3(v_00_u03c8_37_, v_k_38_, v_m_39_, v___x_41_);
return v___x_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_rewritePhi(lean_object* v_u_43_, lean_object* v_c_44_, lean_object* v_00_u03c9_45_, lean_object* v_00_u03c6_46_, lean_object* v_k_47_, lean_object* v_m_48_, lean_object* v_v_49_){
_start:
{
uint8_t v___x_50_; 
v___x_50_ = lean_nat_dec_eq(v_k_47_, v_u_43_);
if (v___x_50_ == 0)
{
lean_object* v___x_51_; 
lean_dec(v_00_u03c9_45_);
v___x_51_ = lp_TensorEngine_TensorEngine_Programs_NoRank_rewritePsi(v_u_43_, v_c_44_, v_00_u03c6_46_, v_k_47_, v_m_48_, v_v_49_);
return v___x_51_;
}
else
{
lean_object* v___x_52_; 
lean_dec(v_00_u03c6_46_);
lean_dec(v_c_44_);
lean_dec(v_u_43_);
v___x_52_ = lean_apply_3(v_00_u03c9_45_, v_k_47_, v_m_48_, v_v_49_);
return v___x_52_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpStep(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NoRank_PLMoments(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NoRank_Rewrite(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpStep(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NoRank_PLMoments(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
