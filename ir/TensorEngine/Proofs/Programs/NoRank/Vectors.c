// Lean compiler output
// Module: TensorEngine.Proofs.Programs.NoRank.Vectors
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.NoRank.Master public import TensorEngine.Proofs.Programs.NoRank.Pivot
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_inRow___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_inRow___redArg___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_inRow___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_inRow(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_inRow___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_inRow___redArg___lam__0(lean_object* v_m_1_, lean_object* v_b_2_){
_start:
{
lean_object* v___x_3_; 
v___x_3_ = lean_apply_1(v_m_1_, v_b_2_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_inRow___redArg___lam__1(lean_object* v_u_4_, lean_object* v_c_5_){
_start:
{
lean_object* v___x_6_; 
v___x_6_ = lean_apply_1(v_u_4_, v_c_5_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_inRow___redArg(lean_object* v_00_u03c3_7_, lean_object* v_00_u03c6_8_, lean_object* v_m_9_, lean_object* v_u_10_, lean_object* v_k_11_){
_start:
{
lean_object* v___f_12_; lean_object* v___f_13_; lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___f_16_; 
v___f_12_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_NoRank_inRow___redArg___lam__0), 2, 1);
lean_closure_set(v___f_12_, 0, v_m_9_);
v___f_13_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_NoRank_inRow___redArg___lam__1), 2, 1);
lean_closure_set(v___f_13_, 0, v_u_10_);
lean_inc(v_k_11_);
v___x_14_ = lean_apply_1(v_00_u03c3_7_, v_k_11_);
v___x_15_ = lean_apply_3(v_00_u03c6_8_, v_k_11_, v___f_12_, v___f_13_);
v___f_16_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_16_, 0, v___x_14_);
lean_closure_set(v___f_16_, 1, v___x_15_);
return v___f_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_inRow(lean_object* v_00_u03c3_17_, lean_object* v_00_u03c6_18_, lean_object* v_K_19_, lean_object* v_m_20_, lean_object* v_u_21_, lean_object* v_k_22_){
_start:
{
lean_object* v___x_23_; 
v___x_23_ = lp_TensorEngine_TensorEngine_Programs_NoRank_inRow___redArg(v_00_u03c3_17_, v_00_u03c6_18_, v_m_20_, v_u_21_, v_k_22_);
return v___x_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_inRow___boxed(lean_object* v_00_u03c3_24_, lean_object* v_00_u03c6_25_, lean_object* v_K_26_, lean_object* v_m_27_, lean_object* v_u_28_, lean_object* v_k_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine_TensorEngine_Programs_NoRank_inRow(v_00_u03c3_24_, v_00_u03c6_25_, v_K_26_, v_m_27_, v_u_28_, v_k_29_);
lean_dec(v_K_26_);
return v_res_30_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NoRank_Master(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NoRank_Pivot(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NoRank_Vectors(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NoRank_Master(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NoRank_Pivot(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
