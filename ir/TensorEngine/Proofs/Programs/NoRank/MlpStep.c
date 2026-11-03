// Lean compiler output
// Module: TensorEngine.Proofs.Programs.NoRank.MlpStep
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.NoRank.Opp public import TensorEngine.Proofs.Programs.NoRank.RewriteMaster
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
lean_object* lp_TensorEngine_TensorEngine_Programs_eg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpPhi___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_rewritePhi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_mlpPsi___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_NoRank_rewritePsi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_mlpCoef(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_mlpOmega___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_mlpOmega___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_mlpOmega(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_mlpOmega___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_rPhi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_rPsi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_mlpCoef(lean_object* v_dl_1_, lean_object* v_m_2_){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_3_ = lean_unsigned_to_nat(5u);
v___x_4_ = lean_unsigned_to_nat(4u);
v___x_5_ = lp_TensorEngine_TensorEngine_Programs_eg(v___x_3_, v_m_2_, v___x_4_);
v___x_6_ = lean_apply_1(v_dl_1_, v___x_5_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_mlpOmega___redArg(lean_object* v_dact_7_, lean_object* v_x_8_, lean_object* v_v_9_){
_start:
{
lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___f_15_; 
v___x_10_ = lean_unsigned_to_nat(2u);
lean_inc(v_v_9_);
v___x_11_ = lp_TensorEngine_TensorEngine_Programs_eg(v_x_8_, v_v_9_, v___x_10_);
v___x_12_ = lean_unsigned_to_nat(3u);
v___x_13_ = lp_TensorEngine_TensorEngine_Programs_eg(v_x_8_, v_v_9_, v___x_12_);
v___x_14_ = lean_apply_1(v_dact_7_, v___x_13_);
v___f_15_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_15_, 0, v___x_11_);
lean_closure_set(v___f_15_, 1, v___x_14_);
return v___f_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_mlpOmega___redArg___boxed(lean_object* v_dact_16_, lean_object* v_x_17_, lean_object* v_v_18_){
_start:
{
lean_object* v_res_19_; 
v_res_19_ = lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_mlpOmega___redArg(v_dact_16_, v_x_17_, v_v_18_);
lean_dec(v_x_17_);
return v_res_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_mlpOmega(lean_object* v_dact_20_, lean_object* v_x_21_, lean_object* v_x_22_, lean_object* v_v_23_){
_start:
{
lean_object* v___x_24_; 
v___x_24_ = lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_mlpOmega___redArg(v_dact_20_, v_x_21_, v_v_23_);
return v___x_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_mlpOmega___boxed(lean_object* v_dact_25_, lean_object* v_x_26_, lean_object* v_x_27_, lean_object* v_v_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_mlpOmega(v_dact_25_, v_x_26_, v_x_27_, v_v_28_);
lean_dec(v_x_27_);
lean_dec(v_x_26_);
return v_res_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_rPhi(lean_object* v_act_30_, lean_object* v_dact_31_, lean_object* v_dl_32_, lean_object* v_00_u03c1_33_, lean_object* v_s_34_, lean_object* v_00_u03b7_35_, lean_object* v_k_36_, lean_object* v_a_37_, lean_object* v_a_38_){
_start:
{
lean_object* v___x_39_; lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___x_43_; 
v___x_39_ = lean_unsigned_to_nat(5u);
lean_inc(v_dl_32_);
v___x_40_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_mlpCoef), 2, 1);
lean_closure_set(v___x_40_, 0, v_dl_32_);
lean_inc(v_dact_31_);
v___x_41_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_mlpOmega___boxed), 4, 1);
lean_closure_set(v___x_41_, 0, v_dact_31_);
v___x_42_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_mlpPhi___boxed), 9, 6);
lean_closure_set(v___x_42_, 0, v_act_30_);
lean_closure_set(v___x_42_, 1, v_dact_31_);
lean_closure_set(v___x_42_, 2, v_dl_32_);
lean_closure_set(v___x_42_, 3, v_00_u03c1_33_);
lean_closure_set(v___x_42_, 4, v_s_34_);
lean_closure_set(v___x_42_, 5, v_00_u03b7_35_);
v___x_43_ = lp_TensorEngine_TensorEngine_Programs_NoRank_rewritePhi(v___x_39_, v___x_40_, v___x_41_, v___x_42_, v_k_36_, v_a_37_, v_a_38_);
return v___x_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_rPsi(lean_object* v_act_44_, lean_object* v_dact_45_, lean_object* v_dl_46_, lean_object* v_00_u03c1_47_, lean_object* v_s_48_, lean_object* v_00_u03b7_49_, lean_object* v_k_50_, lean_object* v_a_51_, lean_object* v_a_52_){
_start:
{
lean_object* v___x_53_; lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_56_; 
v___x_53_ = lean_unsigned_to_nat(5u);
lean_inc(v_dl_46_);
v___x_54_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_NoRankMlp_mlpCoef), 2, 1);
lean_closure_set(v___x_54_, 0, v_dl_46_);
v___x_55_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_mlpPsi___boxed), 9, 6);
lean_closure_set(v___x_55_, 0, v_act_44_);
lean_closure_set(v___x_55_, 1, v_dact_45_);
lean_closure_set(v___x_55_, 2, v_dl_46_);
lean_closure_set(v___x_55_, 3, v_00_u03c1_47_);
lean_closure_set(v___x_55_, 4, v_s_48_);
lean_closure_set(v___x_55_, 5, v_00_u03b7_49_);
v___x_56_ = lp_TensorEngine_TensorEngine_Programs_NoRank_rewritePsi(v___x_53_, v___x_54_, v___x_55_, v_k_50_, v_a_51_, v_a_52_);
return v___x_56_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NoRank_Opp(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NoRank_RewriteMaster(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NoRank_MlpStep(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NoRank_Opp(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NoRank_RewriteMaster(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
