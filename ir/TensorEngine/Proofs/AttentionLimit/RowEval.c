// Lean compiler output
// Module: TensorEngine.Proofs.AttentionLimit.RowEval
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.AttentionHeads.FrozenEval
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
lean_object* l_List_lengthTR___redArg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_eg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_RE_Xc___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_RE_Xc___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_RE_Xc(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_RE_Xc___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_RE_Xc___redArg(lean_object* v_inst_1_, lean_object* v_N_2_, lean_object* v_b_3_, lean_object* v_00_u03b6_4_){
_start:
{
lean_object* v_idx_5_; lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; 
v_idx_5_ = lean_ctor_get(v_N_2_, 0);
lean_inc_ref(v_idx_5_);
lean_dec_ref(v_N_2_);
v___x_6_ = l_List_lengthTR___redArg(v_inst_1_);
v___x_7_ = lean_apply_1(v_idx_5_, v_b_3_);
v___x_8_ = lp_TensorEngine_TensorEngine_Programs_eg(v___x_6_, v_00_u03b6_4_, v___x_7_);
lean_dec(v___x_6_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_RE_Xc___redArg___boxed(lean_object* v_inst_9_, lean_object* v_N_10_, lean_object* v_b_11_, lean_object* v_00_u03b6_12_){
_start:
{
lean_object* v_res_13_; 
v_res_13_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_RE_Xc___redArg(v_inst_9_, v_N_10_, v_b_11_, v_00_u03b6_12_);
lean_dec(v_inst_9_);
return v_res_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_RE_Xc(lean_object* v_Tag_14_, lean_object* v_inst_15_, lean_object* v_N_16_, lean_object* v_b_17_, lean_object* v_00_u03b6_18_){
_start:
{
lean_object* v_idx_19_; lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___x_22_; 
v_idx_19_ = lean_ctor_get(v_N_16_, 0);
lean_inc_ref(v_idx_19_);
lean_dec_ref(v_N_16_);
v___x_20_ = l_List_lengthTR___redArg(v_inst_15_);
v___x_21_ = lean_apply_1(v_idx_19_, v_b_17_);
v___x_22_ = lp_TensorEngine_TensorEngine_Programs_eg(v___x_20_, v_00_u03b6_18_, v___x_21_);
lean_dec(v___x_20_);
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_RE_Xc___boxed(lean_object* v_Tag_23_, lean_object* v_inst_24_, lean_object* v_N_25_, lean_object* v_b_26_, lean_object* v_00_u03b6_27_){
_start:
{
lean_object* v_res_28_; 
v_res_28_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_RE_Xc(v_Tag_23_, v_inst_24_, v_N_25_, v_b_26_, v_00_u03b6_27_);
lean_dec(v_inst_24_);
return v_res_28_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_FrozenEval(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_RowEval(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionHeads_FrozenEval(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
