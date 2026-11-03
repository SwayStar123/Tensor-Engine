// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.ConcreteAttnRule
// Imports: public import Init public meta import Init public import Mathlib.Probability.Independence.Basic public import TensorEngine.Proofs.RuleCheck.ChannelBridgeRule public import TensorEngine.Proofs.RuleCheck.ConcreteRule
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteAttnRule_0__TensorEngine_Rules_alignedGain_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteAttnRule_0__TensorEngine_Rules_alignedGain_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteAttnRule_0__TensorEngine_Rules_alignedGain_match__1_splitter___redArg(lean_object* v_____do__lift_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
if (lean_obj_tag(v_____do__lift_1_) == 1)
{
lean_object* v_tail_4_; 
v_tail_4_ = lean_ctor_get(v_____do__lift_1_, 1);
if (lean_obj_tag(v_tail_4_) == 0)
{
lean_object* v_head_5_; lean_object* v___x_6_; 
lean_dec(v_h__2_3_);
v_head_5_ = lean_ctor_get(v_____do__lift_1_, 0);
lean_inc(v_head_5_);
lean_dec_ref_known(v_____do__lift_1_, 2);
v___x_6_ = lean_apply_1(v_h__1_2_, v_head_5_);
return v___x_6_;
}
else
{
lean_object* v___x_7_; 
lean_dec(v_h__1_2_);
v___x_7_ = lean_apply_2(v_h__2_3_, v_____do__lift_1_, lean_box(0));
return v___x_7_;
}
}
else
{
lean_object* v___x_8_; 
lean_dec(v_h__1_2_);
v___x_8_ = lean_apply_2(v_h__2_3_, v_____do__lift_1_, lean_box(0));
return v___x_8_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteAttnRule_0__TensorEngine_Rules_alignedGain_match__1_splitter(lean_object* v_motive_9_, lean_object* v_____do__lift_10_, lean_object* v_h__1_11_, lean_object* v_h__2_12_){
_start:
{
if (lean_obj_tag(v_____do__lift_10_) == 1)
{
lean_object* v_tail_13_; 
v_tail_13_ = lean_ctor_get(v_____do__lift_10_, 1);
if (lean_obj_tag(v_tail_13_) == 0)
{
lean_object* v_head_14_; lean_object* v___x_15_; 
lean_dec(v_h__2_12_);
v_head_14_ = lean_ctor_get(v_____do__lift_10_, 0);
lean_inc(v_head_14_);
lean_dec_ref_known(v_____do__lift_10_, 2);
v___x_15_ = lean_apply_1(v_h__1_11_, v_head_14_);
return v___x_15_;
}
else
{
lean_object* v___x_16_; 
lean_dec(v_h__1_11_);
v___x_16_ = lean_apply_2(v_h__2_12_, v_____do__lift_10_, lean_box(0));
return v___x_16_;
}
}
else
{
lean_object* v___x_17_; 
lean_dec(v_h__1_11_);
v___x_17_ = lean_apply_2(v_h__2_12_, v_____do__lift_10_, lean_box(0));
return v___x_17_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelBridgeRule(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteRule(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteAttnRule(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Independence_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelBridgeRule(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteRule(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
