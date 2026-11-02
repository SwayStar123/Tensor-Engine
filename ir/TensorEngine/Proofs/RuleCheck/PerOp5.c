// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.PerOp5
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.BackwardBasic public import TensorEngine.Proofs.RuleCheck.Delta4Basic public import TensorEngine.Proofs.RuleCheck.Forward2Basic public import TensorEngine.Proofs.RuleCheck.GenRulesDelta public import TensorEngine.Proofs.RuleCheck.Present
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp5_0__TensorEngine_Rules_sumOpt_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp5_0__TensorEngine_Rules_sumOpt_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp5_0__TensorEngine_Rules_sumOpt_match__1_splitter___redArg(lean_object* v_acc_1_, lean_object* v_x_2_, lean_object* v_h__1_3_, lean_object* v_h__2_4_){
_start:
{
if (lean_obj_tag(v_acc_1_) == 1)
{
if (lean_obj_tag(v_x_2_) == 1)
{
lean_object* v_val_5_; lean_object* v_val_6_; lean_object* v___x_7_; 
lean_dec(v_h__2_4_);
v_val_5_ = lean_ctor_get(v_acc_1_, 0);
lean_inc(v_val_5_);
lean_dec_ref_known(v_acc_1_, 1);
v_val_6_ = lean_ctor_get(v_x_2_, 0);
lean_inc(v_val_6_);
lean_dec_ref_known(v_x_2_, 1);
v___x_7_ = lean_apply_2(v_h__1_3_, v_val_5_, v_val_6_);
return v___x_7_;
}
else
{
lean_object* v___x_8_; 
lean_dec(v_h__1_3_);
v___x_8_ = lean_apply_3(v_h__2_4_, v_acc_1_, v_x_2_, lean_box(0));
return v___x_8_;
}
}
else
{
lean_object* v___x_9_; 
lean_dec(v_h__1_3_);
v___x_9_ = lean_apply_3(v_h__2_4_, v_acc_1_, v_x_2_, lean_box(0));
return v___x_9_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp5_0__TensorEngine_Rules_sumOpt_match__1_splitter(lean_object* v_motive_10_, lean_object* v_acc_11_, lean_object* v_x_12_, lean_object* v_h__1_13_, lean_object* v_h__2_14_){
_start:
{
if (lean_obj_tag(v_acc_11_) == 1)
{
if (lean_obj_tag(v_x_12_) == 1)
{
lean_object* v_val_15_; lean_object* v_val_16_; lean_object* v___x_17_; 
lean_dec(v_h__2_14_);
v_val_15_ = lean_ctor_get(v_acc_11_, 0);
lean_inc(v_val_15_);
lean_dec_ref_known(v_acc_11_, 1);
v_val_16_ = lean_ctor_get(v_x_12_, 0);
lean_inc(v_val_16_);
lean_dec_ref_known(v_x_12_, 1);
v___x_17_ = lean_apply_2(v_h__1_13_, v_val_15_, v_val_16_);
return v___x_17_;
}
else
{
lean_object* v___x_18_; 
lean_dec(v_h__1_13_);
v___x_18_ = lean_apply_3(v_h__2_14_, v_acc_11_, v_x_12_, lean_box(0));
return v___x_18_;
}
}
else
{
lean_object* v___x_19_; 
lean_dec(v_h__1_13_);
v___x_19_ = lean_apply_3(v_h__2_14_, v_acc_11_, v_x_12_, lean_box(0));
return v___x_19_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_BackwardBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta4Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward2Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GenRulesDelta(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Present(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_PerOp5(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_BackwardBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta4Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward2Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GenRulesDelta(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Present(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
