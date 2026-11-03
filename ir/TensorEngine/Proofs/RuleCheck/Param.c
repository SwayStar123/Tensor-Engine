// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.Param
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.Backward2Basic public import TensorEngine.Proofs.RuleCheck.Delta4Basic public import TensorEngine.Proofs.RuleCheck.Forward2Basic public import TensorEngine.Proofs.RuleCheck.GenRules public import TensorEngine.Rules.Model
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Param_0__TensorEngine_Rules_Claim_termValue_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Param_0__TensorEngine_Rules_Claim_termValue_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Param_0__TensorEngine_Rules_need_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Param_0__TensorEngine_Rules_need_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Param_0__TensorEngine_Rules_Exp_maxList_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Param_0__TensorEngine_Rules_Exp_maxList_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Param_0__TensorEngine_Rules_Claim_termValue_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
if (lean_obj_tag(v_x_1_) == 0)
{
lean_object* v___x_4_; lean_object* v___x_5_; 
lean_dec(v_h__1_2_);
v___x_4_ = lean_box(0);
v___x_5_ = lean_apply_1(v_h__2_3_, v___x_4_);
return v___x_5_;
}
else
{
lean_object* v_val_6_; lean_object* v_fst_7_; lean_object* v_snd_8_; lean_object* v___x_9_; 
lean_dec(v_h__2_3_);
v_val_6_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_val_6_);
lean_dec_ref_known(v_x_1_, 1);
v_fst_7_ = lean_ctor_get(v_val_6_, 0);
lean_inc(v_fst_7_);
v_snd_8_ = lean_ctor_get(v_val_6_, 1);
lean_inc(v_snd_8_);
lean_dec(v_val_6_);
v___x_9_ = lean_apply_2(v_h__1_2_, v_fst_7_, v_snd_8_);
return v___x_9_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Param_0__TensorEngine_Rules_Claim_termValue_match__1_splitter(lean_object* v_motive_10_, lean_object* v_x_11_, lean_object* v_h__1_12_, lean_object* v_h__2_13_){
_start:
{
if (lean_obj_tag(v_x_11_) == 0)
{
lean_object* v___x_14_; lean_object* v___x_15_; 
lean_dec(v_h__1_12_);
v___x_14_ = lean_box(0);
v___x_15_ = lean_apply_1(v_h__2_13_, v___x_14_);
return v___x_15_;
}
else
{
lean_object* v_val_16_; lean_object* v_fst_17_; lean_object* v_snd_18_; lean_object* v___x_19_; 
lean_dec(v_h__2_13_);
v_val_16_ = lean_ctor_get(v_x_11_, 0);
lean_inc(v_val_16_);
lean_dec_ref_known(v_x_11_, 1);
v_fst_17_ = lean_ctor_get(v_val_16_, 0);
lean_inc(v_fst_17_);
v_snd_18_ = lean_ctor_get(v_val_16_, 1);
lean_inc(v_snd_18_);
lean_dec(v_val_16_);
v___x_19_ = lean_apply_2(v_h__1_12_, v_fst_17_, v_snd_18_);
return v___x_19_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Param_0__TensorEngine_Rules_need_match__1_splitter___redArg(lean_object* v_x_20_, lean_object* v_h__1_21_, lean_object* v_h__2_22_){
_start:
{
if (lean_obj_tag(v_x_20_) == 0)
{
lean_object* v___x_23_; lean_object* v___x_24_; 
lean_dec(v_h__1_21_);
v___x_23_ = lean_box(0);
v___x_24_ = lean_apply_1(v_h__2_22_, v___x_23_);
return v___x_24_;
}
else
{
lean_object* v_val_25_; lean_object* v___x_26_; 
lean_dec(v_h__2_22_);
v_val_25_ = lean_ctor_get(v_x_20_, 0);
lean_inc(v_val_25_);
lean_dec_ref_known(v_x_20_, 1);
v___x_26_ = lean_apply_1(v_h__1_21_, v_val_25_);
return v___x_26_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Param_0__TensorEngine_Rules_need_match__1_splitter(lean_object* v_00_u03b1_27_, lean_object* v_motive_28_, lean_object* v_x_29_, lean_object* v_h__1_30_, lean_object* v_h__2_31_){
_start:
{
if (lean_obj_tag(v_x_29_) == 0)
{
lean_object* v___x_32_; lean_object* v___x_33_; 
lean_dec(v_h__1_30_);
v___x_32_ = lean_box(0);
v___x_33_ = lean_apply_1(v_h__2_31_, v___x_32_);
return v___x_33_;
}
else
{
lean_object* v_val_34_; lean_object* v___x_35_; 
lean_dec(v_h__2_31_);
v_val_34_ = lean_ctor_get(v_x_29_, 0);
lean_inc(v_val_34_);
lean_dec_ref_known(v_x_29_, 1);
v___x_35_ = lean_apply_1(v_h__1_30_, v_val_34_);
return v___x_35_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Param_0__TensorEngine_Rules_Exp_maxList_match__1_splitter___redArg(lean_object* v_x_36_, lean_object* v_h__1_37_, lean_object* v_h__2_38_){
_start:
{
if (lean_obj_tag(v_x_36_) == 0)
{
lean_object* v___x_39_; lean_object* v___x_40_; 
lean_dec(v_h__2_38_);
v___x_39_ = lean_box(0);
v___x_40_ = lean_apply_1(v_h__1_37_, v___x_39_);
return v___x_40_;
}
else
{
lean_object* v_head_41_; lean_object* v_tail_42_; lean_object* v___x_43_; 
lean_dec(v_h__1_37_);
v_head_41_ = lean_ctor_get(v_x_36_, 0);
lean_inc(v_head_41_);
v_tail_42_ = lean_ctor_get(v_x_36_, 1);
lean_inc(v_tail_42_);
lean_dec_ref_known(v_x_36_, 2);
v___x_43_ = lean_apply_2(v_h__2_38_, v_head_41_, v_tail_42_);
return v___x_43_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Param_0__TensorEngine_Rules_Exp_maxList_match__1_splitter(lean_object* v_motive_44_, lean_object* v_x_45_, lean_object* v_h__1_46_, lean_object* v_h__2_47_){
_start:
{
if (lean_obj_tag(v_x_45_) == 0)
{
lean_object* v___x_48_; lean_object* v___x_49_; 
lean_dec(v_h__2_47_);
v___x_48_ = lean_box(0);
v___x_49_ = lean_apply_1(v_h__1_46_, v___x_48_);
return v___x_49_;
}
else
{
lean_object* v_head_50_; lean_object* v_tail_51_; lean_object* v___x_52_; 
lean_dec(v_h__1_46_);
v_head_50_ = lean_ctor_get(v_x_45_, 0);
lean_inc(v_head_50_);
v_tail_51_ = lean_ctor_get(v_x_45_, 1);
lean_inc(v_tail_51_);
lean_dec_ref_known(v_x_45_, 2);
v___x_52_ = lean_apply_2(v_h__2_47_, v_head_50_, v_tail_51_);
return v___x_52_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Backward2Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta4Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward2Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GenRules(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Model(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Param(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Backward2Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta4Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward2Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GenRules(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Model(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
