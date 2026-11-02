// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.Forward2
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.Forward2Basic public import TensorEngine.Proofs.RuleCheck.ForwardBasic public import TensorEngine.Proofs.RuleCheck.GenRules public import TensorEngine.Rules.Forward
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Forward2_0__TensorEngine_Rules_Claim_termValue_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Forward2_0__TensorEngine_Rules_Claim_termValue_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Forward2_0__TensorEngine_Rules_l2Shift_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Forward2_0__TensorEngine_Rules_l2Shift_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Forward2_0__TensorEngine_Rules_need_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Forward2_0__TensorEngine_Rules_need_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Forward2_0__TensorEngine_Rules_Claim_termValue_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Forward2_0__TensorEngine_Rules_Claim_termValue_match__1_splitter(lean_object* v_motive_10_, lean_object* v_x_11_, lean_object* v_h__1_12_, lean_object* v_h__2_13_){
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Forward2_0__TensorEngine_Rules_l2Shift_match__1_splitter___redArg(lean_object* v_____do__lift_20_, lean_object* v_h__1_21_, lean_object* v_h__2_22_){
_start:
{
if (lean_obj_tag(v_____do__lift_20_) == 1)
{
lean_object* v_tail_23_; 
v_tail_23_ = lean_ctor_get(v_____do__lift_20_, 1);
if (lean_obj_tag(v_tail_23_) == 0)
{
lean_object* v_head_24_; lean_object* v___x_25_; 
lean_dec(v_h__2_22_);
v_head_24_ = lean_ctor_get(v_____do__lift_20_, 0);
lean_inc(v_head_24_);
lean_dec_ref_known(v_____do__lift_20_, 2);
v___x_25_ = lean_apply_1(v_h__1_21_, v_head_24_);
return v___x_25_;
}
else
{
lean_object* v___x_26_; 
lean_dec(v_h__1_21_);
v___x_26_ = lean_apply_2(v_h__2_22_, v_____do__lift_20_, lean_box(0));
return v___x_26_;
}
}
else
{
lean_object* v___x_27_; 
lean_dec(v_h__1_21_);
v___x_27_ = lean_apply_2(v_h__2_22_, v_____do__lift_20_, lean_box(0));
return v___x_27_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Forward2_0__TensorEngine_Rules_l2Shift_match__1_splitter(lean_object* v_motive_28_, lean_object* v_____do__lift_29_, lean_object* v_h__1_30_, lean_object* v_h__2_31_){
_start:
{
if (lean_obj_tag(v_____do__lift_29_) == 1)
{
lean_object* v_tail_32_; 
v_tail_32_ = lean_ctor_get(v_____do__lift_29_, 1);
if (lean_obj_tag(v_tail_32_) == 0)
{
lean_object* v_head_33_; lean_object* v___x_34_; 
lean_dec(v_h__2_31_);
v_head_33_ = lean_ctor_get(v_____do__lift_29_, 0);
lean_inc(v_head_33_);
lean_dec_ref_known(v_____do__lift_29_, 2);
v___x_34_ = lean_apply_1(v_h__1_30_, v_head_33_);
return v___x_34_;
}
else
{
lean_object* v___x_35_; 
lean_dec(v_h__1_30_);
v___x_35_ = lean_apply_2(v_h__2_31_, v_____do__lift_29_, lean_box(0));
return v___x_35_;
}
}
else
{
lean_object* v___x_36_; 
lean_dec(v_h__1_30_);
v___x_36_ = lean_apply_2(v_h__2_31_, v_____do__lift_29_, lean_box(0));
return v___x_36_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Forward2_0__TensorEngine_Rules_need_match__1_splitter___redArg(lean_object* v_x_37_, lean_object* v_h__1_38_, lean_object* v_h__2_39_){
_start:
{
if (lean_obj_tag(v_x_37_) == 0)
{
lean_object* v___x_40_; lean_object* v___x_41_; 
lean_dec(v_h__1_38_);
v___x_40_ = lean_box(0);
v___x_41_ = lean_apply_1(v_h__2_39_, v___x_40_);
return v___x_41_;
}
else
{
lean_object* v_val_42_; lean_object* v___x_43_; 
lean_dec(v_h__2_39_);
v_val_42_ = lean_ctor_get(v_x_37_, 0);
lean_inc(v_val_42_);
lean_dec_ref_known(v_x_37_, 1);
v___x_43_ = lean_apply_1(v_h__1_38_, v_val_42_);
return v___x_43_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Forward2_0__TensorEngine_Rules_need_match__1_splitter(lean_object* v_00_u03b1_44_, lean_object* v_motive_45_, lean_object* v_x_46_, lean_object* v_h__1_47_, lean_object* v_h__2_48_){
_start:
{
if (lean_obj_tag(v_x_46_) == 0)
{
lean_object* v___x_49_; lean_object* v___x_50_; 
lean_dec(v_h__1_47_);
v___x_49_ = lean_box(0);
v___x_50_ = lean_apply_1(v_h__2_48_, v___x_49_);
return v___x_50_;
}
else
{
lean_object* v_val_51_; lean_object* v___x_52_; 
lean_dec(v_h__2_48_);
v_val_51_ = lean_ctor_get(v_x_46_, 0);
lean_inc(v_val_51_);
lean_dec_ref_known(v_x_46_, 1);
v___x_52_ = lean_apply_1(v_h__1_47_, v_val_51_);
return v___x_52_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward2Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ForwardBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GenRules(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Forward(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward2(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward2Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ForwardBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GenRules(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Forward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
