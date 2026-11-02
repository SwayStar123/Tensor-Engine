// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.Backward2
// Imports: public import Init public meta import Init public import Mathlib.Probability.Independence.Basic public import TensorEngine.Proofs.RuleCheck.Backward2Basic public import TensorEngine.Proofs.RuleCheck.Delta4Basic public import TensorEngine.Proofs.RuleCheck.Forward2Basic public import TensorEngine.Proofs.RuleCheck.GenRules public import TensorEngine.Rules.Backward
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Backward2_0__TensorEngine_Rules_Exp_maxList_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Backward2_0__TensorEngine_Rules_Exp_maxList_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Backward2_0__TensorEngine_Rules_need_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Backward2_0__TensorEngine_Rules_need_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Backward2_0__TensorEngine_Rules_Claim_termValue_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Backward2_0__TensorEngine_Rules_Claim_termValue_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Backward2_0__List_forIn_x27__cons_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Backward2_0__List_forIn_x27__cons_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Backward2_0__TensorEngine_Rules_Exp_maxList_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
if (lean_obj_tag(v_x_1_) == 0)
{
lean_object* v___x_4_; lean_object* v___x_5_; 
lean_dec(v_h__2_3_);
v___x_4_ = lean_box(0);
v___x_5_ = lean_apply_1(v_h__1_2_, v___x_4_);
return v___x_5_;
}
else
{
lean_object* v_head_6_; lean_object* v_tail_7_; lean_object* v___x_8_; 
lean_dec(v_h__1_2_);
v_head_6_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_head_6_);
v_tail_7_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_tail_7_);
lean_dec_ref_known(v_x_1_, 2);
v___x_8_ = lean_apply_2(v_h__2_3_, v_head_6_, v_tail_7_);
return v___x_8_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Backward2_0__TensorEngine_Rules_Exp_maxList_match__1_splitter(lean_object* v_motive_9_, lean_object* v_x_10_, lean_object* v_h__1_11_, lean_object* v_h__2_12_){
_start:
{
if (lean_obj_tag(v_x_10_) == 0)
{
lean_object* v___x_13_; lean_object* v___x_14_; 
lean_dec(v_h__2_12_);
v___x_13_ = lean_box(0);
v___x_14_ = lean_apply_1(v_h__1_11_, v___x_13_);
return v___x_14_;
}
else
{
lean_object* v_head_15_; lean_object* v_tail_16_; lean_object* v___x_17_; 
lean_dec(v_h__1_11_);
v_head_15_ = lean_ctor_get(v_x_10_, 0);
lean_inc(v_head_15_);
v_tail_16_ = lean_ctor_get(v_x_10_, 1);
lean_inc(v_tail_16_);
lean_dec_ref_known(v_x_10_, 2);
v___x_17_ = lean_apply_2(v_h__2_12_, v_head_15_, v_tail_16_);
return v___x_17_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Backward2_0__TensorEngine_Rules_need_match__1_splitter___redArg(lean_object* v_x_18_, lean_object* v_h__1_19_, lean_object* v_h__2_20_){
_start:
{
if (lean_obj_tag(v_x_18_) == 0)
{
lean_object* v___x_21_; lean_object* v___x_22_; 
lean_dec(v_h__1_19_);
v___x_21_ = lean_box(0);
v___x_22_ = lean_apply_1(v_h__2_20_, v___x_21_);
return v___x_22_;
}
else
{
lean_object* v_val_23_; lean_object* v___x_24_; 
lean_dec(v_h__2_20_);
v_val_23_ = lean_ctor_get(v_x_18_, 0);
lean_inc(v_val_23_);
lean_dec_ref_known(v_x_18_, 1);
v___x_24_ = lean_apply_1(v_h__1_19_, v_val_23_);
return v___x_24_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Backward2_0__TensorEngine_Rules_need_match__1_splitter(lean_object* v_00_u03b1_25_, lean_object* v_motive_26_, lean_object* v_x_27_, lean_object* v_h__1_28_, lean_object* v_h__2_29_){
_start:
{
if (lean_obj_tag(v_x_27_) == 0)
{
lean_object* v___x_30_; lean_object* v___x_31_; 
lean_dec(v_h__1_28_);
v___x_30_ = lean_box(0);
v___x_31_ = lean_apply_1(v_h__2_29_, v___x_30_);
return v___x_31_;
}
else
{
lean_object* v_val_32_; lean_object* v___x_33_; 
lean_dec(v_h__2_29_);
v_val_32_ = lean_ctor_get(v_x_27_, 0);
lean_inc(v_val_32_);
lean_dec_ref_known(v_x_27_, 1);
v___x_33_ = lean_apply_1(v_h__1_28_, v_val_32_);
return v___x_33_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Backward2_0__TensorEngine_Rules_Claim_termValue_match__1_splitter___redArg(lean_object* v_x_34_, lean_object* v_h__1_35_, lean_object* v_h__2_36_){
_start:
{
if (lean_obj_tag(v_x_34_) == 0)
{
lean_object* v___x_37_; lean_object* v___x_38_; 
lean_dec(v_h__1_35_);
v___x_37_ = lean_box(0);
v___x_38_ = lean_apply_1(v_h__2_36_, v___x_37_);
return v___x_38_;
}
else
{
lean_object* v_val_39_; lean_object* v_fst_40_; lean_object* v_snd_41_; lean_object* v___x_42_; 
lean_dec(v_h__2_36_);
v_val_39_ = lean_ctor_get(v_x_34_, 0);
lean_inc(v_val_39_);
lean_dec_ref_known(v_x_34_, 1);
v_fst_40_ = lean_ctor_get(v_val_39_, 0);
lean_inc(v_fst_40_);
v_snd_41_ = lean_ctor_get(v_val_39_, 1);
lean_inc(v_snd_41_);
lean_dec(v_val_39_);
v___x_42_ = lean_apply_2(v_h__1_35_, v_fst_40_, v_snd_41_);
return v___x_42_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Backward2_0__TensorEngine_Rules_Claim_termValue_match__1_splitter(lean_object* v_motive_43_, lean_object* v_x_44_, lean_object* v_h__1_45_, lean_object* v_h__2_46_){
_start:
{
if (lean_obj_tag(v_x_44_) == 0)
{
lean_object* v___x_47_; lean_object* v___x_48_; 
lean_dec(v_h__1_45_);
v___x_47_ = lean_box(0);
v___x_48_ = lean_apply_1(v_h__2_46_, v___x_47_);
return v___x_48_;
}
else
{
lean_object* v_val_49_; lean_object* v_fst_50_; lean_object* v_snd_51_; lean_object* v___x_52_; 
lean_dec(v_h__2_46_);
v_val_49_ = lean_ctor_get(v_x_44_, 0);
lean_inc(v_val_49_);
lean_dec_ref_known(v_x_44_, 1);
v_fst_50_ = lean_ctor_get(v_val_49_, 0);
lean_inc(v_fst_50_);
v_snd_51_ = lean_ctor_get(v_val_49_, 1);
lean_inc(v_snd_51_);
lean_dec(v_val_49_);
v___x_52_ = lean_apply_2(v_h__1_45_, v_fst_50_, v_snd_51_);
return v___x_52_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Backward2_0__List_forIn_x27__cons_match__1_splitter___redArg(lean_object* v_x_53_, lean_object* v_h__1_54_, lean_object* v_h__2_55_){
_start:
{
if (lean_obj_tag(v_x_53_) == 0)
{
lean_object* v_a_56_; lean_object* v___x_57_; 
lean_dec(v_h__2_55_);
v_a_56_ = lean_ctor_get(v_x_53_, 0);
lean_inc(v_a_56_);
lean_dec_ref_known(v_x_53_, 1);
v___x_57_ = lean_apply_1(v_h__1_54_, v_a_56_);
return v___x_57_;
}
else
{
lean_object* v_a_58_; lean_object* v___x_59_; 
lean_dec(v_h__1_54_);
v_a_58_ = lean_ctor_get(v_x_53_, 0);
lean_inc(v_a_58_);
lean_dec_ref_known(v_x_53_, 1);
v___x_59_ = lean_apply_1(v_h__2_55_, v_a_58_);
return v___x_59_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Backward2_0__List_forIn_x27__cons_match__1_splitter(lean_object* v_00_u03b2_60_, lean_object* v_motive_61_, lean_object* v_x_62_, lean_object* v_h__1_63_, lean_object* v_h__2_64_){
_start:
{
if (lean_obj_tag(v_x_62_) == 0)
{
lean_object* v_a_65_; lean_object* v___x_66_; 
lean_dec(v_h__2_64_);
v_a_65_ = lean_ctor_get(v_x_62_, 0);
lean_inc(v_a_65_);
lean_dec_ref_known(v_x_62_, 1);
v___x_66_ = lean_apply_1(v_h__1_63_, v_a_65_);
return v___x_66_;
}
else
{
lean_object* v_a_67_; lean_object* v___x_68_; 
lean_dec(v_h__1_63_);
v_a_67_ = lean_ctor_get(v_x_62_, 0);
lean_inc(v_a_67_);
lean_dec_ref_known(v_x_62_, 1);
v___x_68_ = lean_apply_1(v_h__2_64_, v_a_67_);
return v___x_68_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Backward2Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta4Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward2Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GenRules(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Backward(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Backward2(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_Backward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
