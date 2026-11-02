// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.Delta4
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.BackwardBasic public import TensorEngine.Proofs.RuleCheck.Delta4Basic public import TensorEngine.Proofs.RuleCheck.Forward2Basic public import TensorEngine.Proofs.RuleCheck.GenRules public import TensorEngine.Proofs.RuleCheck.Present public import TensorEngine.Rules.Delta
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta4_0__TensorEngine_Rules_sumOpt_match__3_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta4_0__TensorEngine_Rules_sumOpt_match__3_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta4_0__TensorEngine_Rules_Claim_coef_match__3_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta4_0__TensorEngine_Rules_Claim_coef_match__3_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta4_0__TensorEngine_Rules_Claim_coef_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta4_0__TensorEngine_Rules_Claim_coef_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta4_0__TensorEngine_Rules_branchTerms_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta4_0__TensorEngine_Rules_branchTerms_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta4_0__TensorEngine_Rules_sumOpt_match__3_splitter___redArg(lean_object* v_parts_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
if (lean_obj_tag(v_parts_1_) == 0)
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
v_head_6_ = lean_ctor_get(v_parts_1_, 0);
lean_inc(v_head_6_);
v_tail_7_ = lean_ctor_get(v_parts_1_, 1);
lean_inc(v_tail_7_);
lean_dec_ref_known(v_parts_1_, 2);
v___x_8_ = lean_apply_2(v_h__2_3_, v_head_6_, v_tail_7_);
return v___x_8_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta4_0__TensorEngine_Rules_sumOpt_match__3_splitter(lean_object* v_motive_9_, lean_object* v_parts_10_, lean_object* v_h__1_11_, lean_object* v_h__2_12_){
_start:
{
if (lean_obj_tag(v_parts_10_) == 0)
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
v_head_15_ = lean_ctor_get(v_parts_10_, 0);
lean_inc(v_head_15_);
v_tail_16_ = lean_ctor_get(v_parts_10_, 1);
lean_inc(v_tail_16_);
lean_dec_ref_known(v_parts_10_, 2);
v___x_17_ = lean_apply_2(v_h__2_12_, v_head_15_, v_tail_16_);
return v___x_17_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta4_0__TensorEngine_Rules_Claim_coef_match__3_splitter___redArg(lean_object* v_x_18_, lean_object* v_h__1_19_, lean_object* v_h__2_20_){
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta4_0__TensorEngine_Rules_Claim_coef_match__3_splitter(lean_object* v_motive_25_, lean_object* v_x_26_, lean_object* v_h__1_27_, lean_object* v_h__2_28_){
_start:
{
if (lean_obj_tag(v_x_26_) == 0)
{
lean_object* v___x_29_; lean_object* v___x_30_; 
lean_dec(v_h__1_27_);
v___x_29_ = lean_box(0);
v___x_30_ = lean_apply_1(v_h__2_28_, v___x_29_);
return v___x_30_;
}
else
{
lean_object* v_val_31_; lean_object* v___x_32_; 
lean_dec(v_h__2_28_);
v_val_31_ = lean_ctor_get(v_x_26_, 0);
lean_inc(v_val_31_);
lean_dec_ref_known(v_x_26_, 1);
v___x_32_ = lean_apply_1(v_h__1_27_, v_val_31_);
return v___x_32_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta4_0__TensorEngine_Rules_Claim_coef_match__1_splitter___redArg(lean_object* v_x_33_, lean_object* v_h__1_34_, lean_object* v_h__2_35_){
_start:
{
if (lean_obj_tag(v_x_33_) == 0)
{
lean_object* v___x_36_; lean_object* v___x_37_; 
lean_dec(v_h__1_34_);
v___x_36_ = lean_box(0);
v___x_37_ = lean_apply_1(v_h__2_35_, v___x_36_);
return v___x_37_;
}
else
{
lean_object* v_val_38_; lean_object* v___x_39_; 
lean_dec(v_h__2_35_);
v_val_38_ = lean_ctor_get(v_x_33_, 0);
lean_inc(v_val_38_);
lean_dec_ref_known(v_x_33_, 1);
v___x_39_ = lean_apply_1(v_h__1_34_, v_val_38_);
return v___x_39_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta4_0__TensorEngine_Rules_Claim_coef_match__1_splitter(lean_object* v_motive_40_, lean_object* v_x_41_, lean_object* v_h__1_42_, lean_object* v_h__2_43_){
_start:
{
if (lean_obj_tag(v_x_41_) == 0)
{
lean_object* v___x_44_; lean_object* v___x_45_; 
lean_dec(v_h__1_42_);
v___x_44_ = lean_box(0);
v___x_45_ = lean_apply_1(v_h__2_43_, v___x_44_);
return v___x_45_;
}
else
{
lean_object* v_val_46_; lean_object* v___x_47_; 
lean_dec(v_h__2_43_);
v_val_46_ = lean_ctor_get(v_x_41_, 0);
lean_inc(v_val_46_);
lean_dec_ref_known(v_x_41_, 1);
v___x_47_ = lean_apply_1(v_h__1_42_, v_val_46_);
return v___x_47_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta4_0__TensorEngine_Rules_branchTerms_match__1_splitter___redArg(lean_object* v_x_48_, lean_object* v_h__1_49_, lean_object* v_h__2_50_){
_start:
{
if (lean_obj_tag(v_x_48_) == 0)
{
lean_object* v___x_51_; lean_object* v___x_52_; 
lean_dec(v_h__1_49_);
v___x_51_ = lean_box(0);
v___x_52_ = lean_apply_1(v_h__2_50_, v___x_51_);
return v___x_52_;
}
else
{
lean_object* v_val_53_; lean_object* v___x_54_; 
lean_dec(v_h__2_50_);
v_val_53_ = lean_ctor_get(v_x_48_, 0);
lean_inc(v_val_53_);
lean_dec_ref_known(v_x_48_, 1);
v___x_54_ = lean_apply_1(v_h__1_49_, v_val_53_);
return v___x_54_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta4_0__TensorEngine_Rules_branchTerms_match__1_splitter(lean_object* v_motive_55_, lean_object* v_x_56_, lean_object* v_h__1_57_, lean_object* v_h__2_58_){
_start:
{
if (lean_obj_tag(v_x_56_) == 0)
{
lean_object* v___x_59_; lean_object* v___x_60_; 
lean_dec(v_h__1_57_);
v___x_59_ = lean_box(0);
v___x_60_ = lean_apply_1(v_h__2_58_, v___x_59_);
return v___x_60_;
}
else
{
lean_object* v_val_61_; lean_object* v___x_62_; 
lean_dec(v_h__2_58_);
v_val_61_ = lean_ctor_get(v_x_56_, 0);
lean_inc(v_val_61_);
lean_dec_ref_known(v_x_56_, 1);
v___x_62_ = lean_apply_1(v_h__1_57_, v_val_61_);
return v___x_62_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_BackwardBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta4Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward2Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GenRules(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Present(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Delta(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta4(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GenRules(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Present(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Delta(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
