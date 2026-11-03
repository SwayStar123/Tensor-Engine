// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.PerOp6Delta
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.PerOp6Basic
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp6Delta_0__TensorEngine_Rules_need_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp6Delta_0__TensorEngine_Rules_need_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp6Delta_0__TensorEngine_Rules_sumOpt_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp6Delta_0__TensorEngine_Rules_sumOpt_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp6Delta_0__TensorEngine_Rules_Claim_termValue_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp6Delta_0__TensorEngine_Rules_Claim_termValue_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp6Delta_0__TensorEngine_Rules_need_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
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
lean_object* v_val_6_; lean_object* v___x_7_; 
lean_dec(v_h__2_3_);
v_val_6_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_val_6_);
lean_dec_ref_known(v_x_1_, 1);
v___x_7_ = lean_apply_1(v_h__1_2_, v_val_6_);
return v___x_7_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp6Delta_0__TensorEngine_Rules_need_match__1_splitter(lean_object* v_00_u03b1_8_, lean_object* v_motive_9_, lean_object* v_x_10_, lean_object* v_h__1_11_, lean_object* v_h__2_12_){
_start:
{
if (lean_obj_tag(v_x_10_) == 0)
{
lean_object* v___x_13_; lean_object* v___x_14_; 
lean_dec(v_h__1_11_);
v___x_13_ = lean_box(0);
v___x_14_ = lean_apply_1(v_h__2_12_, v___x_13_);
return v___x_14_;
}
else
{
lean_object* v_val_15_; lean_object* v___x_16_; 
lean_dec(v_h__2_12_);
v_val_15_ = lean_ctor_get(v_x_10_, 0);
lean_inc(v_val_15_);
lean_dec_ref_known(v_x_10_, 1);
v___x_16_ = lean_apply_1(v_h__1_11_, v_val_15_);
return v___x_16_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp6Delta_0__TensorEngine_Rules_sumOpt_match__1_splitter___redArg(lean_object* v_acc_17_, lean_object* v_x_18_, lean_object* v_h__1_19_, lean_object* v_h__2_20_){
_start:
{
if (lean_obj_tag(v_acc_17_) == 1)
{
if (lean_obj_tag(v_x_18_) == 1)
{
lean_object* v_val_21_; lean_object* v_val_22_; lean_object* v___x_23_; 
lean_dec(v_h__2_20_);
v_val_21_ = lean_ctor_get(v_acc_17_, 0);
lean_inc(v_val_21_);
lean_dec_ref_known(v_acc_17_, 1);
v_val_22_ = lean_ctor_get(v_x_18_, 0);
lean_inc(v_val_22_);
lean_dec_ref_known(v_x_18_, 1);
v___x_23_ = lean_apply_2(v_h__1_19_, v_val_21_, v_val_22_);
return v___x_23_;
}
else
{
lean_object* v___x_24_; 
lean_dec(v_h__1_19_);
v___x_24_ = lean_apply_3(v_h__2_20_, v_acc_17_, v_x_18_, lean_box(0));
return v___x_24_;
}
}
else
{
lean_object* v___x_25_; 
lean_dec(v_h__1_19_);
v___x_25_ = lean_apply_3(v_h__2_20_, v_acc_17_, v_x_18_, lean_box(0));
return v___x_25_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp6Delta_0__TensorEngine_Rules_sumOpt_match__1_splitter(lean_object* v_motive_26_, lean_object* v_acc_27_, lean_object* v_x_28_, lean_object* v_h__1_29_, lean_object* v_h__2_30_){
_start:
{
if (lean_obj_tag(v_acc_27_) == 1)
{
if (lean_obj_tag(v_x_28_) == 1)
{
lean_object* v_val_31_; lean_object* v_val_32_; lean_object* v___x_33_; 
lean_dec(v_h__2_30_);
v_val_31_ = lean_ctor_get(v_acc_27_, 0);
lean_inc(v_val_31_);
lean_dec_ref_known(v_acc_27_, 1);
v_val_32_ = lean_ctor_get(v_x_28_, 0);
lean_inc(v_val_32_);
lean_dec_ref_known(v_x_28_, 1);
v___x_33_ = lean_apply_2(v_h__1_29_, v_val_31_, v_val_32_);
return v___x_33_;
}
else
{
lean_object* v___x_34_; 
lean_dec(v_h__1_29_);
v___x_34_ = lean_apply_3(v_h__2_30_, v_acc_27_, v_x_28_, lean_box(0));
return v___x_34_;
}
}
else
{
lean_object* v___x_35_; 
lean_dec(v_h__1_29_);
v___x_35_ = lean_apply_3(v_h__2_30_, v_acc_27_, v_x_28_, lean_box(0));
return v___x_35_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp6Delta_0__TensorEngine_Rules_Claim_termValue_match__1_splitter___redArg(lean_object* v_x_36_, lean_object* v_h__1_37_, lean_object* v_h__2_38_){
_start:
{
if (lean_obj_tag(v_x_36_) == 0)
{
lean_object* v___x_39_; lean_object* v___x_40_; 
lean_dec(v_h__1_37_);
v___x_39_ = lean_box(0);
v___x_40_ = lean_apply_1(v_h__2_38_, v___x_39_);
return v___x_40_;
}
else
{
lean_object* v_val_41_; lean_object* v_fst_42_; lean_object* v_snd_43_; lean_object* v___x_44_; 
lean_dec(v_h__2_38_);
v_val_41_ = lean_ctor_get(v_x_36_, 0);
lean_inc(v_val_41_);
lean_dec_ref_known(v_x_36_, 1);
v_fst_42_ = lean_ctor_get(v_val_41_, 0);
lean_inc(v_fst_42_);
v_snd_43_ = lean_ctor_get(v_val_41_, 1);
lean_inc(v_snd_43_);
lean_dec(v_val_41_);
v___x_44_ = lean_apply_2(v_h__1_37_, v_fst_42_, v_snd_43_);
return v___x_44_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_PerOp6Delta_0__TensorEngine_Rules_Claim_termValue_match__1_splitter(lean_object* v_motive_45_, lean_object* v_x_46_, lean_object* v_h__1_47_, lean_object* v_h__2_48_){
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
lean_object* v_val_51_; lean_object* v_fst_52_; lean_object* v_snd_53_; lean_object* v___x_54_; 
lean_dec(v_h__2_48_);
v_val_51_ = lean_ctor_get(v_x_46_, 0);
lean_inc(v_val_51_);
lean_dec_ref_known(v_x_46_, 1);
v_fst_52_ = lean_ctor_get(v_val_51_, 0);
lean_inc(v_fst_52_);
v_snd_53_ = lean_ctor_get(v_val_51_, 1);
lean_inc(v_snd_53_);
lean_dec(v_val_51_);
v___x_54_ = lean_apply_2(v_h__1_47_, v_fst_52_, v_snd_53_);
return v___x_54_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_PerOp6Basic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_PerOp6Delta(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_PerOp6Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
