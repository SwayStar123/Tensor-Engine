// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.ChannelBridge
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.ChannelGraph public import TensorEngine.Proofs.RuleCheck.Delta public import TensorEngine.Proofs.RuleCheck.Delta2 public import TensorEngine.Proofs.RuleCheck.Delta3 public import TensorEngine.Proofs.RuleCheck.Delta4 public import TensorEngine.Proofs.RuleCheck.NoEmit public import TensorEngine.Proofs.RuleCheck.PerOp6Delta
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
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelBridge_0__TensorEngine_Rules_chq_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelBridge_0__TensorEngine_Rules_chq_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelBridge_0__TensorEngine_Rules_chq_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelBridge_0__TensorEngine_Rules_chq_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelBridge_0__TensorEngine_Rules_need_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelBridge_0__TensorEngine_Rules_need_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelBridge_0__TensorEngine_Rules_chq_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_, lean_object* v_h__3_4_){
_start:
{
lean_object* v_zero_5_; uint8_t v_isZero_6_; 
v_zero_5_ = lean_unsigned_to_nat(0u);
v_isZero_6_ = lean_nat_dec_eq(v_x_1_, v_zero_5_);
if (v_isZero_6_ == 1)
{
lean_object* v___x_7_; lean_object* v___x_8_; 
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
v___x_7_ = lean_box(0);
v___x_8_ = lean_apply_1(v_h__1_2_, v___x_7_);
return v___x_8_;
}
else
{
lean_object* v_one_9_; lean_object* v_n_10_; uint8_t v_isZero_11_; 
lean_dec(v_h__1_2_);
v_one_9_ = lean_unsigned_to_nat(1u);
v_n_10_ = lean_nat_sub(v_x_1_, v_one_9_);
v_isZero_11_ = lean_nat_dec_eq(v_n_10_, v_zero_5_);
if (v_isZero_11_ == 1)
{
lean_object* v___x_12_; lean_object* v___x_13_; 
lean_dec(v_n_10_);
lean_dec(v_h__3_4_);
v___x_12_ = lean_box(0);
v___x_13_ = lean_apply_1(v_h__2_3_, v___x_12_);
return v___x_13_;
}
else
{
lean_object* v_n_14_; uint8_t v_isZero_15_; lean_object* v___x_16_; lean_object* v___x_17_; 
lean_dec(v_h__2_3_);
v_n_14_ = lean_nat_sub(v_n_10_, v_one_9_);
lean_dec(v_n_10_);
v_isZero_15_ = lean_nat_dec_eq(v_n_14_, v_zero_5_);
lean_dec(v_n_14_);
v___x_16_ = lean_box(0);
v___x_17_ = lean_apply_1(v_h__3_4_, v___x_16_);
return v___x_17_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelBridge_0__TensorEngine_Rules_chq_match__1_splitter___redArg___boxed(lean_object* v_x_18_, lean_object* v_h__1_19_, lean_object* v_h__2_20_, lean_object* v_h__3_21_){
_start:
{
lean_object* v_res_22_; 
v_res_22_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelBridge_0__TensorEngine_Rules_chq_match__1_splitter___redArg(v_x_18_, v_h__1_19_, v_h__2_20_, v_h__3_21_);
lean_dec(v_x_18_);
return v_res_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelBridge_0__TensorEngine_Rules_chq_match__1_splitter(lean_object* v_motive_23_, lean_object* v_x_24_, lean_object* v_h__1_25_, lean_object* v_h__2_26_, lean_object* v_h__3_27_){
_start:
{
lean_object* v_zero_28_; uint8_t v_isZero_29_; 
v_zero_28_ = lean_unsigned_to_nat(0u);
v_isZero_29_ = lean_nat_dec_eq(v_x_24_, v_zero_28_);
if (v_isZero_29_ == 1)
{
lean_object* v___x_30_; lean_object* v___x_31_; 
lean_dec(v_h__3_27_);
lean_dec(v_h__2_26_);
v___x_30_ = lean_box(0);
v___x_31_ = lean_apply_1(v_h__1_25_, v___x_30_);
return v___x_31_;
}
else
{
lean_object* v_one_32_; lean_object* v_n_33_; uint8_t v_isZero_34_; 
lean_dec(v_h__1_25_);
v_one_32_ = lean_unsigned_to_nat(1u);
v_n_33_ = lean_nat_sub(v_x_24_, v_one_32_);
v_isZero_34_ = lean_nat_dec_eq(v_n_33_, v_zero_28_);
if (v_isZero_34_ == 1)
{
lean_object* v___x_35_; lean_object* v___x_36_; 
lean_dec(v_n_33_);
lean_dec(v_h__3_27_);
v___x_35_ = lean_box(0);
v___x_36_ = lean_apply_1(v_h__2_26_, v___x_35_);
return v___x_36_;
}
else
{
lean_object* v_n_37_; uint8_t v_isZero_38_; lean_object* v___x_39_; lean_object* v___x_40_; 
lean_dec(v_h__2_26_);
v_n_37_ = lean_nat_sub(v_n_33_, v_one_32_);
lean_dec(v_n_33_);
v_isZero_38_ = lean_nat_dec_eq(v_n_37_, v_zero_28_);
lean_dec(v_n_37_);
v___x_39_ = lean_box(0);
v___x_40_ = lean_apply_1(v_h__3_27_, v___x_39_);
return v___x_40_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelBridge_0__TensorEngine_Rules_chq_match__1_splitter___boxed(lean_object* v_motive_41_, lean_object* v_x_42_, lean_object* v_h__1_43_, lean_object* v_h__2_44_, lean_object* v_h__3_45_){
_start:
{
lean_object* v_res_46_; 
v_res_46_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelBridge_0__TensorEngine_Rules_chq_match__1_splitter(v_motive_41_, v_x_42_, v_h__1_43_, v_h__2_44_, v_h__3_45_);
lean_dec(v_x_42_);
return v_res_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelBridge_0__TensorEngine_Rules_need_match__1_splitter___redArg(lean_object* v_x_47_, lean_object* v_h__1_48_, lean_object* v_h__2_49_){
_start:
{
if (lean_obj_tag(v_x_47_) == 0)
{
lean_object* v___x_50_; lean_object* v___x_51_; 
lean_dec(v_h__1_48_);
v___x_50_ = lean_box(0);
v___x_51_ = lean_apply_1(v_h__2_49_, v___x_50_);
return v___x_51_;
}
else
{
lean_object* v_val_52_; lean_object* v___x_53_; 
lean_dec(v_h__2_49_);
v_val_52_ = lean_ctor_get(v_x_47_, 0);
lean_inc(v_val_52_);
lean_dec_ref_known(v_x_47_, 1);
v___x_53_ = lean_apply_1(v_h__1_48_, v_val_52_);
return v___x_53_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelBridge_0__TensorEngine_Rules_need_match__1_splitter(lean_object* v_00_u03b1_54_, lean_object* v_motive_55_, lean_object* v_x_56_, lean_object* v_h__1_57_, lean_object* v_h__2_58_){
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
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelGraph(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta2(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta3(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta4(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_NoEmit(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_PerOp6Delta(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelBridge(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelGraph(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta2(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta3(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta4(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_NoEmit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_PerOp6Delta(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
