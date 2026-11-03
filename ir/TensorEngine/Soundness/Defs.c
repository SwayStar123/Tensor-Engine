// Lean compiler output
// Module: TensorEngine.Soundness.Defs
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Calculus.Deriv.Basic public import TensorEngine.Proofs.Programs.Gauss public import TensorEngine.Proofs.Programs.Tight public import TensorEngine.Proofs.Programs.Training.Defs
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lean_nat_sub(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_product___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_disjSum___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_filter___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_ctorIdx(uint8_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_ctorElim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_ctorElim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_ctorElim(lean_object*, lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_sgd_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_sgd_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_sgd_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_sgd_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_adam_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_adam_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_adam_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_adam_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_ctorIdx(uint8_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_ctorElim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_ctorElim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_ctorElim(lean_object*, lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_sigma_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_sigma_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_sigma_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_sigma_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_mu_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_mu_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_mu_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_mu_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Soundness_Kind_ofNat(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_ofNat___boxed(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Soundness_instDecidableEqKind(uint8_t, uint8_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_instDecidableEqKind___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_layer___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_layer___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_layer(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_layer___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Soundness_entries___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_entries___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_entries(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorIdx___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorIdx___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorIdx(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorIdx___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_pre_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_pre_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_pre_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_act_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_act_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_act_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_out_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_out_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_out_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_dim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_dim___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_dim(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_dim___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_of(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_of___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_ctorIdx___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_ctorIdx___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_ctorIdx(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_ctorIdx___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_init_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_init_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_init_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_change_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_change_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_change_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_action_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_action_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_action_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_pre___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_pre___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0_spec__0___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0_spec__0_spec__1_spec__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0_spec__0_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_pre___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_pre(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_pre___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_pre___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_out___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_out___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_out___lam__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_out___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_out(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_value(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_ctorIdx(uint8_t v_x_1_){
_start:
{
if (v_x_1_ == 0)
{
lean_object* v___x_2_; 
v___x_2_ = lean_unsigned_to_nat(0u);
return v___x_2_;
}
else
{
lean_object* v___x_3_; 
v___x_3_ = lean_unsigned_to_nat(1u);
return v___x_3_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_ctorIdx___boxed(lean_object* v_x_4_){
_start:
{
uint8_t v_x_boxed_5_; lean_object* v_res_6_; 
v_x_boxed_5_ = lean_unbox(v_x_4_);
v_res_6_ = lp_TensorEngine_TensorEngine_Soundness_Opt_ctorIdx(v_x_boxed_5_);
return v_res_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_ctorElim___redArg(lean_object* v_k_7_){
_start:
{
lean_inc(v_k_7_);
return v_k_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_ctorElim___redArg___boxed(lean_object* v_k_8_){
_start:
{
lean_object* v_res_9_; 
v_res_9_ = lp_TensorEngine_TensorEngine_Soundness_Opt_ctorElim___redArg(v_k_8_);
lean_dec(v_k_8_);
return v_res_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_ctorElim(lean_object* v_motive_10_, lean_object* v_ctorIdx_11_, uint8_t v_t_12_, lean_object* v_h_13_, lean_object* v_k_14_){
_start:
{
lean_inc(v_k_14_);
return v_k_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_ctorElim___boxed(lean_object* v_motive_15_, lean_object* v_ctorIdx_16_, lean_object* v_t_17_, lean_object* v_h_18_, lean_object* v_k_19_){
_start:
{
uint8_t v_t_boxed_20_; lean_object* v_res_21_; 
v_t_boxed_20_ = lean_unbox(v_t_17_);
v_res_21_ = lp_TensorEngine_TensorEngine_Soundness_Opt_ctorElim(v_motive_15_, v_ctorIdx_16_, v_t_boxed_20_, v_h_18_, v_k_19_);
lean_dec(v_k_19_);
lean_dec(v_ctorIdx_16_);
return v_res_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_sgd_elim___redArg(lean_object* v_sgd_22_){
_start:
{
lean_inc(v_sgd_22_);
return v_sgd_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_sgd_elim___redArg___boxed(lean_object* v_sgd_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_TensorEngine_TensorEngine_Soundness_Opt_sgd_elim___redArg(v_sgd_23_);
lean_dec(v_sgd_23_);
return v_res_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_sgd_elim(lean_object* v_motive_25_, uint8_t v_t_26_, lean_object* v_h_27_, lean_object* v_sgd_28_){
_start:
{
lean_inc(v_sgd_28_);
return v_sgd_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_sgd_elim___boxed(lean_object* v_motive_29_, lean_object* v_t_30_, lean_object* v_h_31_, lean_object* v_sgd_32_){
_start:
{
uint8_t v_t_boxed_33_; lean_object* v_res_34_; 
v_t_boxed_33_ = lean_unbox(v_t_30_);
v_res_34_ = lp_TensorEngine_TensorEngine_Soundness_Opt_sgd_elim(v_motive_29_, v_t_boxed_33_, v_h_31_, v_sgd_32_);
lean_dec(v_sgd_32_);
return v_res_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_adam_elim___redArg(lean_object* v_adam_35_){
_start:
{
lean_inc(v_adam_35_);
return v_adam_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_adam_elim___redArg___boxed(lean_object* v_adam_36_){
_start:
{
lean_object* v_res_37_; 
v_res_37_ = lp_TensorEngine_TensorEngine_Soundness_Opt_adam_elim___redArg(v_adam_36_);
lean_dec(v_adam_36_);
return v_res_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_adam_elim(lean_object* v_motive_38_, uint8_t v_t_39_, lean_object* v_h_40_, lean_object* v_adam_41_){
_start:
{
lean_inc(v_adam_41_);
return v_adam_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Opt_adam_elim___boxed(lean_object* v_motive_42_, lean_object* v_t_43_, lean_object* v_h_44_, lean_object* v_adam_45_){
_start:
{
uint8_t v_t_boxed_46_; lean_object* v_res_47_; 
v_t_boxed_46_ = lean_unbox(v_t_43_);
v_res_47_ = lp_TensorEngine_TensorEngine_Soundness_Opt_adam_elim(v_motive_42_, v_t_boxed_46_, v_h_44_, v_adam_45_);
lean_dec(v_adam_45_);
return v_res_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_ctorIdx(uint8_t v_x_48_){
_start:
{
if (v_x_48_ == 0)
{
lean_object* v___x_49_; 
v___x_49_ = lean_unsigned_to_nat(0u);
return v___x_49_;
}
else
{
lean_object* v___x_50_; 
v___x_50_ = lean_unsigned_to_nat(1u);
return v___x_50_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_ctorIdx___boxed(lean_object* v_x_51_){
_start:
{
uint8_t v_x_boxed_52_; lean_object* v_res_53_; 
v_x_boxed_52_ = lean_unbox(v_x_51_);
v_res_53_ = lp_TensorEngine_TensorEngine_Soundness_Kind_ctorIdx(v_x_boxed_52_);
return v_res_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_ctorElim___redArg(lean_object* v_k_54_){
_start:
{
lean_inc(v_k_54_);
return v_k_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_ctorElim___redArg___boxed(lean_object* v_k_55_){
_start:
{
lean_object* v_res_56_; 
v_res_56_ = lp_TensorEngine_TensorEngine_Soundness_Kind_ctorElim___redArg(v_k_55_);
lean_dec(v_k_55_);
return v_res_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_ctorElim(lean_object* v_motive_57_, lean_object* v_ctorIdx_58_, uint8_t v_t_59_, lean_object* v_h_60_, lean_object* v_k_61_){
_start:
{
lean_inc(v_k_61_);
return v_k_61_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_ctorElim___boxed(lean_object* v_motive_62_, lean_object* v_ctorIdx_63_, lean_object* v_t_64_, lean_object* v_h_65_, lean_object* v_k_66_){
_start:
{
uint8_t v_t_boxed_67_; lean_object* v_res_68_; 
v_t_boxed_67_ = lean_unbox(v_t_64_);
v_res_68_ = lp_TensorEngine_TensorEngine_Soundness_Kind_ctorElim(v_motive_62_, v_ctorIdx_63_, v_t_boxed_67_, v_h_65_, v_k_66_);
lean_dec(v_k_66_);
lean_dec(v_ctorIdx_63_);
return v_res_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_sigma_elim___redArg(lean_object* v_sigma_69_){
_start:
{
lean_inc(v_sigma_69_);
return v_sigma_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_sigma_elim___redArg___boxed(lean_object* v_sigma_70_){
_start:
{
lean_object* v_res_71_; 
v_res_71_ = lp_TensorEngine_TensorEngine_Soundness_Kind_sigma_elim___redArg(v_sigma_70_);
lean_dec(v_sigma_70_);
return v_res_71_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_sigma_elim(lean_object* v_motive_72_, uint8_t v_t_73_, lean_object* v_h_74_, lean_object* v_sigma_75_){
_start:
{
lean_inc(v_sigma_75_);
return v_sigma_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_sigma_elim___boxed(lean_object* v_motive_76_, lean_object* v_t_77_, lean_object* v_h_78_, lean_object* v_sigma_79_){
_start:
{
uint8_t v_t_boxed_80_; lean_object* v_res_81_; 
v_t_boxed_80_ = lean_unbox(v_t_77_);
v_res_81_ = lp_TensorEngine_TensorEngine_Soundness_Kind_sigma_elim(v_motive_76_, v_t_boxed_80_, v_h_78_, v_sigma_79_);
lean_dec(v_sigma_79_);
return v_res_81_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_mu_elim___redArg(lean_object* v_mu_82_){
_start:
{
lean_inc(v_mu_82_);
return v_mu_82_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_mu_elim___redArg___boxed(lean_object* v_mu_83_){
_start:
{
lean_object* v_res_84_; 
v_res_84_ = lp_TensorEngine_TensorEngine_Soundness_Kind_mu_elim___redArg(v_mu_83_);
lean_dec(v_mu_83_);
return v_res_84_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_mu_elim(lean_object* v_motive_85_, uint8_t v_t_86_, lean_object* v_h_87_, lean_object* v_mu_88_){
_start:
{
lean_inc(v_mu_88_);
return v_mu_88_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_mu_elim___boxed(lean_object* v_motive_89_, lean_object* v_t_90_, lean_object* v_h_91_, lean_object* v_mu_92_){
_start:
{
uint8_t v_t_boxed_93_; lean_object* v_res_94_; 
v_t_boxed_93_ = lean_unbox(v_t_90_);
v_res_94_ = lp_TensorEngine_TensorEngine_Soundness_Kind_mu_elim(v_motive_89_, v_t_boxed_93_, v_h_91_, v_mu_92_);
lean_dec(v_mu_92_);
return v_res_94_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Soundness_Kind_ofNat(lean_object* v_n_95_){
_start:
{
lean_object* v___x_96_; uint8_t v___x_97_; 
v___x_96_ = lean_unsigned_to_nat(0u);
v___x_97_ = lean_nat_dec_le(v_n_95_, v___x_96_);
if (v___x_97_ == 0)
{
uint8_t v___x_98_; 
v___x_98_ = 1;
return v___x_98_;
}
else
{
uint8_t v___x_99_; 
v___x_99_ = 0;
return v___x_99_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Kind_ofNat___boxed(lean_object* v_n_100_){
_start:
{
uint8_t v_res_101_; lean_object* v_r_102_; 
v_res_101_ = lp_TensorEngine_TensorEngine_Soundness_Kind_ofNat(v_n_100_);
lean_dec(v_n_100_);
v_r_102_ = lean_box(v_res_101_);
return v_r_102_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Soundness_instDecidableEqKind(uint8_t v_x_103_, uint8_t v_y_104_){
_start:
{
lean_object* v___x_105_; lean_object* v___x_106_; uint8_t v___x_107_; 
v___x_105_ = lp_TensorEngine_TensorEngine_Soundness_Kind_ctorIdx(v_x_103_);
v___x_106_ = lp_TensorEngine_TensorEngine_Soundness_Kind_ctorIdx(v_y_104_);
v___x_107_ = lean_nat_dec_eq(v___x_105_, v___x_106_);
lean_dec(v___x_106_);
lean_dec(v___x_105_);
return v___x_107_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_instDecidableEqKind___boxed(lean_object* v_x_108_, lean_object* v_y_109_){
_start:
{
uint8_t v_x_13__boxed_110_; uint8_t v_y_14__boxed_111_; uint8_t v_res_112_; lean_object* v_r_113_; 
v_x_13__boxed_110_ = lean_unbox(v_x_108_);
v_y_14__boxed_111_ = lean_unbox(v_y_109_);
v_res_112_ = lp_TensorEngine_TensorEngine_Soundness_instDecidableEqKind(v_x_13__boxed_110_, v_y_14__boxed_111_);
v_r_113_ = lean_box(v_res_112_);
return v_r_113_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_layer___redArg(lean_object* v_k_114_, lean_object* v_x_115_){
_start:
{
if (lean_obj_tag(v_x_115_) == 0)
{
lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; lean_object* v___x_119_; 
v___x_116_ = lean_unsigned_to_nat(1u);
v___x_117_ = lean_nat_add(v_k_114_, v___x_116_);
v___x_118_ = lean_unsigned_to_nat(0u);
v___x_119_ = lean_nat_mod(v___x_118_, v___x_117_);
lean_dec(v___x_117_);
return v___x_119_;
}
else
{
lean_object* v_val_120_; 
v_val_120_ = lean_ctor_get(v_x_115_, 0);
if (lean_obj_tag(v_val_120_) == 0)
{
lean_object* v_val_121_; lean_object* v_fst_122_; lean_object* v___x_123_; lean_object* v___x_124_; 
v_val_121_ = lean_ctor_get(v_val_120_, 0);
v_fst_122_ = lean_ctor_get(v_val_121_, 0);
v___x_123_ = lean_unsigned_to_nat(1u);
v___x_124_ = lean_nat_add(v_fst_122_, v___x_123_);
return v___x_124_;
}
else
{
lean_inc(v_k_114_);
return v_k_114_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_layer___redArg___boxed(lean_object* v_k_125_, lean_object* v_x_126_){
_start:
{
lean_object* v_res_127_; 
v_res_127_ = lp_TensorEngine_TensorEngine_Soundness_layer___redArg(v_k_125_, v_x_126_);
lean_dec_ref(v_x_126_);
lean_dec(v_k_125_);
return v_res_127_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_layer(lean_object* v_k_128_, lean_object* v_d_129_, lean_object* v_n_130_, lean_object* v_x_131_){
_start:
{
lean_object* v___x_132_; 
v___x_132_ = lp_TensorEngine_TensorEngine_Soundness_layer___redArg(v_k_128_, v_x_131_);
return v___x_132_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_layer___boxed(lean_object* v_k_133_, lean_object* v_d_134_, lean_object* v_n_135_, lean_object* v_x_136_){
_start:
{
lean_object* v_res_137_; 
v_res_137_ = lp_TensorEngine_TensorEngine_Soundness_layer(v_k_133_, v_d_134_, v_n_135_, v_x_136_);
lean_dec_ref(v_x_136_);
lean_dec(v_n_135_);
lean_dec(v_d_134_);
lean_dec(v_k_133_);
return v_res_137_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Soundness_entries___lam__0(lean_object* v_k_138_, lean_object* v_l_139_, lean_object* v_a_140_){
_start:
{
lean_object* v___x_141_; uint8_t v___x_142_; 
v___x_141_ = lp_TensorEngine_TensorEngine_Soundness_layer___redArg(v_k_138_, v_a_140_);
v___x_142_ = lean_nat_dec_eq(v___x_141_, v_l_139_);
lean_dec(v___x_141_);
return v___x_142_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_entries___lam__0___boxed(lean_object* v_k_143_, lean_object* v_l_144_, lean_object* v_a_145_){
_start:
{
uint8_t v_res_146_; lean_object* v_r_147_; 
v_res_146_ = lp_TensorEngine_TensorEngine_Soundness_entries___lam__0(v_k_143_, v_l_144_, v_a_145_);
lean_dec_ref(v_a_145_);
lean_dec(v_l_144_);
lean_dec(v_k_143_);
v_r_147_ = lean_box(v_res_146_);
return v_r_147_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_entries(lean_object* v_k_148_, lean_object* v_d_149_, lean_object* v_n_150_, lean_object* v_l_151_){
_start:
{
lean_object* v___f_152_; lean_object* v___x_153_; lean_object* v___x_154_; lean_object* v___x_155_; lean_object* v___x_156_; lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___x_159_; lean_object* v___x_160_; lean_object* v___x_161_; lean_object* v___x_162_; lean_object* v___x_163_; 
lean_inc(v_k_148_);
v___f_152_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_entries___lam__0___boxed), 3, 2);
lean_closure_set(v___f_152_, 0, v_k_148_);
lean_closure_set(v___f_152_, 1, v_l_151_);
v___x_153_ = lean_unsigned_to_nat(1u);
v___x_154_ = lean_nat_sub(v_k_148_, v___x_153_);
lean_dec(v_k_148_);
v___x_155_ = l_List_finRange(v_n_150_);
v___x_156_ = l_List_finRange(v_d_149_);
lean_inc_n(v___x_155_, 3);
v___x_157_ = lp_mathlib_Multiset_product___redArg(v___x_155_, v___x_156_);
v___x_158_ = l_List_finRange(v___x_154_);
v___x_159_ = lp_mathlib_Multiset_product___redArg(v___x_155_, v___x_155_);
v___x_160_ = lp_mathlib_Multiset_product___redArg(v___x_158_, v___x_159_);
v___x_161_ = lp_mathlib_Multiset_disjSum___redArg(v___x_160_, v___x_155_);
v___x_162_ = lp_mathlib_Multiset_disjSum___redArg(v___x_157_, v___x_161_);
v___x_163_ = lp_mathlib_Multiset_filter___redArg(v___f_152_, v___x_162_);
return v___x_163_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorIdx___redArg(lean_object* v_x_164_){
_start:
{
switch(lean_obj_tag(v_x_164_))
{
case 0:
{
lean_object* v___x_165_; 
v___x_165_ = lean_unsigned_to_nat(0u);
return v___x_165_;
}
case 1:
{
lean_object* v___x_166_; 
v___x_166_ = lean_unsigned_to_nat(1u);
return v___x_166_;
}
default: 
{
lean_object* v___x_167_; 
v___x_167_ = lean_unsigned_to_nat(2u);
return v___x_167_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorIdx___redArg___boxed(lean_object* v_x_168_){
_start:
{
lean_object* v_res_169_; 
v_res_169_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorIdx___redArg(v_x_168_);
lean_dec(v_x_168_);
return v_res_169_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorIdx(lean_object* v_k_170_, lean_object* v_x_171_){
_start:
{
lean_object* v___x_172_; 
v___x_172_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorIdx___redArg(v_x_171_);
return v___x_172_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorIdx___boxed(lean_object* v_k_173_, lean_object* v_x_174_){
_start:
{
lean_object* v_res_175_; 
v_res_175_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorIdx(v_k_173_, v_x_174_);
lean_dec(v_x_174_);
lean_dec(v_k_173_);
return v_res_175_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorElim___redArg(lean_object* v_t_176_, lean_object* v_k_177_){
_start:
{
if (lean_obj_tag(v_t_176_) == 2)
{
return v_k_177_;
}
else
{
lean_object* v_m_178_; lean_object* v___x_179_; 
v_m_178_ = lean_ctor_get(v_t_176_, 0);
lean_inc(v_m_178_);
lean_dec(v_t_176_);
v___x_179_ = lean_apply_1(v_k_177_, v_m_178_);
return v___x_179_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorElim(lean_object* v_k_180_, lean_object* v_motive_181_, lean_object* v_ctorIdx_182_, lean_object* v_t_183_, lean_object* v_h_184_, lean_object* v_k_185_){
_start:
{
lean_object* v___x_186_; 
v___x_186_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorElim___redArg(v_t_183_, v_k_185_);
return v___x_186_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorElim___boxed(lean_object* v_k_187_, lean_object* v_motive_188_, lean_object* v_ctorIdx_189_, lean_object* v_t_190_, lean_object* v_h_191_, lean_object* v_k_192_){
_start:
{
lean_object* v_res_193_; 
v_res_193_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorElim(v_k_187_, v_motive_188_, v_ctorIdx_189_, v_t_190_, v_h_191_, v_k_192_);
lean_dec(v_ctorIdx_189_);
lean_dec(v_k_187_);
return v_res_193_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_pre_elim___redArg(lean_object* v_t_194_, lean_object* v_pre_195_){
_start:
{
lean_object* v___x_196_; 
v___x_196_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorElim___redArg(v_t_194_, v_pre_195_);
return v___x_196_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_pre_elim(lean_object* v_k_197_, lean_object* v_motive_198_, lean_object* v_t_199_, lean_object* v_h_200_, lean_object* v_pre_201_){
_start:
{
lean_object* v___x_202_; 
v___x_202_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorElim___redArg(v_t_199_, v_pre_201_);
return v___x_202_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_pre_elim___boxed(lean_object* v_k_203_, lean_object* v_motive_204_, lean_object* v_t_205_, lean_object* v_h_206_, lean_object* v_pre_207_){
_start:
{
lean_object* v_res_208_; 
v_res_208_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_pre_elim(v_k_203_, v_motive_204_, v_t_205_, v_h_206_, v_pre_207_);
lean_dec(v_k_203_);
return v_res_208_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_act_elim___redArg(lean_object* v_t_209_, lean_object* v_act_210_){
_start:
{
lean_object* v___x_211_; 
v___x_211_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorElim___redArg(v_t_209_, v_act_210_);
return v___x_211_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_act_elim(lean_object* v_k_212_, lean_object* v_motive_213_, lean_object* v_t_214_, lean_object* v_h_215_, lean_object* v_act_216_){
_start:
{
lean_object* v___x_217_; 
v___x_217_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorElim___redArg(v_t_214_, v_act_216_);
return v___x_217_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_act_elim___boxed(lean_object* v_k_218_, lean_object* v_motive_219_, lean_object* v_t_220_, lean_object* v_h_221_, lean_object* v_act_222_){
_start:
{
lean_object* v_res_223_; 
v_res_223_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_act_elim(v_k_218_, v_motive_219_, v_t_220_, v_h_221_, v_act_222_);
lean_dec(v_k_218_);
return v_res_223_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_out_elim___redArg(lean_object* v_t_224_, lean_object* v_out_225_){
_start:
{
lean_object* v___x_226_; 
v___x_226_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorElim___redArg(v_t_224_, v_out_225_);
return v___x_226_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_out_elim(lean_object* v_k_227_, lean_object* v_motive_228_, lean_object* v_t_229_, lean_object* v_h_230_, lean_object* v_out_231_){
_start:
{
lean_object* v___x_232_; 
v___x_232_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_ctorElim___redArg(v_t_229_, v_out_231_);
return v___x_232_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_out_elim___boxed(lean_object* v_k_233_, lean_object* v_motive_234_, lean_object* v_t_235_, lean_object* v_h_236_, lean_object* v_out_237_){
_start:
{
lean_object* v_res_238_; 
v_res_238_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_out_elim(v_k_233_, v_motive_234_, v_t_235_, v_h_236_, v_out_237_);
lean_dec(v_k_233_);
return v_res_238_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_dim___redArg(lean_object* v_n_239_, lean_object* v_x_240_){
_start:
{
if (lean_obj_tag(v_x_240_) == 2)
{
lean_object* v___x_241_; 
v___x_241_ = lean_unsigned_to_nat(1u);
return v___x_241_;
}
else
{
lean_inc(v_n_239_);
return v_n_239_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_dim___redArg___boxed(lean_object* v_n_242_, lean_object* v_x_243_){
_start:
{
lean_object* v_res_244_; 
v_res_244_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_dim___redArg(v_n_242_, v_x_243_);
lean_dec(v_x_243_);
lean_dec(v_n_242_);
return v_res_244_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_dim(lean_object* v_k_245_, lean_object* v_n_246_, lean_object* v_x_247_){
_start:
{
lean_object* v___x_248_; 
v___x_248_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_dim___redArg(v_n_246_, v_x_247_);
return v___x_248_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_dim___boxed(lean_object* v_k_249_, lean_object* v_n_250_, lean_object* v_x_251_){
_start:
{
lean_object* v_res_252_; 
v_res_252_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_dim(v_k_249_, v_n_250_, v_x_251_);
lean_dec(v_x_251_);
lean_dec(v_n_250_);
lean_dec(v_k_249_);
return v_res_252_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_of(lean_object* v_k_253_, lean_object* v_l_254_){
_start:
{
uint8_t v___x_255_; 
v___x_255_ = lean_nat_dec_lt(v_l_254_, v_k_253_);
if (v___x_255_ == 0)
{
lean_object* v___x_256_; 
lean_dec(v_l_254_);
v___x_256_ = lean_box(2);
return v___x_256_;
}
else
{
lean_object* v___x_257_; 
v___x_257_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_257_, 0, v_l_254_);
return v___x_257_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Tensor_of___boxed(lean_object* v_k_258_, lean_object* v_l_259_){
_start:
{
lean_object* v_res_260_; 
v_res_260_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_of(v_k_258_, v_l_259_);
lean_dec(v_k_258_);
return v_res_260_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_ctorIdx___redArg(lean_object* v_x_261_){
_start:
{
switch(lean_obj_tag(v_x_261_))
{
case 0:
{
lean_object* v___x_262_; 
v___x_262_ = lean_unsigned_to_nat(0u);
return v___x_262_;
}
case 1:
{
lean_object* v___x_263_; 
v___x_263_ = lean_unsigned_to_nat(1u);
return v___x_263_;
}
default: 
{
lean_object* v___x_264_; 
v___x_264_ = lean_unsigned_to_nat(2u);
return v___x_264_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_ctorIdx___redArg___boxed(lean_object* v_x_265_){
_start:
{
lean_object* v_res_266_; 
v_res_266_ = lp_TensorEngine_TensorEngine_Soundness_Probe_ctorIdx___redArg(v_x_265_);
lean_dec_ref(v_x_265_);
return v_res_266_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_ctorIdx(lean_object* v_k_267_, lean_object* v_x_268_){
_start:
{
lean_object* v___x_269_; 
v___x_269_ = lp_TensorEngine_TensorEngine_Soundness_Probe_ctorIdx___redArg(v_x_268_);
return v___x_269_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_ctorIdx___boxed(lean_object* v_k_270_, lean_object* v_x_271_){
_start:
{
lean_object* v_res_272_; 
v_res_272_ = lp_TensorEngine_TensorEngine_Soundness_Probe_ctorIdx(v_k_270_, v_x_271_);
lean_dec_ref(v_x_271_);
lean_dec(v_k_270_);
return v_res_272_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_ctorElim___redArg(lean_object* v_t_273_, lean_object* v_k_274_){
_start:
{
lean_object* v_t_275_; lean_object* v___x_276_; 
v_t_275_ = lean_ctor_get(v_t_273_, 0);
lean_inc(v_t_275_);
lean_dec_ref(v_t_273_);
v___x_276_ = lean_apply_1(v_k_274_, v_t_275_);
return v___x_276_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_ctorElim(lean_object* v_k_277_, lean_object* v_motive_278_, lean_object* v_ctorIdx_279_, lean_object* v_t_280_, lean_object* v_h_281_, lean_object* v_k_282_){
_start:
{
lean_object* v___x_283_; 
v___x_283_ = lp_TensorEngine_TensorEngine_Soundness_Probe_ctorElim___redArg(v_t_280_, v_k_282_);
return v___x_283_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_ctorElim___boxed(lean_object* v_k_284_, lean_object* v_motive_285_, lean_object* v_ctorIdx_286_, lean_object* v_t_287_, lean_object* v_h_288_, lean_object* v_k_289_){
_start:
{
lean_object* v_res_290_; 
v_res_290_ = lp_TensorEngine_TensorEngine_Soundness_Probe_ctorElim(v_k_284_, v_motive_285_, v_ctorIdx_286_, v_t_287_, v_h_288_, v_k_289_);
lean_dec(v_ctorIdx_286_);
lean_dec(v_k_284_);
return v_res_290_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_init_elim___redArg(lean_object* v_t_291_, lean_object* v_init_292_){
_start:
{
lean_object* v___x_293_; 
v___x_293_ = lp_TensorEngine_TensorEngine_Soundness_Probe_ctorElim___redArg(v_t_291_, v_init_292_);
return v___x_293_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_init_elim(lean_object* v_k_294_, lean_object* v_motive_295_, lean_object* v_t_296_, lean_object* v_h_297_, lean_object* v_init_298_){
_start:
{
lean_object* v___x_299_; 
v___x_299_ = lp_TensorEngine_TensorEngine_Soundness_Probe_ctorElim___redArg(v_t_296_, v_init_298_);
return v___x_299_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_init_elim___boxed(lean_object* v_k_300_, lean_object* v_motive_301_, lean_object* v_t_302_, lean_object* v_h_303_, lean_object* v_init_304_){
_start:
{
lean_object* v_res_305_; 
v_res_305_ = lp_TensorEngine_TensorEngine_Soundness_Probe_init_elim(v_k_300_, v_motive_301_, v_t_302_, v_h_303_, v_init_304_);
lean_dec(v_k_300_);
return v_res_305_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_change_elim___redArg(lean_object* v_t_306_, lean_object* v_change_307_){
_start:
{
lean_object* v___x_308_; 
v___x_308_ = lp_TensorEngine_TensorEngine_Soundness_Probe_ctorElim___redArg(v_t_306_, v_change_307_);
return v___x_308_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_change_elim(lean_object* v_k_309_, lean_object* v_motive_310_, lean_object* v_t_311_, lean_object* v_h_312_, lean_object* v_change_313_){
_start:
{
lean_object* v___x_314_; 
v___x_314_ = lp_TensorEngine_TensorEngine_Soundness_Probe_ctorElim___redArg(v_t_311_, v_change_313_);
return v___x_314_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_change_elim___boxed(lean_object* v_k_315_, lean_object* v_motive_316_, lean_object* v_t_317_, lean_object* v_h_318_, lean_object* v_change_319_){
_start:
{
lean_object* v_res_320_; 
v_res_320_ = lp_TensorEngine_TensorEngine_Soundness_Probe_change_elim(v_k_315_, v_motive_316_, v_t_317_, v_h_318_, v_change_319_);
lean_dec(v_k_315_);
return v_res_320_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_action_elim___redArg(lean_object* v_t_321_, lean_object* v_action_322_){
_start:
{
lean_object* v___x_323_; 
v___x_323_ = lp_TensorEngine_TensorEngine_Soundness_Probe_ctorElim___redArg(v_t_321_, v_action_322_);
return v___x_323_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_action_elim(lean_object* v_k_324_, lean_object* v_motive_325_, lean_object* v_t_326_, lean_object* v_h_327_, lean_object* v_action_328_){
_start:
{
lean_object* v___x_329_; 
v___x_329_ = lp_TensorEngine_TensorEngine_Soundness_Probe_ctorElim___redArg(v_t_326_, v_action_328_);
return v___x_329_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Probe_action_elim___boxed(lean_object* v_k_330_, lean_object* v_motive_331_, lean_object* v_t_332_, lean_object* v_h_333_, lean_object* v_action_334_){
_start:
{
lean_object* v_res_335_; 
v_res_335_ = lp_TensorEngine_TensorEngine_Soundness_Probe_action_elim(v_k_330_, v_motive_331_, v_t_332_, v_h_333_, v_action_334_);
lean_dec(v_k_330_);
return v_res_335_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_pre___lam__0(lean_object* v_00_u03b8W_336_, lean_object* v_i_337_, lean_object* v_a_338_){
_start:
{
lean_object* v___x_339_; lean_object* v___x_340_; lean_object* v___x_341_; 
v___x_339_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_339_, 0, v_i_337_);
lean_ctor_set(v___x_339_, 1, v_a_338_);
v___x_340_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_340_, 0, v___x_339_);
v___x_341_ = lean_apply_1(v_00_u03b8W_336_, v___x_340_);
return v___x_341_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_pre___lam__1(lean_object* v_n_342_, lean_object* v_00_u03b8W_343_, lean_object* v_i_344_, lean_object* v_j_345_){
_start:
{
lean_object* v___x_346_; lean_object* v___x_347_; lean_object* v___x_348_; lean_object* v___x_349_; lean_object* v___x_350_; 
v___x_346_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_346_, 0, v_i_344_);
lean_ctor_set(v___x_346_, 1, v_j_345_);
v___x_347_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_347_, 0, v_n_342_);
lean_ctor_set(v___x_347_, 1, v___x_346_);
v___x_348_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_348_, 0, v___x_347_);
v___x_349_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_349_, 0, v___x_348_);
v___x_350_ = lean_apply_1(v_00_u03b8W_343_, v___x_349_);
return v___x_350_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0_spec__0___lam__0(lean_object* v_w_351_, lean_object* v_x_352_, lean_object* v_j_353_){
_start:
{
lean_object* v___x_354_; lean_object* v___x_355_; lean_object* v___f_356_; 
lean_inc(v_j_353_);
v___x_354_ = lean_apply_1(v_w_351_, v_j_353_);
v___x_355_ = lean_apply_1(v_x_352_, v_j_353_);
v___f_356_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_356_, 0, v___x_354_);
lean_closure_set(v___f_356_, 1, v___x_355_);
return v___f_356_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0_spec__0_spec__1_spec__2(lean_object* v_f_357_, lean_object* v_x_358_, lean_object* v_x_359_){
_start:
{
if (lean_obj_tag(v_x_359_) == 0)
{
lean_dec(v_f_357_);
return v_x_358_;
}
else
{
lean_object* v_head_360_; lean_object* v_tail_361_; lean_object* v___x_362_; lean_object* v___f_363_; 
v_head_360_ = lean_ctor_get(v_x_359_, 0);
lean_inc(v_head_360_);
v_tail_361_ = lean_ctor_get(v_x_359_, 1);
lean_inc(v_tail_361_);
lean_dec_ref_known(v_x_359_, 2);
lean_inc(v_f_357_);
v___x_362_ = lean_apply_1(v_f_357_, v_head_360_);
v___f_363_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_363_, 0, v_x_358_);
lean_closure_set(v___f_363_, 1, v___x_362_);
v_x_358_ = v___f_363_;
v_x_359_ = v_tail_361_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0_spec__0_spec__1(lean_object* v_n_365_, lean_object* v_f_366_){
_start:
{
lean_object* v___x_367_; lean_object* v___x_368_; lean_object* v___x_369_; 
v___x_367_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_368_ = l_List_finRange(v_n_365_);
v___x_369_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0_spec__0_spec__1_spec__2(v_f_366_, v___x_367_, v___x_368_);
return v___x_369_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0_spec__0(lean_object* v_n_370_, lean_object* v_w_371_, lean_object* v_x_372_){
_start:
{
lean_object* v___f_373_; lean_object* v___x_374_; 
v___f_373_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0_spec__0___lam__0), 3, 2);
lean_closure_set(v___f_373_, 0, v_w_371_);
lean_closure_set(v___f_373_, 1, v_x_372_);
v___x_374_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0_spec__0_spec__1(v_n_370_, v___f_373_);
return v___x_374_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0___redArg(lean_object* v_n_375_, lean_object* v_factor_376_, lean_object* v_w_377_, lean_object* v_x_378_, lean_object* v_i_379_){
_start:
{
lean_object* v___x_380_; lean_object* v___x_381_; lean_object* v___f_382_; 
v___x_380_ = lean_apply_1(v_w_377_, v_i_379_);
v___x_381_ = lp_TensorEngine_TensorEngine_Ops_dot___at___00TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0_spec__0(v_n_375_, v___x_380_, v_x_378_);
v___f_382_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_382_, 0, v___x_381_);
lean_closure_set(v___f_382_, 1, v_factor_376_);
return v___f_382_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_pre___lam__2___boxed(lean_object* v_k_383_, lean_object* v_d_384_, lean_object* v_n_385_, lean_object* v_S_386_, lean_object* v_00_u03b8x_387_, lean_object* v_n_388_, lean_object* v_00_u03c6_389_, lean_object* v___y_390_){
_start:
{
lean_object* v_res_391_; 
v_res_391_ = lp_TensorEngine_TensorEngine_Soundness_Setup_pre___lam__2(v_k_383_, v_d_384_, v_n_385_, v_S_386_, v_00_u03b8x_387_, v_n_388_, v_00_u03c6_389_, v___y_390_);
lean_dec(v_n_388_);
return v_res_391_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_pre(lean_object* v_k_392_, lean_object* v_d_393_, lean_object* v_n_394_, lean_object* v_S_395_, lean_object* v_00_u03b8W_396_, lean_object* v_00_u03b8x_397_, lean_object* v_x_398_, lean_object* v_a_399_){
_start:
{
lean_object* v_zero_400_; uint8_t v_isZero_401_; 
v_zero_400_ = lean_unsigned_to_nat(0u);
v_isZero_401_ = lean_nat_dec_eq(v_x_398_, v_zero_400_);
if (v_isZero_401_ == 1)
{
lean_object* v_x_402_; lean_object* v___f_403_; lean_object* v___x_404_; lean_object* v___x_405_; 
lean_dec(v_00_u03b8x_397_);
lean_dec(v_n_394_);
lean_dec(v_k_392_);
v_x_402_ = lean_ctor_get(v_S_395_, 0);
lean_inc(v_x_402_);
lean_dec_ref(v_S_395_);
v___f_403_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_Setup_pre___lam__0), 3, 1);
lean_closure_set(v___f_403_, 0, v_00_u03b8W_396_);
v___x_404_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_405_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0___redArg(v_d_393_, v___x_404_, v___f_403_, v_x_402_, v_a_399_);
return v___x_405_;
}
else
{
lean_object* v_one_406_; lean_object* v_n_407_; lean_object* v___x_408_; uint8_t v___x_409_; 
v_one_406_ = lean_unsigned_to_nat(1u);
v_n_407_ = lean_nat_sub(v_x_398_, v_one_406_);
v___x_408_ = lean_nat_sub(v_k_392_, v_one_406_);
v___x_409_ = lean_nat_dec_lt(v_n_407_, v___x_408_);
lean_dec(v___x_408_);
if (v___x_409_ == 0)
{
lean_object* v___x_410_; 
lean_dec(v_n_407_);
lean_dec(v_a_399_);
lean_dec(v_00_u03b8x_397_);
lean_dec(v_00_u03b8W_396_);
lean_dec_ref(v_S_395_);
lean_dec(v_n_394_);
lean_dec(v_d_393_);
lean_dec(v_k_392_);
v___x_410_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_410_;
}
else
{
lean_object* v_00_u03c6_411_; lean_object* v___f_412_; lean_object* v___x_413_; lean_object* v___f_414_; lean_object* v___x_415_; 
v_00_u03c6_411_ = lean_ctor_get(v_S_395_, 1);
lean_inc(v_00_u03c6_411_);
lean_inc(v_n_407_);
v___f_412_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_Setup_pre___lam__1), 4, 2);
lean_closure_set(v___f_412_, 0, v_n_407_);
lean_closure_set(v___f_412_, 1, v_00_u03b8W_396_);
v___x_413_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_inc(v_n_394_);
v___f_414_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_Setup_pre___lam__2___boxed), 8, 7);
lean_closure_set(v___f_414_, 0, v_k_392_);
lean_closure_set(v___f_414_, 1, v_d_393_);
lean_closure_set(v___f_414_, 2, v_n_394_);
lean_closure_set(v___f_414_, 3, v_S_395_);
lean_closure_set(v___f_414_, 4, v_00_u03b8x_397_);
lean_closure_set(v___f_414_, 5, v_n_407_);
lean_closure_set(v___f_414_, 6, v_00_u03c6_411_);
v___x_415_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0___redArg(v_n_394_, v___x_413_, v___f_412_, v___f_414_, v_a_399_);
return v___x_415_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_pre___lam__2(lean_object* v_k_416_, lean_object* v_d_417_, lean_object* v_n_418_, lean_object* v_S_419_, lean_object* v_00_u03b8x_420_, lean_object* v_n_421_, lean_object* v_00_u03c6_422_, lean_object* v___y_423_){
_start:
{
lean_object* v___x_424_; lean_object* v___x_425_; 
lean_inc(v_00_u03b8x_420_);
v___x_424_ = lp_TensorEngine_TensorEngine_Soundness_Setup_pre(v_k_416_, v_d_417_, v_n_418_, v_S_419_, v_00_u03b8x_420_, v_00_u03b8x_420_, v_n_421_, v___y_423_);
v___x_425_ = lean_apply_1(v_00_u03c6_422_, v___x_424_);
return v___x_425_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_pre___boxed(lean_object* v_k_426_, lean_object* v_d_427_, lean_object* v_n_428_, lean_object* v_S_429_, lean_object* v_00_u03b8W_430_, lean_object* v_00_u03b8x_431_, lean_object* v_x_432_, lean_object* v_a_433_){
_start:
{
lean_object* v_res_434_; 
v_res_434_ = lp_TensorEngine_TensorEngine_Soundness_Setup_pre(v_k_426_, v_d_427_, v_n_428_, v_S_429_, v_00_u03b8W_430_, v_00_u03b8x_431_, v_x_432_, v_a_433_);
lean_dec(v_x_432_);
return v_res_434_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0(lean_object* v_m_435_, lean_object* v_n_436_, lean_object* v_factor_437_, lean_object* v_w_438_, lean_object* v_x_439_, lean_object* v_i_440_){
_start:
{
lean_object* v___x_441_; 
v___x_441_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0___redArg(v_n_436_, v_factor_437_, v_w_438_, v_x_439_, v_i_440_);
return v___x_441_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0___boxed(lean_object* v_m_442_, lean_object* v_n_443_, lean_object* v_factor_444_, lean_object* v_w_445_, lean_object* v_x_446_, lean_object* v_i_447_){
_start:
{
lean_object* v_res_448_; 
v_res_448_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0(v_m_442_, v_n_443_, v_factor_444_, v_w_445_, v_x_446_, v_i_447_);
lean_dec(v_m_442_);
return v_res_448_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_out___lam__0(lean_object* v_00_u03b8W_449_, lean_object* v_x_450_, lean_object* v_j_451_){
_start:
{
lean_object* v___x_452_; lean_object* v___x_453_; lean_object* v___x_454_; 
v___x_452_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_452_, 0, v_j_451_);
v___x_453_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_453_, 0, v___x_452_);
v___x_454_ = lean_apply_1(v_00_u03b8W_449_, v___x_453_);
return v___x_454_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_out___lam__0___boxed(lean_object* v_00_u03b8W_455_, lean_object* v_x_456_, lean_object* v_j_457_){
_start:
{
lean_object* v_res_458_; 
v_res_458_ = lp_TensorEngine_TensorEngine_Soundness_Setup_out___lam__0(v_00_u03b8W_455_, v_x_456_, v_j_457_);
lean_dec(v_x_456_);
return v_res_458_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_out___lam__1(lean_object* v_k_459_, lean_object* v_d_460_, lean_object* v_n_461_, lean_object* v_S_462_, lean_object* v_00_u03b8x_463_, lean_object* v___x_464_, lean_object* v_00_u03c6_465_, lean_object* v___y_466_){
_start:
{
lean_object* v___x_467_; lean_object* v___x_468_; 
lean_inc(v_00_u03b8x_463_);
v___x_467_ = lp_TensorEngine_TensorEngine_Soundness_Setup_pre(v_k_459_, v_d_460_, v_n_461_, v_S_462_, v_00_u03b8x_463_, v_00_u03b8x_463_, v___x_464_, v___y_466_);
v___x_468_ = lean_apply_1(v_00_u03c6_465_, v___x_467_);
return v___x_468_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_out___lam__1___boxed(lean_object* v_k_469_, lean_object* v_d_470_, lean_object* v_n_471_, lean_object* v_S_472_, lean_object* v_00_u03b8x_473_, lean_object* v___x_474_, lean_object* v_00_u03c6_475_, lean_object* v___y_476_){
_start:
{
lean_object* v_res_477_; 
v_res_477_ = lp_TensorEngine_TensorEngine_Soundness_Setup_out___lam__1(v_k_469_, v_d_470_, v_n_471_, v_S_472_, v_00_u03b8x_473_, v___x_474_, v_00_u03c6_475_, v___y_476_);
lean_dec(v___x_474_);
return v_res_477_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_out(lean_object* v_k_478_, lean_object* v_d_479_, lean_object* v_n_480_, lean_object* v_S_481_, lean_object* v_00_u03b8W_482_, lean_object* v_00_u03b8x_483_, lean_object* v_a_484_){
_start:
{
lean_object* v_00_u03c6_485_; lean_object* v___f_486_; lean_object* v___x_487_; lean_object* v___x_488_; lean_object* v___x_489_; lean_object* v___f_490_; lean_object* v___x_491_; 
v_00_u03c6_485_ = lean_ctor_get(v_S_481_, 1);
lean_inc(v_00_u03c6_485_);
v___f_486_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_Setup_out___lam__0___boxed), 3, 1);
lean_closure_set(v___f_486_, 0, v_00_u03b8W_482_);
v___x_487_ = lean_unsigned_to_nat(1u);
v___x_488_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_489_ = lean_nat_sub(v_k_478_, v___x_487_);
lean_inc(v_n_480_);
v___f_490_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_Setup_out___lam__1___boxed), 8, 7);
lean_closure_set(v___f_490_, 0, v_k_478_);
lean_closure_set(v___f_490_, 1, v_d_479_);
lean_closure_set(v___f_490_, 2, v_n_480_);
lean_closure_set(v___f_490_, 3, v_S_481_);
lean_closure_set(v___f_490_, 4, v_00_u03b8x_483_);
lean_closure_set(v___f_490_, 5, v___x_489_);
lean_closure_set(v___f_490_, 6, v_00_u03c6_485_);
v___x_491_ = lp_TensorEngine_TensorEngine_Ops_linear___at___00TensorEngine_Soundness_Setup_pre_spec__0___redArg(v_n_480_, v___x_488_, v___f_486_, v___f_490_, v_a_484_);
return v___x_491_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_Setup_value(lean_object* v_k_492_, lean_object* v_d_493_, lean_object* v_n_494_, lean_object* v_S_495_, lean_object* v_00_u03b8_496_, lean_object* v_x_497_, lean_object* v_a_498_){
_start:
{
switch(lean_obj_tag(v_x_497_))
{
case 0:
{
lean_object* v_m_499_; lean_object* v___x_501_; uint8_t v_isShared_502_; uint8_t v_isSharedCheck_508_; 
v_m_499_ = lean_ctor_get(v_x_497_, 0);
v_isSharedCheck_508_ = !lean_is_exclusive(v_x_497_);
if (v_isSharedCheck_508_ == 0)
{
v___x_501_ = v_x_497_;
v_isShared_502_ = v_isSharedCheck_508_;
goto v_resetjp_500_;
}
else
{
lean_inc(v_m_499_);
lean_dec(v_x_497_);
v___x_501_ = lean_box(0);
v_isShared_502_ = v_isSharedCheck_508_;
goto v_resetjp_500_;
}
v_resetjp_500_:
{
lean_object* v___x_504_; 
lean_inc(v_m_499_);
if (v_isShared_502_ == 0)
{
v___x_504_ = v___x_501_;
goto v_reusejp_503_;
}
else
{
lean_object* v_reuseFailAlloc_507_; 
v_reuseFailAlloc_507_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_507_, 0, v_m_499_);
v___x_504_ = v_reuseFailAlloc_507_;
goto v_reusejp_503_;
}
v_reusejp_503_:
{
lean_object* v___x_505_; lean_object* v___x_506_; 
v___x_505_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_dim___redArg(v_n_494_, v___x_504_);
lean_dec_ref(v___x_504_);
lean_dec(v_n_494_);
lean_inc(v_00_u03b8_496_);
v___x_506_ = lp_TensorEngine_TensorEngine_Soundness_Setup_pre(v_k_492_, v_d_493_, v___x_505_, v_S_495_, v_00_u03b8_496_, v_00_u03b8_496_, v_m_499_, v_a_498_);
lean_dec(v_m_499_);
return v___x_506_;
}
}
}
case 1:
{
lean_object* v_m_509_; lean_object* v___x_511_; uint8_t v_isShared_512_; uint8_t v_isSharedCheck_520_; 
v_m_509_ = lean_ctor_get(v_x_497_, 0);
v_isSharedCheck_520_ = !lean_is_exclusive(v_x_497_);
if (v_isSharedCheck_520_ == 0)
{
v___x_511_ = v_x_497_;
v_isShared_512_ = v_isSharedCheck_520_;
goto v_resetjp_510_;
}
else
{
lean_inc(v_m_509_);
lean_dec(v_x_497_);
v___x_511_ = lean_box(0);
v_isShared_512_ = v_isSharedCheck_520_;
goto v_resetjp_510_;
}
v_resetjp_510_:
{
lean_object* v_00_u03c6_513_; lean_object* v___x_515_; 
v_00_u03c6_513_ = lean_ctor_get(v_S_495_, 1);
lean_inc(v_00_u03c6_513_);
lean_inc(v_m_509_);
if (v_isShared_512_ == 0)
{
v___x_515_ = v___x_511_;
goto v_reusejp_514_;
}
else
{
lean_object* v_reuseFailAlloc_519_; 
v_reuseFailAlloc_519_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_519_, 0, v_m_509_);
v___x_515_ = v_reuseFailAlloc_519_;
goto v_reusejp_514_;
}
v_reusejp_514_:
{
lean_object* v___x_516_; lean_object* v___x_517_; lean_object* v___x_518_; 
v___x_516_ = lp_TensorEngine_TensorEngine_Soundness_Tensor_dim___redArg(v_n_494_, v___x_515_);
lean_dec_ref(v___x_515_);
lean_dec(v_n_494_);
lean_inc(v_00_u03b8_496_);
v___x_517_ = lp_TensorEngine_TensorEngine_Soundness_Setup_pre(v_k_492_, v_d_493_, v___x_516_, v_S_495_, v_00_u03b8_496_, v_00_u03b8_496_, v_m_509_, v_a_498_);
lean_dec(v_m_509_);
v___x_518_ = lean_apply_1(v_00_u03c6_513_, v___x_517_);
return v___x_518_;
}
}
}
default: 
{
lean_object* v___x_521_; 
lean_inc(v_00_u03b8_496_);
v___x_521_ = lp_TensorEngine_TensorEngine_Soundness_Setup_out(v_k_492_, v_d_493_, v_n_494_, v_S_495_, v_00_u03b8_496_, v_00_u03b8_496_, v_a_498_);
return v___x_521_;
}
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Calculus_Deriv_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Gauss(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Tight(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_Defs(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_Calculus_Deriv_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Gauss(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Tight(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
