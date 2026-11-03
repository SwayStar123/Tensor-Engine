// Lean compiler output
// Module: TensorEngine.Proofs.TrainedAttention.Witness
// Imports: public import Init public meta import Init public import Mathlib.Tactic.NormNum.RealSqrt public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.TrainedAttention.Claims3 public import TensorEngine.Proofs.TrainedAttention.Final public import TensorEngine.Proofs.TrainedAttention.NaturalBasic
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4_spec__5(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_A___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "width"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_A___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_A___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_A___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_A___closed__0_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_A___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_A___closed__1_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_A = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_A___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_r(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_r___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedAttention_Witness_0__TensorEngine_Rules_Exp_get_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedAttention_Witness_0__TensorEngine_Rules_Exp_get_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_V(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_V___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_H(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_H___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_T(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_T___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_instMeasurableSpaceOm(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_instMeasurableSpaceOm___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___lam__1___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___lam__1___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1_spec__3___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1_spec__3___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1_spec__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___lam__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___lam__1___boxed(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___lam__1___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_r(lean_object* v_x_6_){
_start:
{
lean_object* v___x_7_; 
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_r___boxed(lean_object* v_x_8_){
_start:
{
lean_object* v_res_9_; 
v_res_9_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_r(v_x_8_);
lean_dec_ref(v_x_8_);
return v_res_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedAttention_Witness_0__TensorEngine_Rules_Exp_get_match__1_splitter___redArg(lean_object* v_x_10_, lean_object* v_h__1_11_, lean_object* v_h__2_12_){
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedAttention_Witness_0__TensorEngine_Rules_Exp_get_match__1_splitter(lean_object* v_motive_17_, lean_object* v_x_18_, lean_object* v_h__1_19_, lean_object* v_h__2_20_){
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_V(lean_object* v_x_25_){
_start:
{
lean_object* v___x_26_; 
v___x_26_ = lean_unsigned_to_nat(1u);
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_V___boxed(lean_object* v_x_27_){
_start:
{
lean_object* v_res_28_; 
v_res_28_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_V(v_x_27_);
lean_dec(v_x_27_);
return v_res_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_H(lean_object* v_x_29_){
_start:
{
lean_object* v___x_30_; 
v___x_30_ = lean_unsigned_to_nat(1u);
return v___x_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_H___boxed(lean_object* v_x_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_H(v_x_31_);
lean_dec(v_x_31_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_T(lean_object* v_x_33_){
_start:
{
lean_object* v___x_34_; 
v___x_34_ = lean_unsigned_to_nat(2u);
return v___x_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_T___boxed(lean_object* v_x_35_){
_start:
{
lean_object* v_res_36_; 
v_res_36_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_T(v_x_35_);
lean_dec(v_x_35_);
return v_res_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_instMeasurableSpaceOm(lean_object* v_N_37_){
_start:
{
lean_object* v___x_38_; 
v___x_38_ = lean_box(0);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_instMeasurableSpaceOm___boxed(lean_object* v_N_39_){
_start:
{
lean_object* v_res_40_; 
v_res_40_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_instMeasurableSpaceOm(v_N_39_);
lean_dec(v_N_39_);
return v_res_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___lam__0(lean_object* v_x_41_, lean_object* v_x_42_){
_start:
{
lean_object* v___x_43_; 
v___x_43_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___lam__0___boxed(lean_object* v_x_44_, lean_object* v_x_45_){
_start:
{
lean_object* v_res_46_; 
v_res_46_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___lam__0(v_x_44_, v_x_45_);
lean_dec(v_x_45_);
lean_dec(v_x_44_);
return v_res_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1___lam__0(lean_object* v___x_47_, lean_object* v_x_48_){
_start:
{
lean_inc_ref(v___x_47_);
return v___x_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1___lam__0___boxed(lean_object* v___x_49_, lean_object* v_x_50_){
_start:
{
lean_object* v_res_51_; 
v_res_51_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1___lam__0(v___x_49_, v_x_50_);
lean_dec(v_x_50_);
lean_dec_ref(v___x_49_);
return v_res_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1(lean_object* v_a_52_){
_start:
{
lean_object* v___x_53_; lean_object* v___f_54_; 
v___x_53_ = lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4_spec__5(v_a_52_);
v___f_54_ = lean_alloc_closure((void*)(lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1___lam__0___boxed), 2, 1);
lean_closure_set(v___f_54_, 0, v___x_53_);
return v___f_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0(lean_object* v_a_55_){
_start:
{
lean_object* v___x_56_; 
v___x_56_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1(v_a_55_);
return v___x_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0(lean_object* v_a_57_){
_start:
{
lean_object* v___x_58_; 
v___x_58_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1(v_a_57_);
return v___x_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___lam__1(lean_object* v___x_59_, lean_object* v_x_60_){
_start:
{
lean_object* v___x_61_; 
v___x_61_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1(v___x_59_);
return v___x_61_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___lam__1___boxed(lean_object* v___x_62_, lean_object* v_x_63_){
_start:
{
lean_object* v_res_64_; 
v_res_64_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___lam__1(v___x_62_, v_x_63_);
lean_dec(v_x_63_);
return v_res_64_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched(lean_object* v_a_71_, lean_object* v_g_72_, lean_object* v_ha_73_, lean_object* v_hg_74_){
_start:
{
lean_object* v___x_75_; 
v___x_75_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___closed__2));
return v___x_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched___boxed(lean_object* v_a_76_, lean_object* v_g_77_, lean_object* v_ha_78_, lean_object* v_hg_79_){
_start:
{
lean_object* v_res_80_; 
v_res_80_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_embSched(v_a_76_, v_g_77_, v_ha_78_, v_hg_79_);
lean_dec(v_g_77_);
lean_dec(v_a_76_);
return v_res_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1_spec__3___redArg___lam__0(lean_object* v_x_81_, lean_object* v_x_82_){
_start:
{
lean_inc_ref(v_x_81_);
return v_x_81_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed(lean_object* v_x_83_, lean_object* v_x_84_){
_start:
{
lean_object* v_res_85_; 
v_res_85_ = lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1_spec__3___redArg___lam__0(v_x_83_, v_x_84_);
lean_dec(v_x_84_);
lean_dec_ref(v_x_83_);
return v_res_85_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1_spec__3___redArg(lean_object* v_x_86_){
_start:
{
lean_object* v___f_87_; 
v___f_87_ = lean_alloc_closure((void*)(lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_87_, 0, v_x_86_);
return v___f_87_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1_spec__3(lean_object* v_inst_88_, lean_object* v_inst_89_, lean_object* v_x_90_){
_start:
{
lean_object* v___f_91_; 
v___f_91_ = lean_alloc_closure((void*)(lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_Rules_TrainedAttn_Witness_embSched_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_91_, 0, v_x_90_);
return v___f_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___lam__0(lean_object* v_x_92_, lean_object* v_x_93_){
_start:
{
lean_object* v___x_94_; 
v___x_94_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_94_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___lam__0___boxed(lean_object* v_x_95_, lean_object* v_x_96_){
_start:
{
lean_object* v_res_97_; 
v_res_97_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___lam__0(v_x_95_, v_x_96_);
lean_dec(v_x_96_);
lean_dec(v_x_95_);
return v_res_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___lam__1(lean_object* v_x_98_){
_start:
{
lean_object* v___x_99_; 
v___x_99_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_99_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___lam__1___boxed(lean_object* v_x_100_){
_start:
{
lean_object* v_res_101_; 
v_res_101_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___lam__1(v_x_100_);
lean_dec(v_x_100_);
return v_res_101_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched(lean_object* v_a_107_, lean_object* v_g_108_, lean_object* v_ha_109_, lean_object* v_hg_110_){
_start:
{
lean_object* v___x_111_; 
v___x_111_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___closed__2));
return v___x_111_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched___boxed(lean_object* v_a_112_, lean_object* v_g_113_, lean_object* v_ha_114_, lean_object* v_hg_115_){
_start:
{
lean_object* v_res_116_; 
v_res_116_ = lp_TensorEngine_TensorEngine_Rules_TrainedAttn_Witness_zeroSched(v_a_112_, v_g_113_, v_ha_114_, v_hg_115_);
lean_dec(v_g_113_);
lean_dec(v_a_112_);
return v_res_116_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Tactic_NormNum_RealSqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_Claims3(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_Final(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_NaturalBasic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_Witness(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Tactic_NormNum_RealSqrt(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_Claims3(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_Final(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_NaturalBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
