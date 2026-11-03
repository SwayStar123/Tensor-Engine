// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.WitnessDropout
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import Mathlib.Probability.ProbabilityMassFunction.Integrals public import TensorEngine.Proofs.RuleCheck.LinkDropout public import TensorEngine.Rules.Model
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
lean_object* lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dA___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "width"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dA___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dA___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dA___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dA___closed__0_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dA___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dA___closed__1_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dA = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dA___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dr(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dr___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dw(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessDropout_0__TensorEngine_Rules_Exp_get_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessDropout_0__TensorEngine_Rules_Exp_get_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_ind(uint8_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_ind___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dmask___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dmask(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dmask___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dinput(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dinput___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "dropout"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "coordinate"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*37 + 16, .m_other = 37, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__2_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(0, 0, 0, 0, 0, 0, 0, 0),LEAN_SCALAR_PTR_LITERAL(0, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__3_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "aligned"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "training"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "1"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*12 + 0, .m_other = 12, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__0_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "noise"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__12;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dr(lean_object* v_x_6_){
_start:
{
lean_object* v___x_7_; 
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dr___boxed(lean_object* v_x_8_){
_start:
{
lean_object* v_res_9_; 
v_res_9_ = lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dr(v_x_8_);
lean_dec_ref(v_x_8_);
return v_res_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dw(lean_object* v_q_10_){
_start:
{
lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; lean_object* v___x_14_; 
v___x_11_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dA___closed__0));
v___x_12_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_12_, 0, v___x_11_);
lean_ctor_set(v___x_12_, 1, v_q_10_);
v___x_13_ = lean_box(0);
v___x_14_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_14_, 0, v___x_12_);
lean_ctor_set(v___x_14_, 1, v___x_13_);
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessDropout_0__TensorEngine_Rules_Exp_get_match__1_splitter___redArg(lean_object* v_x_15_, lean_object* v_h__1_16_, lean_object* v_h__2_17_){
_start:
{
if (lean_obj_tag(v_x_15_) == 0)
{
lean_object* v___x_18_; lean_object* v___x_19_; 
lean_dec(v_h__1_16_);
v___x_18_ = lean_box(0);
v___x_19_ = lean_apply_1(v_h__2_17_, v___x_18_);
return v___x_19_;
}
else
{
lean_object* v_val_20_; lean_object* v___x_21_; 
lean_dec(v_h__2_17_);
v_val_20_ = lean_ctor_get(v_x_15_, 0);
lean_inc(v_val_20_);
lean_dec_ref_known(v_x_15_, 1);
v___x_21_ = lean_apply_1(v_h__1_16_, v_val_20_);
return v___x_21_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_WitnessDropout_0__TensorEngine_Rules_Exp_get_match__1_splitter(lean_object* v_motive_22_, lean_object* v_x_23_, lean_object* v_h__1_24_, lean_object* v_h__2_25_){
_start:
{
if (lean_obj_tag(v_x_23_) == 0)
{
lean_object* v___x_26_; lean_object* v___x_27_; 
lean_dec(v_h__1_24_);
v___x_26_ = lean_box(0);
v___x_27_ = lean_apply_1(v_h__2_25_, v___x_26_);
return v___x_27_;
}
else
{
lean_object* v_val_28_; lean_object* v___x_29_; 
lean_dec(v_h__2_25_);
v_val_28_ = lean_ctor_get(v_x_23_, 0);
lean_inc(v_val_28_);
lean_dec_ref_known(v_x_23_, 1);
v___x_29_ = lean_apply_1(v_h__1_24_, v_val_28_);
return v___x_29_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_ind(uint8_t v_b_30_){
_start:
{
if (v_b_30_ == 0)
{
lean_object* v___x_31_; 
v___x_31_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_31_;
}
else
{
lean_object* v___x_32_; 
v___x_32_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_32_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_ind___boxed(lean_object* v_b_33_){
_start:
{
uint8_t v_b_boxed_34_; lean_object* v_res_35_; 
v_b_boxed_34_ = lean_unbox(v_b_33_);
v_res_35_ = lp_TensorEngine_TensorEngine_Rules_DropoutWitness_ind(v_b_boxed_34_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dmask___redArg(lean_object* v_j_36_, lean_object* v_00_u03c9_37_){
_start:
{
lean_object* v___x_38_; uint8_t v___x_39_; lean_object* v___x_40_; 
v___x_38_ = lean_apply_1(v_00_u03c9_37_, v_j_36_);
v___x_39_ = lean_unbox(v___x_38_);
v___x_40_ = lp_TensorEngine_TensorEngine_Rules_DropoutWitness_ind(v___x_39_);
return v___x_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dmask(lean_object* v_N_41_, lean_object* v_j_42_, lean_object* v_00_u03c9_43_){
_start:
{
lean_object* v___x_44_; 
v___x_44_ = lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dmask___redArg(v_j_42_, v_00_u03c9_43_);
return v___x_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dmask___boxed(lean_object* v_N_45_, lean_object* v_j_46_, lean_object* v_00_u03c9_47_){
_start:
{
lean_object* v_res_48_; 
v_res_48_ = lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dmask(v_N_45_, v_j_46_, v_00_u03c9_47_);
lean_dec(v_N_45_);
return v_res_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dinput(lean_object* v_N_49_, lean_object* v_j_50_, lean_object* v_00_u03c9_51_){
_start:
{
lean_object* v___x_52_; 
v___x_52_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_52_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dinput___boxed(lean_object* v_N_53_, lean_object* v_j_54_, lean_object* v_00_u03c9_55_){
_start:
{
lean_object* v_res_56_; 
v_res_56_ = lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dinput(v_N_53_, v_j_54_, v_00_u03c9_55_);
lean_dec_ref(v_00_u03c9_55_);
lean_dec(v_j_54_);
lean_dec(v_N_53_);
return v_res_56_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__7(void){
_start:
{
lean_object* v___x_85_; lean_object* v___x_86_; 
v___x_85_ = lean_unsigned_to_nat(1u);
v___x_86_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_85_);
return v___x_86_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__8(void){
_start:
{
lean_object* v___x_87_; lean_object* v___x_88_; 
v___x_87_ = lean_unsigned_to_nat(2u);
v___x_88_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_87_);
return v___x_88_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__9(void){
_start:
{
lean_object* v___x_89_; lean_object* v___x_90_; lean_object* v___x_91_; 
v___x_89_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__8, &lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__8);
v___x_90_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__7, &lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__7);
v___x_91_ = l_Rat_div(v___x_90_, v___x_89_);
return v___x_91_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__10(void){
_start:
{
lean_object* v___x_92_; lean_object* v___x_93_; 
v___x_92_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__9, &lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__9);
v___x_93_ = lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dw(v___x_92_);
return v___x_93_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__11(void){
_start:
{
lean_object* v___x_94_; lean_object* v___x_95_; 
v___x_94_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__10, &lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__10);
v___x_95_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_95_, 0, v___x_94_);
return v___x_95_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__12(void){
_start:
{
lean_object* v___x_96_; lean_object* v___x_97_; lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; 
v___x_96_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dOp___closed__1));
v___x_97_ = lean_box(0);
v___x_98_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__11, &lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__11);
v___x_99_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__6));
v___x_100_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__5));
v___x_101_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_101_, 0, v___x_100_);
lean_ctor_set(v___x_101_, 1, v___x_99_);
lean_ctor_set(v___x_101_, 2, v___x_98_);
lean_ctor_set(v___x_101_, 3, v___x_97_);
lean_ctor_set(v___x_101_, 4, v___x_96_);
lean_ctor_set(v___x_101_, 5, v___x_97_);
return v___x_101_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx(void){
_start:
{
lean_object* v___x_102_; 
v___x_102_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__12, &lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx___closed__12);
return v___x_102_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_ProbabilityMassFunction_Integrals(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkDropout(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Model(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_WitnessDropout(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_ProbabilityMassFunction_Integrals(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LinkDropout(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Model(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx = _init_lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_DropoutWitness_dCtx);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
