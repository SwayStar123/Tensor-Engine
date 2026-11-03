// Lean compiler output
// Module: TensorEngine.Proofs.TrainedRules.SplitNode
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Independence.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.RuleCheck.ConcreteRule public import TensorEngine.Proofs.TrainedRules.Mlp2 public import TensorEngine.Proofs.TrainedRules.SplitModelClaims public import TensorEngine.Proofs.TrainedRules.WitnessSpace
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
lean_object* lp_mathlib_Nat_cast___at___00ProbabilityTheory_defaultRatCDF_spec__0(lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* l_Rat_neg(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_wd___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "width"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_wd___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_wd___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_wd(lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_A___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_wd___closed__0_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_A___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_A___closed__0_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_A = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_A___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_r(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_r___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_SplitNode_0__TensorEngine_Rules_Exp_get_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_SplitNode_0__TensorEngine_Rules_Exp_get_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_mm(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_mm___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Zc___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Zc(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Zc___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Xc___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Xc(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Xc___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ec___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ec(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ec___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Bz(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Bz___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ee___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ee(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ee___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "linear"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "-"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "W_side"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__3_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__5;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__7;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "coordinate"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__9_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__10;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "sign"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__2_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__9;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__10_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__11;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "aligned"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__12_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "training"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "1"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__14_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__15;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_ctx___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "shared"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_ctx___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_ctx___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_ctx___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_ctx___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_ctx;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_wd(lean_object* v_q_2_){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_3_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_wd___closed__0));
v___x_4_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_4_, 0, v___x_3_);
lean_ctor_set(v___x_4_, 1, v_q_2_);
v___x_5_ = lean_box(0);
v___x_6_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_6_, 0, v___x_4_);
lean_ctor_set(v___x_6_, 1, v___x_5_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_r(lean_object* v_x_11_){
_start:
{
lean_object* v___x_12_; 
v___x_12_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_r___boxed(lean_object* v_x_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_r(v_x_13_);
lean_dec_ref(v_x_13_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_SplitNode_0__TensorEngine_Rules_Exp_get_match__1_splitter___redArg(lean_object* v_x_15_, lean_object* v_h__1_16_, lean_object* v_h__2_17_){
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainedRules_SplitNode_0__TensorEngine_Rules_Exp_get_match__1_splitter(lean_object* v_motive_22_, lean_object* v_x_23_, lean_object* v_h__1_24_, lean_object* v_h__2_25_){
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_mm(lean_object* v_x_30_){
_start:
{
lean_object* v___x_31_; 
v___x_31_ = lean_unsigned_to_nat(1u);
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_mm___boxed(lean_object* v_x_32_){
_start:
{
lean_object* v_res_33_; 
v_res_33_ = lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_mm(v_x_32_);
lean_dec(v_x_32_);
return v_res_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Zc___redArg(lean_object* v_j_34_, lean_object* v_00_u03c9_35_){
_start:
{
lean_object* v___x_36_; lean_object* v___x_37_; 
v___x_36_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_36_, 0, v_j_34_);
v___x_37_ = lean_apply_1(v_00_u03c9_35_, v___x_36_);
return v___x_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Zc(lean_object* v_N_38_, lean_object* v_x_39_, lean_object* v_j_40_, lean_object* v_00_u03c9_41_){
_start:
{
lean_object* v___x_42_; 
v___x_42_ = lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Zc___redArg(v_j_40_, v_00_u03c9_41_);
return v___x_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Zc___boxed(lean_object* v_N_43_, lean_object* v_x_44_, lean_object* v_j_45_, lean_object* v_00_u03c9_46_){
_start:
{
lean_object* v_res_47_; 
v_res_47_ = lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Zc(v_N_43_, v_x_44_, v_j_45_, v_00_u03c9_46_);
lean_dec(v_x_44_);
lean_dec(v_N_43_);
return v_res_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Xc___redArg(lean_object* v_00_u03c9_48_, lean_object* v_j_49_){
_start:
{
lean_object* v___x_50_; lean_object* v___x_51_; lean_object* v___x_52_; 
v___x_50_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_50_, 0, v_j_49_);
v___x_51_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_51_, 0, v___x_50_);
v___x_52_ = lean_apply_1(v_00_u03c9_48_, v___x_51_);
return v___x_52_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Xc(lean_object* v_N_53_, lean_object* v_00_u03c9_54_, lean_object* v_j_55_){
_start:
{
lean_object* v___x_56_; 
v___x_56_ = lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Xc___redArg(v_00_u03c9_54_, v_j_55_);
return v___x_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Xc___boxed(lean_object* v_N_57_, lean_object* v_00_u03c9_58_, lean_object* v_j_59_){
_start:
{
lean_object* v_res_60_; 
v_res_60_ = lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Xc(v_N_57_, v_00_u03c9_58_, v_j_59_);
lean_dec(v_N_57_);
return v_res_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ec___redArg(lean_object* v_00_u03c9_61_, lean_object* v_j_62_){
_start:
{
lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___x_65_; 
v___x_63_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_63_, 0, v_j_62_);
v___x_64_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_64_, 0, v___x_63_);
v___x_65_ = lean_apply_1(v_00_u03c9_61_, v___x_64_);
return v___x_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ec(lean_object* v_N_66_, lean_object* v_00_u03c9_67_, lean_object* v_j_68_){
_start:
{
lean_object* v___x_69_; 
v___x_69_ = lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ec___redArg(v_00_u03c9_67_, v_j_68_);
return v___x_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ec___boxed(lean_object* v_N_70_, lean_object* v_00_u03c9_71_, lean_object* v_j_72_){
_start:
{
lean_object* v_res_73_; 
v_res_73_ = lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ec(v_N_70_, v_00_u03c9_71_, v_j_72_);
lean_dec(v_N_70_);
return v_res_73_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Bz(lean_object* v_x_74_, lean_object* v_x_75_, lean_object* v_x_76_, lean_object* v_x_77_){
_start:
{
lean_object* v___x_78_; 
v___x_78_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_78_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Bz___boxed(lean_object* v_x_79_, lean_object* v_x_80_, lean_object* v_x_81_, lean_object* v_x_82_){
_start:
{
lean_object* v_res_83_; 
v_res_83_ = lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Bz(v_x_79_, v_x_80_, v_x_81_, v_x_82_);
lean_dec(v_x_82_);
lean_dec(v_x_81_);
lean_dec(v_x_80_);
lean_dec(v_x_79_);
return v_res_83_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ee___redArg(lean_object* v_00_u03c9_84_, lean_object* v_j_85_){
_start:
{
lean_object* v___x_86_; 
v___x_86_ = lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ec___redArg(v_00_u03c9_84_, v_j_85_);
return v___x_86_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ee(lean_object* v_x_87_, lean_object* v_N_88_, lean_object* v_00_u03c9_89_, lean_object* v_j_90_){
_start:
{
lean_object* v___x_91_; 
v___x_91_ = lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ec___redArg(v_00_u03c9_89_, v_j_90_);
return v___x_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ee___boxed(lean_object* v_x_92_, lean_object* v_N_93_, lean_object* v_00_u03c9_94_, lean_object* v_j_95_){
_start:
{
lean_object* v_res_96_; 
v_res_96_ = lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_Ee(v_x_92_, v_N_93_, v_00_u03c9_94_, v_j_95_);
lean_dec(v_N_93_);
lean_dec(v_x_92_);
return v_res_96_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__4(void){
_start:
{
lean_object* v___x_102_; lean_object* v___x_103_; 
v___x_102_ = lean_unsigned_to_nat(1u);
v___x_103_ = lp_mathlib_Nat_cast___at___00ProbabilityTheory_defaultRatCDF_spec__0(v___x_102_);
return v___x_103_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__5(void){
_start:
{
lean_object* v___x_104_; lean_object* v___x_105_; 
v___x_104_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__4, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__4);
v___x_105_ = lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_wd(v___x_104_);
return v___x_105_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__7(void){
_start:
{
lean_object* v___x_108_; lean_object* v___x_109_; lean_object* v___x_110_; 
v___x_108_ = lean_box(0);
v___x_109_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__5, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__5);
v___x_110_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_110_, 0, v___x_109_);
lean_ctor_set(v___x_110_, 1, v___x_108_);
return v___x_110_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__10(void){
_start:
{
lean_object* v___x_113_; lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; lean_object* v___x_119_; uint8_t v___x_120_; lean_object* v___x_121_; lean_object* v___x_122_; lean_object* v___x_123_; lean_object* v___x_124_; lean_object* v___x_125_; lean_object* v___x_126_; 
v___x_113_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__9));
v___x_114_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__8));
v___x_115_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__2));
v___x_116_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__7, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__7);
v___x_117_ = lean_unsigned_to_nat(0u);
v___x_118_ = lean_box(0);
v___x_119_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__6));
v___x_120_ = 0;
v___x_121_ = lean_box(0);
v___x_122_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__5, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__5);
v___x_123_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__3));
v___x_124_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__1));
v___x_125_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__0));
v___x_126_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_126_, 0, v___x_125_);
lean_ctor_set(v___x_126_, 1, v___x_124_);
lean_ctor_set(v___x_126_, 2, v___x_123_);
lean_ctor_set(v___x_126_, 3, v___x_122_);
lean_ctor_set(v___x_126_, 4, v___x_121_);
lean_ctor_set(v___x_126_, 5, v___x_119_);
lean_ctor_set(v___x_126_, 6, v___x_118_);
lean_ctor_set(v___x_126_, 7, v___x_118_);
lean_ctor_set(v___x_126_, 8, v___x_118_);
lean_ctor_set(v___x_126_, 9, v___x_124_);
lean_ctor_set(v___x_126_, 10, v___x_118_);
lean_ctor_set(v___x_126_, 11, v___x_118_);
lean_ctor_set(v___x_126_, 12, v___x_118_);
lean_ctor_set(v___x_126_, 13, v___x_118_);
lean_ctor_set(v___x_126_, 14, v___x_118_);
lean_ctor_set(v___x_126_, 15, v___x_118_);
lean_ctor_set(v___x_126_, 16, v___x_118_);
lean_ctor_set(v___x_126_, 17, v___x_118_);
lean_ctor_set(v___x_126_, 18, v___x_118_);
lean_ctor_set(v___x_126_, 19, v___x_118_);
lean_ctor_set(v___x_126_, 20, v___x_118_);
lean_ctor_set(v___x_126_, 21, v___x_118_);
lean_ctor_set(v___x_126_, 22, v___x_118_);
lean_ctor_set(v___x_126_, 23, v___x_117_);
lean_ctor_set(v___x_126_, 24, v___x_118_);
lean_ctor_set(v___x_126_, 25, v___x_116_);
lean_ctor_set(v___x_126_, 26, v___x_121_);
lean_ctor_set(v___x_126_, 27, v___x_115_);
lean_ctor_set(v___x_126_, 28, v___x_114_);
lean_ctor_set(v___x_126_, 29, v___x_121_);
lean_ctor_set(v___x_126_, 30, v___x_118_);
lean_ctor_set(v___x_126_, 31, v___x_118_);
lean_ctor_set(v___x_126_, 32, v___x_118_);
lean_ctor_set(v___x_126_, 33, v___x_118_);
lean_ctor_set(v___x_126_, 34, v___x_113_);
lean_ctor_set(v___x_126_, 35, v___x_118_);
lean_ctor_set(v___x_126_, 36, v___x_118_);
lean_ctor_set_uint8(v___x_126_, sizeof(void*)*37, v___x_120_);
lean_ctor_set_uint8(v___x_126_, sizeof(void*)*37 + 1, v___x_120_);
lean_ctor_set_uint8(v___x_126_, sizeof(void*)*37 + 2, v___x_120_);
lean_ctor_set_uint8(v___x_126_, sizeof(void*)*37 + 3, v___x_120_);
lean_ctor_set_uint8(v___x_126_, sizeof(void*)*37 + 4, v___x_120_);
lean_ctor_set_uint8(v___x_126_, sizeof(void*)*37 + 5, v___x_120_);
lean_ctor_set_uint8(v___x_126_, sizeof(void*)*37 + 6, v___x_120_);
lean_ctor_set_uint8(v___x_126_, sizeof(void*)*37 + 7, v___x_120_);
lean_ctor_set_uint8(v___x_126_, sizeof(void*)*37 + 8, v___x_120_);
return v___x_126_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op(void){
_start:
{
lean_object* v___x_127_; 
v___x_127_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__10, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__10);
return v___x_127_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__3(void){
_start:
{
lean_object* v___x_135_; lean_object* v___x_136_; 
v___x_135_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__4, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__4);
v___x_136_ = l_Rat_neg(v___x_135_);
return v___x_136_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__4(void){
_start:
{
lean_object* v___x_137_; lean_object* v___x_138_; 
v___x_137_ = lean_unsigned_to_nat(2u);
v___x_138_ = lp_mathlib_Nat_cast___at___00ProbabilityTheory_defaultRatCDF_spec__0(v___x_137_);
return v___x_138_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__5(void){
_start:
{
lean_object* v___x_139_; lean_object* v___x_140_; lean_object* v___x_141_; 
v___x_139_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__4, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__4);
v___x_140_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__3, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__3);
v___x_141_ = l_Rat_div(v___x_140_, v___x_139_);
return v___x_141_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__6(void){
_start:
{
lean_object* v___x_142_; lean_object* v___x_143_; 
v___x_142_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__5, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__5);
v___x_143_ = lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_wd(v___x_142_);
return v___x_143_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__7(void){
_start:
{
lean_object* v___x_144_; lean_object* v___x_145_; 
v___x_144_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__6, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__6);
v___x_145_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_145_, 0, v___x_144_);
return v___x_145_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__8(void){
_start:
{
lean_object* v___x_146_; lean_object* v___x_147_; lean_object* v___x_148_; 
v___x_146_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__7, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__7);
v___x_147_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__2));
v___x_148_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_148_, 0, v___x_147_);
lean_ctor_set(v___x_148_, 1, v___x_146_);
return v___x_148_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__9(void){
_start:
{
lean_object* v___x_149_; lean_object* v___x_150_; lean_object* v___x_151_; 
v___x_149_ = lean_box(0);
v___x_150_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__8, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__8);
v___x_151_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_151_, 0, v___x_150_);
lean_ctor_set(v___x_151_, 1, v___x_149_);
return v___x_151_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__11(void){
_start:
{
lean_object* v___x_154_; lean_object* v___x_155_; lean_object* v___x_156_; 
v___x_154_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__10));
v___x_155_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__9, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__9);
v___x_156_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_156_, 0, v___x_155_);
lean_ctor_set(v___x_156_, 1, v___x_154_);
return v___x_156_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__15(void){
_start:
{
lean_object* v___x_160_; lean_object* v___x_161_; lean_object* v___x_162_; lean_object* v___x_163_; lean_object* v___x_164_; lean_object* v___x_165_; lean_object* v___x_166_; lean_object* v___x_167_; lean_object* v___x_168_; lean_object* v___x_169_; 
v___x_160_ = lean_box(0);
v___x_161_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__10));
v___x_162_ = lean_box(0);
v___x_163_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__14));
v___x_164_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__13));
v___x_165_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__12));
v___x_166_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__11, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__11);
v___x_167_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__2));
v___x_168_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__0));
v___x_169_ = lean_alloc_ctor(0, 12, 0);
lean_ctor_set(v___x_169_, 0, v___x_168_);
lean_ctor_set(v___x_169_, 1, v___x_167_);
lean_ctor_set(v___x_169_, 2, v___x_166_);
lean_ctor_set(v___x_169_, 3, v___x_165_);
lean_ctor_set(v___x_169_, 4, v___x_164_);
lean_ctor_set(v___x_169_, 5, v___x_163_);
lean_ctor_set(v___x_169_, 6, v___x_162_);
lean_ctor_set(v___x_169_, 7, v___x_162_);
lean_ctor_set(v___x_169_, 8, v___x_161_);
lean_ctor_set(v___x_169_, 9, v___x_162_);
lean_ctor_set(v___x_169_, 10, v___x_160_);
lean_ctor_set(v___x_169_, 11, v___x_162_);
return v___x_169_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm(void){
_start:
{
lean_object* v___x_170_; 
v___x_170_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__15, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__15);
return v___x_170_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_ctx___closed__1(void){
_start:
{
lean_object* v___x_172_; lean_object* v___x_173_; lean_object* v___x_174_; lean_object* v___x_175_; lean_object* v___x_176_; lean_object* v___x_177_; lean_object* v___x_178_; 
v___x_172_ = lean_box(0);
v___x_173_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__9));
v___x_174_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op___closed__6));
v___x_175_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__7, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm___closed__7);
v___x_176_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_ctx___closed__0));
v___x_177_ = lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm;
v___x_178_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_178_, 0, v___x_177_);
lean_ctor_set(v___x_178_, 1, v___x_176_);
lean_ctor_set(v___x_178_, 2, v___x_175_);
lean_ctor_set(v___x_178_, 3, v___x_174_);
lean_ctor_set(v___x_178_, 4, v___x_173_);
lean_ctor_set(v___x_178_, 5, v___x_172_);
return v___x_178_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_ctx(void){
_start:
{
lean_object* v___x_179_; 
v___x_179_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_ctx___closed__1, &lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_ctx___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_ctx___closed__1);
return v___x_179_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteRule(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_Mlp2(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_SplitModelClaims(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_WitnessSpace(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_SplitNode(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Independence_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteRule(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_Mlp2(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_SplitModelClaims(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainedRules_WitnessSpace(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op = _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_op);
lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm = _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_asm);
lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_ctx = _init_lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_ctx();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Trained_SplitNode_ctx);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
