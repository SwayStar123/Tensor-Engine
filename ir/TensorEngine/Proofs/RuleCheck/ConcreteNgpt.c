// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.ConcreteNgpt
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.ConcreteDeep public import TensorEngine.Proofs.RuleCheck.PerOp4 public import TensorEngine.Rules.ExamplesMore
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
lean_object* lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalRPow_spec__0(lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_width(lean_object*);
uint8_t l_List_elem___at___00__private_Lean_Meta_Tactic_Grind_EMatchTheorem_0__Lean_Meta_Grind_ppParamsAt_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteNgpt_0__TensorEngine_Rules_normOutput_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteNgpt_0__TensorEngine_Rules_normOutput_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteNgpt_0__TensorEngine_Rules_l2Shift_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteNgpt_0__TensorEngine_Rules_l2Shift_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__11_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__12_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__13_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__27;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__28;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__29_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__29;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__30;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__31_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__31;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__32;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__33_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__33;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__34;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__35_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__35;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__36_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__36;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__37_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__37;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__38_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__38;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__39_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__39;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__40;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__41_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__41;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__42_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__42;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_vals;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(5) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(4) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(3) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__5_value;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteNgpt_0__TensorEngine_Rules_normOutput_match__1_splitter___redArg(lean_object* v_p_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
if (lean_obj_tag(v_p_1_) == 0)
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
v_val_6_ = lean_ctor_get(v_p_1_, 0);
lean_inc(v_val_6_);
lean_dec_ref_known(v_p_1_, 1);
v___x_7_ = lean_apply_1(v_h__1_2_, v_val_6_);
return v___x_7_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteNgpt_0__TensorEngine_Rules_normOutput_match__1_splitter(lean_object* v_motive_8_, lean_object* v_p_9_, lean_object* v_h__1_10_, lean_object* v_h__2_11_){
_start:
{
if (lean_obj_tag(v_p_9_) == 0)
{
lean_object* v___x_12_; lean_object* v___x_13_; 
lean_dec(v_h__1_10_);
v___x_12_ = lean_box(0);
v___x_13_ = lean_apply_1(v_h__2_11_, v___x_12_);
return v___x_13_;
}
else
{
lean_object* v_val_14_; lean_object* v___x_15_; 
lean_dec(v_h__2_11_);
v_val_14_ = lean_ctor_get(v_p_9_, 0);
lean_inc(v_val_14_);
lean_dec_ref_known(v_p_9_, 1);
v___x_15_ = lean_apply_1(v_h__1_10_, v_val_14_);
return v___x_15_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteNgpt_0__TensorEngine_Rules_l2Shift_match__1_splitter___redArg(lean_object* v_____do__lift_16_, lean_object* v_h__1_17_, lean_object* v_h__2_18_){
_start:
{
if (lean_obj_tag(v_____do__lift_16_) == 1)
{
lean_object* v_tail_19_; 
v_tail_19_ = lean_ctor_get(v_____do__lift_16_, 1);
if (lean_obj_tag(v_tail_19_) == 0)
{
lean_object* v_head_20_; lean_object* v___x_21_; 
lean_dec(v_h__2_18_);
v_head_20_ = lean_ctor_get(v_____do__lift_16_, 0);
lean_inc(v_head_20_);
lean_dec_ref_known(v_____do__lift_16_, 2);
v___x_21_ = lean_apply_1(v_h__1_17_, v_head_20_);
return v___x_21_;
}
else
{
lean_object* v___x_22_; 
lean_dec(v_h__1_17_);
v___x_22_ = lean_apply_2(v_h__2_18_, v_____do__lift_16_, lean_box(0));
return v___x_22_;
}
}
else
{
lean_object* v___x_23_; 
lean_dec(v_h__1_17_);
v___x_23_ = lean_apply_2(v_h__2_18_, v_____do__lift_16_, lean_box(0));
return v___x_23_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ConcreteNgpt_0__TensorEngine_Rules_l2Shift_match__1_splitter(lean_object* v_motive_24_, lean_object* v_____do__lift_25_, lean_object* v_h__1_26_, lean_object* v_h__2_27_){
_start:
{
if (lean_obj_tag(v_____do__lift_25_) == 1)
{
lean_object* v_tail_28_; 
v_tail_28_ = lean_ctor_get(v_____do__lift_25_, 1);
if (lean_obj_tag(v_tail_28_) == 0)
{
lean_object* v_head_29_; lean_object* v___x_30_; 
lean_dec(v_h__2_27_);
v_head_29_ = lean_ctor_get(v_____do__lift_25_, 0);
lean_inc(v_head_29_);
lean_dec_ref_known(v_____do__lift_25_, 2);
v___x_30_ = lean_apply_1(v_h__1_26_, v_head_29_);
return v___x_30_;
}
else
{
lean_object* v___x_31_; 
lean_dec(v_h__1_26_);
v___x_31_ = lean_apply_2(v_h__2_27_, v_____do__lift_25_, lean_box(0));
return v___x_31_;
}
}
else
{
lean_object* v___x_32_; 
lean_dec(v_h__1_26_);
v___x_32_ = lean_apply_2(v_h__2_27_, v_____do__lift_25_, lean_box(0));
return v___x_32_;
}
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__14(void){
_start:
{
lean_object* v___x_72_; lean_object* v___x_73_; 
v___x_72_ = lean_unsigned_to_nat(1u);
v___x_73_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalRPow_spec__0(v___x_72_);
return v___x_73_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__15(void){
_start:
{
lean_object* v___x_74_; lean_object* v___x_75_; 
v___x_74_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__14, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__14);
v___x_75_ = l_Rat_neg(v___x_74_);
return v___x_75_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__16(void){
_start:
{
lean_object* v___x_76_; lean_object* v___x_77_; 
v___x_76_ = lean_unsigned_to_nat(2u);
v___x_77_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalRPow_spec__0(v___x_76_);
return v___x_77_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__17(void){
_start:
{
lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___x_80_; 
v___x_78_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__16, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__16);
v___x_79_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__15, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__15);
v___x_80_ = l_Rat_div(v___x_79_, v___x_78_);
return v___x_80_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__18(void){
_start:
{
lean_object* v___x_81_; lean_object* v___x_82_; 
v___x_81_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__17, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__17);
v___x_82_ = lp_TensorEngine_TensorEngine_Rules_Ex_width(v___x_81_);
return v___x_82_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__19(void){
_start:
{
lean_object* v___x_83_; lean_object* v___x_84_; lean_object* v___x_85_; 
v___x_83_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__9));
v___x_84_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__18, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__18);
v___x_85_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_85_, 0, v___x_84_);
lean_ctor_set(v___x_85_, 1, v___x_83_);
return v___x_85_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__20(void){
_start:
{
lean_object* v___x_86_; lean_object* v___x_87_; lean_object* v___x_88_; 
v___x_86_ = lean_box(0);
v___x_87_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__19, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__19);
v___x_88_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_88_, 0, v___x_87_);
lean_ctor_set(v___x_88_, 1, v___x_86_);
return v___x_88_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__21(void){
_start:
{
lean_object* v___x_89_; lean_object* v___x_90_; lean_object* v___x_91_; 
v___x_89_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__20, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__20);
v___x_90_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__19, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__19);
v___x_91_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_91_, 0, v___x_90_);
lean_ctor_set(v___x_91_, 1, v___x_89_);
return v___x_91_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__22(void){
_start:
{
lean_object* v___x_92_; lean_object* v___x_93_; lean_object* v___x_94_; 
v___x_92_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__21, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__21);
v___x_93_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__8));
v___x_94_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_94_, 0, v___x_93_);
lean_ctor_set(v___x_94_, 1, v___x_92_);
return v___x_94_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__23(void){
_start:
{
lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; 
v___x_95_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__22, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__22);
v___x_96_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__13));
v___x_97_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_97_, 0, v___x_96_);
lean_ctor_set(v___x_97_, 1, v___x_95_);
return v___x_97_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__24(void){
_start:
{
lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; 
v___x_98_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__23, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__23);
v___x_99_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__13));
v___x_100_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_100_, 0, v___x_99_);
lean_ctor_set(v___x_100_, 1, v___x_98_);
return v___x_100_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__25(void){
_start:
{
lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___x_103_; 
v___x_101_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__24, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__24_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__24);
v___x_102_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__10));
v___x_103_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_103_, 0, v___x_102_);
lean_ctor_set(v___x_103_, 1, v___x_101_);
return v___x_103_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__26(void){
_start:
{
lean_object* v___x_104_; lean_object* v___x_105_; lean_object* v___x_106_; 
v___x_104_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__25, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__25);
v___x_105_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__10));
v___x_106_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_106_, 0, v___x_105_);
lean_ctor_set(v___x_106_, 1, v___x_104_);
return v___x_106_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__27(void){
_start:
{
lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___x_109_; 
v___x_107_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__26, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__26_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__26);
v___x_108_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__8));
v___x_109_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_109_, 0, v___x_108_);
lean_ctor_set(v___x_109_, 1, v___x_107_);
return v___x_109_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__28(void){
_start:
{
lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___x_112_; 
v___x_110_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__27, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__27);
v___x_111_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__13));
v___x_112_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_112_, 0, v___x_111_);
lean_ctor_set(v___x_112_, 1, v___x_110_);
return v___x_112_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__29(void){
_start:
{
lean_object* v___x_113_; lean_object* v___x_114_; lean_object* v___x_115_; 
v___x_113_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__28, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__28);
v___x_114_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__13));
v___x_115_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_115_, 0, v___x_114_);
lean_ctor_set(v___x_115_, 1, v___x_113_);
return v___x_115_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__30(void){
_start:
{
lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; 
v___x_116_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__29, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__29_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__29);
v___x_117_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__10));
v___x_118_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_118_, 0, v___x_117_);
lean_ctor_set(v___x_118_, 1, v___x_116_);
return v___x_118_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__31(void){
_start:
{
lean_object* v___x_119_; lean_object* v___x_120_; lean_object* v___x_121_; 
v___x_119_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__30, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__30_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__30);
v___x_120_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__10));
v___x_121_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_121_, 0, v___x_120_);
lean_ctor_set(v___x_121_, 1, v___x_119_);
return v___x_121_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__32(void){
_start:
{
lean_object* v___x_122_; lean_object* v___x_123_; lean_object* v___x_124_; 
v___x_122_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__31, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__31_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__31);
v___x_123_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__10));
v___x_124_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_124_, 0, v___x_123_);
lean_ctor_set(v___x_124_, 1, v___x_122_);
return v___x_124_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__33(void){
_start:
{
lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; 
v___x_125_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__32, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__32_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__32);
v___x_126_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__10));
v___x_127_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_127_, 0, v___x_126_);
lean_ctor_set(v___x_127_, 1, v___x_125_);
return v___x_127_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__34(void){
_start:
{
lean_object* v___x_128_; lean_object* v___x_129_; lean_object* v___x_130_; 
v___x_128_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__33, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__33_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__33);
v___x_129_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__10));
v___x_130_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_130_, 0, v___x_129_);
lean_ctor_set(v___x_130_, 1, v___x_128_);
return v___x_130_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__35(void){
_start:
{
lean_object* v___x_131_; lean_object* v___x_132_; lean_object* v___x_133_; 
v___x_131_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__34, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__34_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__34);
v___x_132_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__10));
v___x_133_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_133_, 0, v___x_132_);
lean_ctor_set(v___x_133_, 1, v___x_131_);
return v___x_133_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__36(void){
_start:
{
lean_object* v___x_134_; lean_object* v___x_135_; lean_object* v___x_136_; 
v___x_134_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__35, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__35_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__35);
v___x_135_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__10));
v___x_136_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_136_, 0, v___x_135_);
lean_ctor_set(v___x_136_, 1, v___x_134_);
return v___x_136_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__37(void){
_start:
{
lean_object* v___x_137_; lean_object* v___x_138_; lean_object* v___x_139_; 
v___x_137_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__36, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__36_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__36);
v___x_138_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__10));
v___x_139_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_139_, 0, v___x_138_);
lean_ctor_set(v___x_139_, 1, v___x_137_);
return v___x_139_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__38(void){
_start:
{
lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___x_142_; 
v___x_140_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__37, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__37_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__37);
v___x_141_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__10));
v___x_142_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_142_, 0, v___x_141_);
lean_ctor_set(v___x_142_, 1, v___x_140_);
return v___x_142_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__39(void){
_start:
{
lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; 
v___x_143_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__38, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__38_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__38);
v___x_144_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__8));
v___x_145_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_145_, 0, v___x_144_);
lean_ctor_set(v___x_145_, 1, v___x_143_);
return v___x_145_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__40(void){
_start:
{
lean_object* v___x_146_; lean_object* v___x_147_; lean_object* v___x_148_; 
v___x_146_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__39, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__39_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__39);
v___x_147_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__5));
v___x_148_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_148_, 0, v___x_147_);
lean_ctor_set(v___x_148_, 1, v___x_146_);
return v___x_148_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__41(void){
_start:
{
lean_object* v___x_149_; lean_object* v___x_150_; lean_object* v___x_151_; 
v___x_149_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__40, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__40_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__40);
v___x_150_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__5));
v___x_151_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_151_, 0, v___x_150_);
lean_ctor_set(v___x_151_, 1, v___x_149_);
return v___x_151_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__42(void){
_start:
{
lean_object* v___x_152_; lean_object* v___x_153_; lean_object* v___x_154_; 
v___x_152_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__41, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__41_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__41);
v___x_153_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__2));
v___x_154_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_154_, 0, v___x_153_);
lean_ctor_set(v___x_154_, 1, v___x_152_);
return v___x_154_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals(void){
_start:
{
lean_object* v___x_155_; 
v___x_155_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__42, &lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__42_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals___closed__42);
return v___x_155_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet(lean_object* v_i_174_){
_start:
{
lean_object* v___x_175_; uint8_t v___x_176_; 
v___x_175_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___closed__5));
v___x_176_ = l_List_elem___at___00__private_Lean_Meta_Tactic_Grind_EMatchTheorem_0__Lean_Meta_Grind_ppParamsAt_spec__0(v_i_174_, v___x_175_);
return v___x_176_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet___boxed(lean_object* v_i_177_){
_start:
{
uint8_t v_res_178_; lean_object* v_r_179_; 
v_res_178_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_lowerSet(v_i_177_);
lean_dec(v_i_177_);
v_r_179_ = lean_box(v_res_178_);
return v_r_179_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteDeep(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_PerOp4(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_ExamplesMore(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteNgpt(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteDeep(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_PerOp4(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_ExamplesMore(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_Ngpt_vals = _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_vals();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Ngpt_vals);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
