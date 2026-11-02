// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.ConcreteDeepBasic
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.ChannelBridgeBasic public import TensorEngine.Rules.ExamplesBasic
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
lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_width(lean_object*);
uint8_t l_List_elem___at___00__private_Lean_Meta_Tactic_Grind_EMatchTheorem_0__Lean_Meta_Grind_ppParamsAt_spec__0(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_depth(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__11_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__12_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__13_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__27;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__28;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__29_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__29;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__30;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__31_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__31;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__32;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__33_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__33;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__34;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__35_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__35;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__36_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__36;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__37_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__37;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__38_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__38;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__39_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__39;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__40;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__41_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__41;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_vals;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__4;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ods(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ods___boxed(lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(19) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(14) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(5) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(4) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(3) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__7_value;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___boxed(lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__14(void){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; 
v___x_40_ = lean_unsigned_to_nat(1u);
v___x_41_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalRPow_spec__0(v___x_40_);
return v___x_41_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__15(void){
_start:
{
lean_object* v___x_42_; lean_object* v___x_43_; 
v___x_42_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__14, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__14);
v___x_43_ = l_Rat_neg(v___x_42_);
return v___x_43_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__16(void){
_start:
{
lean_object* v___x_44_; lean_object* v___x_45_; 
v___x_44_ = lean_unsigned_to_nat(2u);
v___x_45_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalRPow_spec__0(v___x_44_);
return v___x_45_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__17(void){
_start:
{
lean_object* v___x_46_; lean_object* v___x_47_; lean_object* v___x_48_; 
v___x_46_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__16, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__16);
v___x_47_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__15, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__15);
v___x_48_ = l_Rat_div(v___x_47_, v___x_46_);
return v___x_48_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__18(void){
_start:
{
lean_object* v___x_49_; lean_object* v___x_50_; 
v___x_49_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__17, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__17);
v___x_50_ = lp_TensorEngine_TensorEngine_Rules_Deep_width(v___x_49_);
return v___x_50_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__19(void){
_start:
{
lean_object* v___x_51_; lean_object* v___x_52_; lean_object* v___x_53_; 
v___x_51_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__12));
v___x_52_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__18, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__18);
v___x_53_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_53_, 0, v___x_52_);
lean_ctor_set(v___x_53_, 1, v___x_51_);
return v___x_53_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__20(void){
_start:
{
lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_56_; 
v___x_54_ = lean_box(0);
v___x_55_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__19, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__19);
v___x_56_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_56_, 0, v___x_55_);
lean_ctor_set(v___x_56_, 1, v___x_54_);
return v___x_56_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__21(void){
_start:
{
lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; 
v___x_57_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__20, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__20);
v___x_58_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__10));
v___x_59_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_59_, 0, v___x_58_);
lean_ctor_set(v___x_59_, 1, v___x_57_);
return v___x_59_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__22(void){
_start:
{
lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; 
v___x_60_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__21, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__21);
v___x_61_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__8));
v___x_62_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_62_, 0, v___x_61_);
lean_ctor_set(v___x_62_, 1, v___x_60_);
return v___x_62_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__23(void){
_start:
{
lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___x_65_; 
v___x_63_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__22, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__22);
v___x_64_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__13));
v___x_65_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_65_, 0, v___x_64_);
lean_ctor_set(v___x_65_, 1, v___x_63_);
return v___x_65_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__24(void){
_start:
{
lean_object* v___x_66_; lean_object* v___x_67_; lean_object* v___x_68_; 
v___x_66_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__23, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__23);
v___x_67_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__13));
v___x_68_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_68_, 0, v___x_67_);
lean_ctor_set(v___x_68_, 1, v___x_66_);
return v___x_68_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__25(void){
_start:
{
lean_object* v___x_69_; lean_object* v___x_70_; lean_object* v___x_71_; 
v___x_69_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__24, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__24_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__24);
v___x_70_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__13));
v___x_71_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_71_, 0, v___x_70_);
lean_ctor_set(v___x_71_, 1, v___x_69_);
return v___x_71_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__26(void){
_start:
{
lean_object* v___x_72_; lean_object* v___x_73_; lean_object* v___x_74_; 
v___x_72_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__25, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__25);
v___x_73_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__10));
v___x_74_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_74_, 0, v___x_73_);
lean_ctor_set(v___x_74_, 1, v___x_72_);
return v___x_74_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__27(void){
_start:
{
lean_object* v___x_75_; lean_object* v___x_76_; lean_object* v___x_77_; 
v___x_75_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__26, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__26_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__26);
v___x_76_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__8));
v___x_77_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_77_, 0, v___x_76_);
lean_ctor_set(v___x_77_, 1, v___x_75_);
return v___x_77_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__28(void){
_start:
{
lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___x_80_; 
v___x_78_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__27, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__27);
v___x_79_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__13));
v___x_80_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_80_, 0, v___x_79_);
lean_ctor_set(v___x_80_, 1, v___x_78_);
return v___x_80_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__29(void){
_start:
{
lean_object* v___x_81_; lean_object* v___x_82_; lean_object* v___x_83_; 
v___x_81_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__28, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__28);
v___x_82_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__13));
v___x_83_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_83_, 0, v___x_82_);
lean_ctor_set(v___x_83_, 1, v___x_81_);
return v___x_83_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__30(void){
_start:
{
lean_object* v___x_84_; lean_object* v___x_85_; lean_object* v___x_86_; 
v___x_84_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__29, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__29_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__29);
v___x_85_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__13));
v___x_86_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_86_, 0, v___x_85_);
lean_ctor_set(v___x_86_, 1, v___x_84_);
return v___x_86_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__31(void){
_start:
{
lean_object* v___x_87_; lean_object* v___x_88_; lean_object* v___x_89_; 
v___x_87_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__30, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__30_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__30);
v___x_88_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__13));
v___x_89_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_89_, 0, v___x_88_);
lean_ctor_set(v___x_89_, 1, v___x_87_);
return v___x_89_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__32(void){
_start:
{
lean_object* v___x_90_; lean_object* v___x_91_; lean_object* v___x_92_; 
v___x_90_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__31, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__31_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__31);
v___x_91_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__13));
v___x_92_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_92_, 0, v___x_91_);
lean_ctor_set(v___x_92_, 1, v___x_90_);
return v___x_92_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__33(void){
_start:
{
lean_object* v___x_93_; lean_object* v___x_94_; lean_object* v___x_95_; 
v___x_93_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__32, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__32_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__32);
v___x_94_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__13));
v___x_95_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_95_, 0, v___x_94_);
lean_ctor_set(v___x_95_, 1, v___x_93_);
return v___x_95_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__34(void){
_start:
{
lean_object* v___x_96_; lean_object* v___x_97_; lean_object* v___x_98_; 
v___x_96_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__33, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__33_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__33);
v___x_97_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__13));
v___x_98_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_98_, 0, v___x_97_);
lean_ctor_set(v___x_98_, 1, v___x_96_);
return v___x_98_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__35(void){
_start:
{
lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; 
v___x_99_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__34, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__34_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__34);
v___x_100_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__13));
v___x_101_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_101_, 0, v___x_100_);
lean_ctor_set(v___x_101_, 1, v___x_99_);
return v___x_101_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__36(void){
_start:
{
lean_object* v___x_102_; lean_object* v___x_103_; lean_object* v___x_104_; 
v___x_102_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__35, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__35_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__35);
v___x_103_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__13));
v___x_104_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_104_, 0, v___x_103_);
lean_ctor_set(v___x_104_, 1, v___x_102_);
return v___x_104_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__37(void){
_start:
{
lean_object* v___x_105_; lean_object* v___x_106_; lean_object* v___x_107_; 
v___x_105_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__36, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__36_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__36);
v___x_106_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__13));
v___x_107_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_107_, 0, v___x_106_);
lean_ctor_set(v___x_107_, 1, v___x_105_);
return v___x_107_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__38(void){
_start:
{
lean_object* v___x_108_; lean_object* v___x_109_; lean_object* v___x_110_; 
v___x_108_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__37, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__37_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__37);
v___x_109_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__10));
v___x_110_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_110_, 0, v___x_109_);
lean_ctor_set(v___x_110_, 1, v___x_108_);
return v___x_110_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__39(void){
_start:
{
lean_object* v___x_111_; lean_object* v___x_112_; lean_object* v___x_113_; 
v___x_111_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__38, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__38_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__38);
v___x_112_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__8));
v___x_113_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_113_, 0, v___x_112_);
lean_ctor_set(v___x_113_, 1, v___x_111_);
return v___x_113_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__40(void){
_start:
{
lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___x_116_; 
v___x_114_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__39, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__39_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__39);
v___x_115_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__5));
v___x_116_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_116_, 0, v___x_115_);
lean_ctor_set(v___x_116_, 1, v___x_114_);
return v___x_116_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__41(void){
_start:
{
lean_object* v___x_117_; lean_object* v___x_118_; lean_object* v___x_119_; 
v___x_117_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__40, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__40_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__40);
v___x_118_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__2));
v___x_119_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_119_, 0, v___x_118_);
lean_ctor_set(v___x_119_, 1, v___x_117_);
return v___x_119_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals(void){
_start:
{
lean_object* v___x_120_; 
v___x_120_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__41, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__41_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__41);
return v___x_120_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__0(void){
_start:
{
lean_object* v___x_121_; lean_object* v___x_122_; 
v___x_121_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__14, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__14);
v___x_122_ = lp_TensorEngine_TensorEngine_Rules_Deep_depth(v___x_121_);
return v___x_122_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__1(void){
_start:
{
lean_object* v___x_123_; lean_object* v___x_124_; lean_object* v___x_125_; 
v___x_123_ = lean_box(0);
v___x_124_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__0);
v___x_125_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_125_, 0, v___x_124_);
lean_ctor_set(v___x_125_, 1, v___x_123_);
return v___x_125_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__2(void){
_start:
{
lean_object* v___x_126_; lean_object* v___x_127_; lean_object* v___x_128_; 
v___x_126_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__16, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__16);
v___x_127_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__14, &lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals___closed__14);
v___x_128_ = l_Rat_div(v___x_127_, v___x_126_);
return v___x_128_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__3(void){
_start:
{
lean_object* v___x_129_; lean_object* v___x_130_; 
v___x_129_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__2, &lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__2);
v___x_130_ = lp_TensorEngine_TensorEngine_Rules_Deep_depth(v___x_129_);
return v___x_130_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__4(void){
_start:
{
lean_object* v___x_131_; lean_object* v___x_132_; lean_object* v___x_133_; 
v___x_131_ = lean_box(0);
v___x_132_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__3, &lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__3);
v___x_133_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_133_, 0, v___x_132_);
lean_ctor_set(v___x_133_, 1, v___x_131_);
return v___x_133_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ods(lean_object* v_x_134_){
_start:
{
lean_object* v_zero_137_; uint8_t v_isZero_138_; 
v_zero_137_ = lean_unsigned_to_nat(0u);
v_isZero_138_ = lean_nat_dec_eq(v_x_134_, v_zero_137_);
if (v_isZero_138_ == 1)
{
goto v___jp_135_;
}
else
{
lean_object* v_one_139_; lean_object* v_n_140_; uint8_t v_isZero_141_; 
v_one_139_ = lean_unsigned_to_nat(1u);
v_n_140_ = lean_nat_sub(v_x_134_, v_one_139_);
v_isZero_141_ = lean_nat_dec_eq(v_n_140_, v_zero_137_);
if (v_isZero_141_ == 1)
{
lean_dec(v_n_140_);
goto v___jp_135_;
}
else
{
lean_object* v_n_142_; uint8_t v_isZero_143_; lean_object* v___x_144_; 
v_n_142_ = lean_nat_sub(v_n_140_, v_one_139_);
lean_dec(v_n_140_);
v_isZero_143_ = lean_nat_dec_eq(v_n_142_, v_zero_137_);
lean_dec(v_n_142_);
v___x_144_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__4, &lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__4);
return v___x_144_;
}
}
v___jp_135_:
{
lean_object* v___x_136_; 
v___x_136_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__1, &lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ods___closed__1);
return v___x_136_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ods___boxed(lean_object* v_x_145_){
_start:
{
lean_object* v_res_146_; 
v_res_146_ = lp_TensorEngine_TensorEngine_Rules_Deep_ods(v_x_145_);
lean_dec(v_x_145_);
return v_res_146_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet(lean_object* v_i_171_){
_start:
{
lean_object* v___x_172_; uint8_t v___x_173_; 
v___x_172_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___closed__7));
v___x_173_ = l_List_elem___at___00__private_Lean_Meta_Tactic_Grind_EMatchTheorem_0__Lean_Meta_Grind_ppParamsAt_spec__0(v_i_171_, v___x_172_);
return v___x_173_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet___boxed(lean_object* v_i_174_){
_start:
{
uint8_t v_res_175_; lean_object* v_r_176_; 
v_res_175_ = lp_TensorEngine_TensorEngine_Rules_Deep_lowerSet(v_i_174_);
lean_dec(v_i_174_);
v_r_176_ = lean_box(v_res_175_);
return v_r_176_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelBridgeBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_ExamplesBasic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteDeepBasic(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelBridgeBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_ExamplesBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_Deep_vals = _init_lp_TensorEngine_TensorEngine_Rules_Deep_vals();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Deep_vals);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
