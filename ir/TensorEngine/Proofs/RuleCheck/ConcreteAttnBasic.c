// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.ConcreteAttnBasic
// Imports: public import Init public meta import Init public import Mathlib.Probability.Independence.Basic public import TensorEngine.Proofs.RuleCheck.ChannelBridgeBasic public import TensorEngine.Proofs.RuleCheck.Concrete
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
lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_width(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_seq(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___boxed(lean_object*, lean_object*);
lean_object* l_instDecidableEqList___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t l_Option_instDecidableEq___redArg(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__8_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__27;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__28;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__29_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__29;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__30;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__31_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__31;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__32;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__33_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__33;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__34;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__35_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__35;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_vals;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Attn_lowerSet(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_lowerSet___boxed(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_decEqOptVals___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_decEqOptVals___closed__0;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqOptVals(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqOptVals___boxed(lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__9(void){
_start:
{
lean_object* v___x_26_; lean_object* v___x_27_; 
v___x_26_ = lean_unsigned_to_nat(1u);
v___x_27_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalRPow_spec__0(v___x_26_);
return v___x_27_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__10(void){
_start:
{
lean_object* v___x_28_; lean_object* v___x_29_; 
v___x_28_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__9, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__9);
v___x_29_ = l_Rat_neg(v___x_28_);
return v___x_29_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__11(void){
_start:
{
lean_object* v___x_30_; lean_object* v___x_31_; 
v___x_30_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__10, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__10);
v___x_31_ = lp_TensorEngine_TensorEngine_Rules_Attn_seq(v___x_30_);
return v___x_31_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__12(void){
_start:
{
lean_object* v___x_32_; lean_object* v___x_33_; 
v___x_32_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__11, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__11);
v___x_33_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_33_, 0, v___x_32_);
return v___x_33_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__13(void){
_start:
{
lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_34_ = lean_box(0);
v___x_35_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__12, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__12);
v___x_36_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_36_, 0, v___x_35_);
lean_ctor_set(v___x_36_, 1, v___x_34_);
return v___x_36_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__14(void){
_start:
{
lean_object* v___x_37_; lean_object* v___x_38_; lean_object* v___x_39_; 
v___x_37_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__13, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__13);
v___x_38_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__12, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__12);
v___x_39_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_39_, 0, v___x_38_);
lean_ctor_set(v___x_39_, 1, v___x_37_);
return v___x_39_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__15(void){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; 
v___x_40_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__14, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__14);
v___x_41_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__11, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__11);
v___x_42_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_42_, 0, v___x_41_);
lean_ctor_set(v___x_42_, 1, v___x_40_);
return v___x_42_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__16(void){
_start:
{
lean_object* v___x_43_; lean_object* v___x_44_; 
v___x_43_ = lean_unsigned_to_nat(2u);
v___x_44_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalRPow_spec__0(v___x_43_);
return v___x_44_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__17(void){
_start:
{
lean_object* v___x_45_; lean_object* v___x_46_; lean_object* v___x_47_; 
v___x_45_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__16, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__16);
v___x_46_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__10, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__10);
v___x_47_ = l_Rat_div(v___x_46_, v___x_45_);
return v___x_47_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__18(void){
_start:
{
lean_object* v___x_48_; lean_object* v___x_49_; 
v___x_48_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__17, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__17);
v___x_49_ = lp_TensorEngine_TensorEngine_Rules_Attn_seq(v___x_48_);
return v___x_49_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__19(void){
_start:
{
lean_object* v___x_50_; lean_object* v___x_51_; lean_object* v___x_52_; 
v___x_50_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__7));
v___x_51_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__18, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__18);
v___x_52_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_52_, 0, v___x_51_);
lean_ctor_set(v___x_52_, 1, v___x_50_);
return v___x_52_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__20(void){
_start:
{
lean_object* v___x_53_; lean_object* v___x_54_; 
v___x_53_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__17, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__17);
v___x_54_ = lp_TensorEngine_TensorEngine_Rules_Attn_width(v___x_53_);
return v___x_54_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__21(void){
_start:
{
lean_object* v___x_55_; lean_object* v___x_56_; lean_object* v___x_57_; 
v___x_55_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__7));
v___x_56_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__20, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__20);
v___x_57_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_57_, 0, v___x_56_);
lean_ctor_set(v___x_57_, 1, v___x_55_);
return v___x_57_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__22(void){
_start:
{
lean_object* v___x_58_; lean_object* v___x_59_; lean_object* v___x_60_; 
v___x_58_ = lean_box(0);
v___x_59_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__21, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__21);
v___x_60_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_60_, 0, v___x_59_);
lean_ctor_set(v___x_60_, 1, v___x_58_);
return v___x_60_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__23(void){
_start:
{
lean_object* v___x_61_; lean_object* v___x_62_; lean_object* v___x_63_; 
v___x_61_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__22, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__22);
v___x_62_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__8));
v___x_63_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_63_, 0, v___x_62_);
lean_ctor_set(v___x_63_, 1, v___x_61_);
return v___x_63_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__24(void){
_start:
{
lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; 
v___x_64_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__23, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__23);
v___x_65_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__8));
v___x_66_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_66_, 0, v___x_65_);
lean_ctor_set(v___x_66_, 1, v___x_64_);
return v___x_66_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__25(void){
_start:
{
lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; 
v___x_67_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__24, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__24_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__24);
v___x_68_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__19, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__19);
v___x_69_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_69_, 0, v___x_68_);
lean_ctor_set(v___x_69_, 1, v___x_67_);
return v___x_69_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__26(void){
_start:
{
lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___x_72_; 
v___x_70_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__25, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__25);
v___x_71_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__19, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__19);
v___x_72_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_72_, 0, v___x_71_);
lean_ctor_set(v___x_72_, 1, v___x_70_);
return v___x_72_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__27(void){
_start:
{
lean_object* v___x_73_; lean_object* v___x_74_; lean_object* v___x_75_; 
v___x_73_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__26, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__26_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__26);
v___x_74_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__19, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__19);
v___x_75_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_75_, 0, v___x_74_);
lean_ctor_set(v___x_75_, 1, v___x_73_);
return v___x_75_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__28(void){
_start:
{
lean_object* v___x_76_; lean_object* v___x_77_; lean_object* v___x_78_; 
v___x_76_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__27, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__27);
v___x_77_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__15, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__15);
v___x_78_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_78_, 0, v___x_77_);
lean_ctor_set(v___x_78_, 1, v___x_76_);
return v___x_78_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__29(void){
_start:
{
lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; 
v___x_79_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__28, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__28);
v___x_80_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__8));
v___x_81_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_81_, 0, v___x_80_);
lean_ctor_set(v___x_81_, 1, v___x_79_);
return v___x_81_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__30(void){
_start:
{
lean_object* v___x_82_; lean_object* v___x_83_; lean_object* v___x_84_; 
v___x_82_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__29, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__29_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__29);
v___x_83_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__8));
v___x_84_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_84_, 0, v___x_83_);
lean_ctor_set(v___x_84_, 1, v___x_82_);
return v___x_84_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__31(void){
_start:
{
lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; 
v___x_85_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__30, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__30_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__30);
v___x_86_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__8));
v___x_87_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_87_, 0, v___x_86_);
lean_ctor_set(v___x_87_, 1, v___x_85_);
return v___x_87_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__32(void){
_start:
{
lean_object* v___x_88_; lean_object* v___x_89_; lean_object* v___x_90_; 
v___x_88_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__31, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__31_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__31);
v___x_89_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__8));
v___x_90_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_90_, 0, v___x_89_);
lean_ctor_set(v___x_90_, 1, v___x_88_);
return v___x_90_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__33(void){
_start:
{
lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___x_93_; 
v___x_91_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__32, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__32_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__32);
v___x_92_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__5));
v___x_93_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_93_, 0, v___x_92_);
lean_ctor_set(v___x_93_, 1, v___x_91_);
return v___x_93_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__34(void){
_start:
{
lean_object* v___x_94_; lean_object* v___x_95_; lean_object* v___x_96_; 
v___x_94_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__33, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__33_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__33);
v___x_95_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__5));
v___x_96_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_96_, 0, v___x_95_);
lean_ctor_set(v___x_96_, 1, v___x_94_);
return v___x_96_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__35(void){
_start:
{
lean_object* v___x_97_; lean_object* v___x_98_; lean_object* v___x_99_; 
v___x_97_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__34, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__34_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__34);
v___x_98_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__2));
v___x_99_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_99_, 0, v___x_98_);
lean_ctor_set(v___x_99_, 1, v___x_97_);
return v___x_99_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals(void){
_start:
{
lean_object* v___x_100_; 
v___x_100_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__35, &lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__35_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals___closed__35);
return v___x_100_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Attn_lowerSet(lean_object* v_i_101_){
_start:
{
uint8_t v___y_103_; lean_object* v___x_106_; uint8_t v___x_107_; 
v___x_106_ = lean_unsigned_to_nat(0u);
v___x_107_ = lean_nat_dec_eq(v_i_101_, v___x_106_);
if (v___x_107_ == 0)
{
lean_object* v___x_108_; uint8_t v___x_109_; 
v___x_108_ = lean_unsigned_to_nat(1u);
v___x_109_ = lean_nat_dec_eq(v_i_101_, v___x_108_);
v___y_103_ = v___x_109_;
goto v___jp_102_;
}
else
{
v___y_103_ = v___x_107_;
goto v___jp_102_;
}
v___jp_102_:
{
if (v___y_103_ == 0)
{
lean_object* v___x_104_; uint8_t v___x_105_; 
v___x_104_ = lean_unsigned_to_nat(11u);
v___x_105_ = lean_nat_dec_eq(v_i_101_, v___x_104_);
return v___x_105_;
}
else
{
return v___y_103_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_lowerSet___boxed(lean_object* v_i_110_){
_start:
{
uint8_t v_res_111_; lean_object* v_r_112_; 
v_res_111_ = lp_TensorEngine_TensorEngine_Rules_Attn_lowerSet(v_i_110_);
lean_dec(v_i_110_);
v_r_112_ = lean_box(v_res_111_);
return v_r_112_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_decEqOptVals___closed__0(void){
_start:
{
lean_object* v___x_113_; lean_object* v___x_114_; 
v___x_113_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___boxed), 2, 0);
v___x_114_ = lean_alloc_closure((void*)(l_instDecidableEqList___boxed), 4, 2);
lean_closure_set(v___x_114_, 0, lean_box(0));
lean_closure_set(v___x_114_, 1, v___x_113_);
return v___x_114_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqOptVals(lean_object* v_a_115_, lean_object* v_b_116_){
_start:
{
lean_object* v___x_117_; uint8_t v___x_118_; 
v___x_117_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_decEqOptVals___closed__0, &lp_TensorEngine_TensorEngine_Rules_decEqOptVals___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_decEqOptVals___closed__0);
v___x_118_ = l_Option_instDecidableEq___redArg(v___x_117_, v_a_115_, v_b_116_);
return v___x_118_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqOptVals___boxed(lean_object* v_a_119_, lean_object* v_b_120_){
_start:
{
uint8_t v_res_121_; lean_object* v_r_122_; 
v_res_121_ = lp_TensorEngine_TensorEngine_Rules_decEqOptVals(v_a_119_, v_b_120_);
v_r_122_ = lean_box(v_res_121_);
return v_r_122_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelBridgeBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Concrete(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteAttnBasic(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelBridgeBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Concrete(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_Attn_vals = _init_lp_TensorEngine_TensorEngine_Rules_Attn_vals();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Attn_vals);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
