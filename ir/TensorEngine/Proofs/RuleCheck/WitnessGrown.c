// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.WitnessGrown
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.RuleCheck.GrownBridge public import TensorEngine.Proofs.RuleCheck.Link4 public import TensorEngine.Proofs.RuleCheck.WitnessNet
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
lean_object* l_Rat_neg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_width(lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_X(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_X___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_DX(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_DX___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "linear"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "head"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__3_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__5;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "coordinate"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__7;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__4;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "aligned"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "training"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "1"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*12 + 0, .m_other = 12, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__0_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "shared"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*6 + 0, .m_other = 6, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__7_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headCtx___closed__7_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_X(lean_object* v_x_1_, lean_object* v_x_2_, lean_object* v_x_3_){
_start:
{
lean_object* v___x_4_; 
v___x_4_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_X___boxed(lean_object* v_x_5_, lean_object* v_x_6_, lean_object* v_x_7_){
_start:
{
lean_object* v_res_8_; 
v_res_8_ = lp_TensorEngine_TensorEngine_Rules_GrownWitness_X(v_x_5_, v_x_6_, v_x_7_);
lean_dec(v_x_7_);
lean_dec_ref(v_x_6_);
lean_dec(v_x_5_);
return v_res_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_DX(lean_object* v_x_9_, lean_object* v_x_10_, lean_object* v_x_11_, lean_object* v_x_12_){
_start:
{
lean_object* v___x_13_; 
v___x_13_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_GrownWitness_DX___boxed(lean_object* v_x_14_, lean_object* v_x_15_, lean_object* v_x_16_, lean_object* v_x_17_){
_start:
{
lean_object* v_res_18_; 
v_res_18_ = lp_TensorEngine_TensorEngine_Rules_GrownWitness_DX(v_x_14_, v_x_15_, v_x_16_, v_x_17_);
lean_dec(v_x_17_);
lean_dec_ref(v_x_16_);
lean_dec(v_x_15_);
lean_dec(v_x_14_);
return v_res_18_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__4(void){
_start:
{
lean_object* v___x_24_; lean_object* v___x_25_; 
v___x_24_ = lean_unsigned_to_nat(1u);
v___x_25_ = lp_mathlib_Nat_cast___at___00ProbabilityTheory_defaultRatCDF_spec__0(v___x_24_);
return v___x_25_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__5(void){
_start:
{
lean_object* v___x_26_; lean_object* v___x_27_; 
v___x_26_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__4, &lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__4);
v___x_27_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_width(v___x_26_);
return v___x_27_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__7(void){
_start:
{
lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; uint8_t v___x_32_; lean_object* v___x_33_; lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; lean_object* v___x_37_; lean_object* v___x_38_; 
v___x_29_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__6));
v___x_30_ = lean_unsigned_to_nat(0u);
v___x_31_ = lean_box(0);
v___x_32_ = 0;
v___x_33_ = lean_box(0);
v___x_34_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__5, &lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__5);
v___x_35_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__3));
v___x_36_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__1));
v___x_37_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__0));
v___x_38_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_38_, 0, v___x_37_);
lean_ctor_set(v___x_38_, 1, v___x_36_);
lean_ctor_set(v___x_38_, 2, v___x_35_);
lean_ctor_set(v___x_38_, 3, v___x_34_);
lean_ctor_set(v___x_38_, 4, v___x_33_);
lean_ctor_set(v___x_38_, 5, v___x_31_);
lean_ctor_set(v___x_38_, 6, v___x_31_);
lean_ctor_set(v___x_38_, 7, v___x_31_);
lean_ctor_set(v___x_38_, 8, v___x_31_);
lean_ctor_set(v___x_38_, 9, v___x_36_);
lean_ctor_set(v___x_38_, 10, v___x_31_);
lean_ctor_set(v___x_38_, 11, v___x_31_);
lean_ctor_set(v___x_38_, 12, v___x_31_);
lean_ctor_set(v___x_38_, 13, v___x_31_);
lean_ctor_set(v___x_38_, 14, v___x_31_);
lean_ctor_set(v___x_38_, 15, v___x_31_);
lean_ctor_set(v___x_38_, 16, v___x_31_);
lean_ctor_set(v___x_38_, 17, v___x_31_);
lean_ctor_set(v___x_38_, 18, v___x_31_);
lean_ctor_set(v___x_38_, 19, v___x_31_);
lean_ctor_set(v___x_38_, 20, v___x_31_);
lean_ctor_set(v___x_38_, 21, v___x_31_);
lean_ctor_set(v___x_38_, 22, v___x_31_);
lean_ctor_set(v___x_38_, 23, v___x_30_);
lean_ctor_set(v___x_38_, 24, v___x_31_);
lean_ctor_set(v___x_38_, 25, v___x_33_);
lean_ctor_set(v___x_38_, 26, v___x_33_);
lean_ctor_set(v___x_38_, 27, v___x_36_);
lean_ctor_set(v___x_38_, 28, v___x_29_);
lean_ctor_set(v___x_38_, 29, v___x_33_);
lean_ctor_set(v___x_38_, 30, v___x_31_);
lean_ctor_set(v___x_38_, 31, v___x_31_);
lean_ctor_set(v___x_38_, 32, v___x_31_);
lean_ctor_set(v___x_38_, 33, v___x_31_);
lean_ctor_set(v___x_38_, 34, v___x_36_);
lean_ctor_set(v___x_38_, 35, v___x_31_);
lean_ctor_set(v___x_38_, 36, v___x_31_);
lean_ctor_set_uint8(v___x_38_, sizeof(void*)*37, v___x_32_);
lean_ctor_set_uint8(v___x_38_, sizeof(void*)*37 + 1, v___x_32_);
lean_ctor_set_uint8(v___x_38_, sizeof(void*)*37 + 2, v___x_32_);
lean_ctor_set_uint8(v___x_38_, sizeof(void*)*37 + 3, v___x_32_);
lean_ctor_set_uint8(v___x_38_, sizeof(void*)*37 + 4, v___x_32_);
lean_ctor_set_uint8(v___x_38_, sizeof(void*)*37 + 5, v___x_32_);
lean_ctor_set_uint8(v___x_38_, sizeof(void*)*37 + 6, v___x_32_);
lean_ctor_set_uint8(v___x_38_, sizeof(void*)*37 + 7, v___x_32_);
lean_ctor_set_uint8(v___x_38_, sizeof(void*)*37 + 8, v___x_32_);
return v___x_38_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp(void){
_start:
{
lean_object* v___x_39_; 
v___x_39_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__7, &lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__7);
return v___x_39_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__0(void){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; 
v___x_40_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__4, &lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp___closed__4);
v___x_41_ = l_Rat_neg(v___x_40_);
return v___x_41_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__1(void){
_start:
{
lean_object* v___x_42_; lean_object* v___x_43_; 
v___x_42_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__0, &lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__0);
v___x_43_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_width(v___x_42_);
return v___x_43_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__2(void){
_start:
{
lean_object* v___x_44_; lean_object* v___x_45_; 
v___x_44_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__1, &lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__1);
v___x_45_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_45_, 0, v___x_44_);
return v___x_45_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__3(void){
_start:
{
lean_object* v___x_46_; lean_object* v___x_47_; lean_object* v___x_48_; 
v___x_46_ = lean_box(0);
v___x_47_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__2, &lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__2);
v___x_48_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_48_, 0, v___x_47_);
lean_ctor_set(v___x_48_, 1, v___x_46_);
lean_ctor_set(v___x_48_, 2, v___x_47_);
return v___x_48_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__4(void){
_start:
{
lean_object* v___x_49_; lean_object* v___x_50_; 
v___x_49_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__3, &lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__3);
v___x_50_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_50_, 0, v___x_49_);
return v___x_50_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP(void){
_start:
{
lean_object* v___x_51_; 
v___x_51_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__4, &lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP___closed__4);
return v___x_51_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GrownBridge(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link4(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_WitnessNet(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_WitnessGrown(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GrownBridge(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Link4(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_WitnessNet(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp = _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_GrownWitness_headOp);
lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP = _init_lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_GrownWitness_headP);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
