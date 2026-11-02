// Lean compiler output
// Module: TensorEngine.Proofs.ActLower.Check
// Imports: public import Init public meta import Init public import Mathlib.Basic.Real.Basic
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
lean_object* lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(lean_object*);
lean_object* lean_nat_to_int(lean_object*);
lean_object* l_Repr_addAppParen(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* l_Rat_mul(lean_object*, lean_object*);
lean_object* l_Rat_add(lean_object*, lean_object*);
uint8_t l_Rat_instDecidableLe(lean_object*, lean_object*);
lean_object* l_Rat_sub(lean_object*, lean_object*);
uint8_t l_Rat_blt(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_ctorIdx(uint8_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_ctorElim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_ctorElim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_ctorElim(lean_object*, lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_tanhSq_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_tanhSq_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_tanhSq_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_tanhSq_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_siluSq_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_siluSq_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_siluSq_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_siluSq_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidSq_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidSq_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidSq_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidSq_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_reluD_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_reluD_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_reluD_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_reluD_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_tanhD_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_tanhD_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_tanhD_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_tanhD_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidD_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidD_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidD_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidD_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_siluD_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_siluD_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_siluD_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_siluD_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_geluSq_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_geluSq_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_geluSq_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_geluSq_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_geluD_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_geluD_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_geluD_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_geluD_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_ActLower_Moment_ofNat(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_ofNat___boxed(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_ActLower_instDecidableEqMoment(uint8_t, uint8_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_instDecidableEqMoment___boxed(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 36, .m_capacity = 36, .m_length = 35, .m_data = "TensorEngine.ActLower.Moment.tanhSq"};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 36, .m_capacity = 36, .m_length = 35, .m_data = "TensorEngine.ActLower.Moment.siluSq"};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 39, .m_capacity = 39, .m_length = 38, .m_data = "TensorEngine.ActLower.Moment.sigmoidSq"};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 35, .m_capacity = 35, .m_length = 34, .m_data = "TensorEngine.ActLower.Moment.reluD"};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 35, .m_capacity = 35, .m_length = 34, .m_data = "TensorEngine.ActLower.Moment.tanhD"};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__8_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 38, .m_capacity = 38, .m_length = 37, .m_data = "TensorEngine.ActLower.Moment.sigmoidD"};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__10_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 35, .m_capacity = 35, .m_length = 34, .m_data = "TensorEngine.ActLower.Moment.siluD"};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__12_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 36, .m_capacity = 36, .m_length = 35, .m_data = "TensorEngine.ActLower.Moment.geluSq"};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__14_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__15_value;
static const lean_string_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 35, .m_capacity = 35, .m_length = 34, .m_data = "TensorEngine.ActLower.Moment.geluD"};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__16_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__17_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr(uint8_t, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_ActLower_instReprMoment___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment___closed__0_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment = (const lean_object*)&lp_TensorEngine_TensorEngine_ActLower_instReprMoment___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__9;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_ActLower_bracketOk(uint8_t, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_bracketOk___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_ctorIdx(uint8_t v_x_1_){
_start:
{
switch(v_x_1_)
{
case 0:
{
lean_object* v___x_2_; 
v___x_2_ = lean_unsigned_to_nat(0u);
return v___x_2_;
}
case 1:
{
lean_object* v___x_3_; 
v___x_3_ = lean_unsigned_to_nat(1u);
return v___x_3_;
}
case 2:
{
lean_object* v___x_4_; 
v___x_4_ = lean_unsigned_to_nat(2u);
return v___x_4_;
}
case 3:
{
lean_object* v___x_5_; 
v___x_5_ = lean_unsigned_to_nat(3u);
return v___x_5_;
}
case 4:
{
lean_object* v___x_6_; 
v___x_6_ = lean_unsigned_to_nat(4u);
return v___x_6_;
}
case 5:
{
lean_object* v___x_7_; 
v___x_7_ = lean_unsigned_to_nat(5u);
return v___x_7_;
}
case 6:
{
lean_object* v___x_8_; 
v___x_8_ = lean_unsigned_to_nat(6u);
return v___x_8_;
}
case 7:
{
lean_object* v___x_9_; 
v___x_9_ = lean_unsigned_to_nat(7u);
return v___x_9_;
}
default: 
{
lean_object* v___x_10_; 
v___x_10_ = lean_unsigned_to_nat(8u);
return v___x_10_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_ctorIdx___boxed(lean_object* v_x_11_){
_start:
{
uint8_t v_x_boxed_12_; lean_object* v_res_13_; 
v_x_boxed_12_ = lean_unbox(v_x_11_);
v_res_13_ = lp_TensorEngine_TensorEngine_ActLower_Moment_ctorIdx(v_x_boxed_12_);
return v_res_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_ctorElim___redArg(lean_object* v_k_14_){
_start:
{
lean_inc(v_k_14_);
return v_k_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_ctorElim___redArg___boxed(lean_object* v_k_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_ActLower_Moment_ctorElim___redArg(v_k_15_);
lean_dec(v_k_15_);
return v_res_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_ctorElim(lean_object* v_motive_17_, lean_object* v_ctorIdx_18_, uint8_t v_t_19_, lean_object* v_h_20_, lean_object* v_k_21_){
_start:
{
lean_inc(v_k_21_);
return v_k_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_ctorElim___boxed(lean_object* v_motive_22_, lean_object* v_ctorIdx_23_, lean_object* v_t_24_, lean_object* v_h_25_, lean_object* v_k_26_){
_start:
{
uint8_t v_t_boxed_27_; lean_object* v_res_28_; 
v_t_boxed_27_ = lean_unbox(v_t_24_);
v_res_28_ = lp_TensorEngine_TensorEngine_ActLower_Moment_ctorElim(v_motive_22_, v_ctorIdx_23_, v_t_boxed_27_, v_h_25_, v_k_26_);
lean_dec(v_k_26_);
lean_dec(v_ctorIdx_23_);
return v_res_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_tanhSq_elim___redArg(lean_object* v_tanhSq_29_){
_start:
{
lean_inc(v_tanhSq_29_);
return v_tanhSq_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_tanhSq_elim___redArg___boxed(lean_object* v_tanhSq_30_){
_start:
{
lean_object* v_res_31_; 
v_res_31_ = lp_TensorEngine_TensorEngine_ActLower_Moment_tanhSq_elim___redArg(v_tanhSq_30_);
lean_dec(v_tanhSq_30_);
return v_res_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_tanhSq_elim(lean_object* v_motive_32_, uint8_t v_t_33_, lean_object* v_h_34_, lean_object* v_tanhSq_35_){
_start:
{
lean_inc(v_tanhSq_35_);
return v_tanhSq_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_tanhSq_elim___boxed(lean_object* v_motive_36_, lean_object* v_t_37_, lean_object* v_h_38_, lean_object* v_tanhSq_39_){
_start:
{
uint8_t v_t_boxed_40_; lean_object* v_res_41_; 
v_t_boxed_40_ = lean_unbox(v_t_37_);
v_res_41_ = lp_TensorEngine_TensorEngine_ActLower_Moment_tanhSq_elim(v_motive_36_, v_t_boxed_40_, v_h_38_, v_tanhSq_39_);
lean_dec(v_tanhSq_39_);
return v_res_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_siluSq_elim___redArg(lean_object* v_siluSq_42_){
_start:
{
lean_inc(v_siluSq_42_);
return v_siluSq_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_siluSq_elim___redArg___boxed(lean_object* v_siluSq_43_){
_start:
{
lean_object* v_res_44_; 
v_res_44_ = lp_TensorEngine_TensorEngine_ActLower_Moment_siluSq_elim___redArg(v_siluSq_43_);
lean_dec(v_siluSq_43_);
return v_res_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_siluSq_elim(lean_object* v_motive_45_, uint8_t v_t_46_, lean_object* v_h_47_, lean_object* v_siluSq_48_){
_start:
{
lean_inc(v_siluSq_48_);
return v_siluSq_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_siluSq_elim___boxed(lean_object* v_motive_49_, lean_object* v_t_50_, lean_object* v_h_51_, lean_object* v_siluSq_52_){
_start:
{
uint8_t v_t_boxed_53_; lean_object* v_res_54_; 
v_t_boxed_53_ = lean_unbox(v_t_50_);
v_res_54_ = lp_TensorEngine_TensorEngine_ActLower_Moment_siluSq_elim(v_motive_49_, v_t_boxed_53_, v_h_51_, v_siluSq_52_);
lean_dec(v_siluSq_52_);
return v_res_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidSq_elim___redArg(lean_object* v_sigmoidSq_55_){
_start:
{
lean_inc(v_sigmoidSq_55_);
return v_sigmoidSq_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidSq_elim___redArg___boxed(lean_object* v_sigmoidSq_56_){
_start:
{
lean_object* v_res_57_; 
v_res_57_ = lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidSq_elim___redArg(v_sigmoidSq_56_);
lean_dec(v_sigmoidSq_56_);
return v_res_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidSq_elim(lean_object* v_motive_58_, uint8_t v_t_59_, lean_object* v_h_60_, lean_object* v_sigmoidSq_61_){
_start:
{
lean_inc(v_sigmoidSq_61_);
return v_sigmoidSq_61_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidSq_elim___boxed(lean_object* v_motive_62_, lean_object* v_t_63_, lean_object* v_h_64_, lean_object* v_sigmoidSq_65_){
_start:
{
uint8_t v_t_boxed_66_; lean_object* v_res_67_; 
v_t_boxed_66_ = lean_unbox(v_t_63_);
v_res_67_ = lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidSq_elim(v_motive_62_, v_t_boxed_66_, v_h_64_, v_sigmoidSq_65_);
lean_dec(v_sigmoidSq_65_);
return v_res_67_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_reluD_elim___redArg(lean_object* v_reluD_68_){
_start:
{
lean_inc(v_reluD_68_);
return v_reluD_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_reluD_elim___redArg___boxed(lean_object* v_reluD_69_){
_start:
{
lean_object* v_res_70_; 
v_res_70_ = lp_TensorEngine_TensorEngine_ActLower_Moment_reluD_elim___redArg(v_reluD_69_);
lean_dec(v_reluD_69_);
return v_res_70_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_reluD_elim(lean_object* v_motive_71_, uint8_t v_t_72_, lean_object* v_h_73_, lean_object* v_reluD_74_){
_start:
{
lean_inc(v_reluD_74_);
return v_reluD_74_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_reluD_elim___boxed(lean_object* v_motive_75_, lean_object* v_t_76_, lean_object* v_h_77_, lean_object* v_reluD_78_){
_start:
{
uint8_t v_t_boxed_79_; lean_object* v_res_80_; 
v_t_boxed_79_ = lean_unbox(v_t_76_);
v_res_80_ = lp_TensorEngine_TensorEngine_ActLower_Moment_reluD_elim(v_motive_75_, v_t_boxed_79_, v_h_77_, v_reluD_78_);
lean_dec(v_reluD_78_);
return v_res_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_tanhD_elim___redArg(lean_object* v_tanhD_81_){
_start:
{
lean_inc(v_tanhD_81_);
return v_tanhD_81_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_tanhD_elim___redArg___boxed(lean_object* v_tanhD_82_){
_start:
{
lean_object* v_res_83_; 
v_res_83_ = lp_TensorEngine_TensorEngine_ActLower_Moment_tanhD_elim___redArg(v_tanhD_82_);
lean_dec(v_tanhD_82_);
return v_res_83_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_tanhD_elim(lean_object* v_motive_84_, uint8_t v_t_85_, lean_object* v_h_86_, lean_object* v_tanhD_87_){
_start:
{
lean_inc(v_tanhD_87_);
return v_tanhD_87_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_tanhD_elim___boxed(lean_object* v_motive_88_, lean_object* v_t_89_, lean_object* v_h_90_, lean_object* v_tanhD_91_){
_start:
{
uint8_t v_t_boxed_92_; lean_object* v_res_93_; 
v_t_boxed_92_ = lean_unbox(v_t_89_);
v_res_93_ = lp_TensorEngine_TensorEngine_ActLower_Moment_tanhD_elim(v_motive_88_, v_t_boxed_92_, v_h_90_, v_tanhD_91_);
lean_dec(v_tanhD_91_);
return v_res_93_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidD_elim___redArg(lean_object* v_sigmoidD_94_){
_start:
{
lean_inc(v_sigmoidD_94_);
return v_sigmoidD_94_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidD_elim___redArg___boxed(lean_object* v_sigmoidD_95_){
_start:
{
lean_object* v_res_96_; 
v_res_96_ = lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidD_elim___redArg(v_sigmoidD_95_);
lean_dec(v_sigmoidD_95_);
return v_res_96_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidD_elim(lean_object* v_motive_97_, uint8_t v_t_98_, lean_object* v_h_99_, lean_object* v_sigmoidD_100_){
_start:
{
lean_inc(v_sigmoidD_100_);
return v_sigmoidD_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidD_elim___boxed(lean_object* v_motive_101_, lean_object* v_t_102_, lean_object* v_h_103_, lean_object* v_sigmoidD_104_){
_start:
{
uint8_t v_t_boxed_105_; lean_object* v_res_106_; 
v_t_boxed_105_ = lean_unbox(v_t_102_);
v_res_106_ = lp_TensorEngine_TensorEngine_ActLower_Moment_sigmoidD_elim(v_motive_101_, v_t_boxed_105_, v_h_103_, v_sigmoidD_104_);
lean_dec(v_sigmoidD_104_);
return v_res_106_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_siluD_elim___redArg(lean_object* v_siluD_107_){
_start:
{
lean_inc(v_siluD_107_);
return v_siluD_107_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_siluD_elim___redArg___boxed(lean_object* v_siluD_108_){
_start:
{
lean_object* v_res_109_; 
v_res_109_ = lp_TensorEngine_TensorEngine_ActLower_Moment_siluD_elim___redArg(v_siluD_108_);
lean_dec(v_siluD_108_);
return v_res_109_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_siluD_elim(lean_object* v_motive_110_, uint8_t v_t_111_, lean_object* v_h_112_, lean_object* v_siluD_113_){
_start:
{
lean_inc(v_siluD_113_);
return v_siluD_113_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_siluD_elim___boxed(lean_object* v_motive_114_, lean_object* v_t_115_, lean_object* v_h_116_, lean_object* v_siluD_117_){
_start:
{
uint8_t v_t_boxed_118_; lean_object* v_res_119_; 
v_t_boxed_118_ = lean_unbox(v_t_115_);
v_res_119_ = lp_TensorEngine_TensorEngine_ActLower_Moment_siluD_elim(v_motive_114_, v_t_boxed_118_, v_h_116_, v_siluD_117_);
lean_dec(v_siluD_117_);
return v_res_119_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_geluSq_elim___redArg(lean_object* v_geluSq_120_){
_start:
{
lean_inc(v_geluSq_120_);
return v_geluSq_120_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_geluSq_elim___redArg___boxed(lean_object* v_geluSq_121_){
_start:
{
lean_object* v_res_122_; 
v_res_122_ = lp_TensorEngine_TensorEngine_ActLower_Moment_geluSq_elim___redArg(v_geluSq_121_);
lean_dec(v_geluSq_121_);
return v_res_122_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_geluSq_elim(lean_object* v_motive_123_, uint8_t v_t_124_, lean_object* v_h_125_, lean_object* v_geluSq_126_){
_start:
{
lean_inc(v_geluSq_126_);
return v_geluSq_126_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_geluSq_elim___boxed(lean_object* v_motive_127_, lean_object* v_t_128_, lean_object* v_h_129_, lean_object* v_geluSq_130_){
_start:
{
uint8_t v_t_boxed_131_; lean_object* v_res_132_; 
v_t_boxed_131_ = lean_unbox(v_t_128_);
v_res_132_ = lp_TensorEngine_TensorEngine_ActLower_Moment_geluSq_elim(v_motive_127_, v_t_boxed_131_, v_h_129_, v_geluSq_130_);
lean_dec(v_geluSq_130_);
return v_res_132_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_geluD_elim___redArg(lean_object* v_geluD_133_){
_start:
{
lean_inc(v_geluD_133_);
return v_geluD_133_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_geluD_elim___redArg___boxed(lean_object* v_geluD_134_){
_start:
{
lean_object* v_res_135_; 
v_res_135_ = lp_TensorEngine_TensorEngine_ActLower_Moment_geluD_elim___redArg(v_geluD_134_);
lean_dec(v_geluD_134_);
return v_res_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_geluD_elim(lean_object* v_motive_136_, uint8_t v_t_137_, lean_object* v_h_138_, lean_object* v_geluD_139_){
_start:
{
lean_inc(v_geluD_139_);
return v_geluD_139_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_geluD_elim___boxed(lean_object* v_motive_140_, lean_object* v_t_141_, lean_object* v_h_142_, lean_object* v_geluD_143_){
_start:
{
uint8_t v_t_boxed_144_; lean_object* v_res_145_; 
v_t_boxed_144_ = lean_unbox(v_t_141_);
v_res_145_ = lp_TensorEngine_TensorEngine_ActLower_Moment_geluD_elim(v_motive_140_, v_t_boxed_144_, v_h_142_, v_geluD_143_);
lean_dec(v_geluD_143_);
return v_res_145_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_ActLower_Moment_ofNat(lean_object* v_n_146_){
_start:
{
lean_object* v___x_147_; uint8_t v___x_148_; 
v___x_147_ = lean_unsigned_to_nat(3u);
v___x_148_ = lean_nat_dec_le(v_n_146_, v___x_147_);
if (v___x_148_ == 0)
{
lean_object* v___x_149_; uint8_t v___x_150_; 
v___x_149_ = lean_unsigned_to_nat(5u);
v___x_150_ = lean_nat_dec_le(v_n_146_, v___x_149_);
if (v___x_150_ == 0)
{
lean_object* v___x_151_; uint8_t v___x_152_; 
v___x_151_ = lean_unsigned_to_nat(6u);
v___x_152_ = lean_nat_dec_le(v_n_146_, v___x_151_);
if (v___x_152_ == 0)
{
lean_object* v___x_153_; uint8_t v___x_154_; 
v___x_153_ = lean_unsigned_to_nat(7u);
v___x_154_ = lean_nat_dec_le(v_n_146_, v___x_153_);
if (v___x_154_ == 0)
{
uint8_t v___x_155_; 
v___x_155_ = 8;
return v___x_155_;
}
else
{
uint8_t v___x_156_; 
v___x_156_ = 7;
return v___x_156_;
}
}
else
{
uint8_t v___x_157_; 
v___x_157_ = 6;
return v___x_157_;
}
}
else
{
lean_object* v___x_158_; uint8_t v___x_159_; 
v___x_158_ = lean_unsigned_to_nat(4u);
v___x_159_ = lean_nat_dec_le(v_n_146_, v___x_158_);
if (v___x_159_ == 0)
{
uint8_t v___x_160_; 
v___x_160_ = 5;
return v___x_160_;
}
else
{
uint8_t v___x_161_; 
v___x_161_ = 4;
return v___x_161_;
}
}
}
else
{
lean_object* v___x_162_; uint8_t v___x_163_; 
v___x_162_ = lean_unsigned_to_nat(1u);
v___x_163_ = lean_nat_dec_le(v_n_146_, v___x_162_);
if (v___x_163_ == 0)
{
lean_object* v___x_164_; uint8_t v___x_165_; 
v___x_164_ = lean_unsigned_to_nat(2u);
v___x_165_ = lean_nat_dec_le(v_n_146_, v___x_164_);
if (v___x_165_ == 0)
{
uint8_t v___x_166_; 
v___x_166_ = 3;
return v___x_166_;
}
else
{
uint8_t v___x_167_; 
v___x_167_ = 2;
return v___x_167_;
}
}
else
{
lean_object* v___x_168_; uint8_t v___x_169_; 
v___x_168_ = lean_unsigned_to_nat(0u);
v___x_169_ = lean_nat_dec_le(v_n_146_, v___x_168_);
if (v___x_169_ == 0)
{
uint8_t v___x_170_; 
v___x_170_ = 1;
return v___x_170_;
}
else
{
uint8_t v___x_171_; 
v___x_171_ = 0;
return v___x_171_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_Moment_ofNat___boxed(lean_object* v_n_172_){
_start:
{
uint8_t v_res_173_; lean_object* v_r_174_; 
v_res_173_ = lp_TensorEngine_TensorEngine_ActLower_Moment_ofNat(v_n_172_);
lean_dec(v_n_172_);
v_r_174_ = lean_box(v_res_173_);
return v_r_174_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_ActLower_instDecidableEqMoment(uint8_t v_x_175_, uint8_t v_y_176_){
_start:
{
lean_object* v___x_177_; lean_object* v___x_178_; uint8_t v___x_179_; 
v___x_177_ = lp_TensorEngine_TensorEngine_ActLower_Moment_ctorIdx(v_x_175_);
v___x_178_ = lp_TensorEngine_TensorEngine_ActLower_Moment_ctorIdx(v_y_176_);
v___x_179_ = lean_nat_dec_eq(v___x_177_, v___x_178_);
lean_dec(v___x_178_);
lean_dec(v___x_177_);
return v___x_179_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_instDecidableEqMoment___boxed(lean_object* v_x_180_, lean_object* v_y_181_){
_start:
{
uint8_t v_x_13__boxed_182_; uint8_t v_y_14__boxed_183_; uint8_t v_res_184_; lean_object* v_r_185_; 
v_x_13__boxed_182_ = lean_unbox(v_x_180_);
v_y_14__boxed_183_ = lean_unbox(v_y_181_);
v_res_184_ = lp_TensorEngine_TensorEngine_ActLower_instDecidableEqMoment(v_x_13__boxed_182_, v_y_14__boxed_183_);
v_r_185_ = lean_box(v_res_184_);
return v_r_185_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18(void){
_start:
{
lean_object* v___x_213_; lean_object* v___x_214_; 
v___x_213_ = lean_unsigned_to_nat(2u);
v___x_214_ = lean_nat_to_int(v___x_213_);
return v___x_214_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19(void){
_start:
{
lean_object* v___x_215_; lean_object* v___x_216_; 
v___x_215_ = lean_unsigned_to_nat(1u);
v___x_216_ = lean_nat_to_int(v___x_215_);
return v___x_216_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr(uint8_t v_x_217_, lean_object* v_prec_218_){
_start:
{
lean_object* v___y_220_; lean_object* v___y_227_; lean_object* v___y_234_; lean_object* v___y_241_; lean_object* v___y_248_; lean_object* v___y_255_; lean_object* v___y_262_; lean_object* v___y_269_; lean_object* v___y_276_; 
switch(v_x_217_)
{
case 0:
{
lean_object* v___x_282_; uint8_t v___x_283_; 
v___x_282_ = lean_unsigned_to_nat(1024u);
v___x_283_ = lean_nat_dec_le(v___x_282_, v_prec_218_);
if (v___x_283_ == 0)
{
lean_object* v___x_284_; 
v___x_284_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18);
v___y_220_ = v___x_284_;
goto v___jp_219_;
}
else
{
lean_object* v___x_285_; 
v___x_285_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19);
v___y_220_ = v___x_285_;
goto v___jp_219_;
}
}
case 1:
{
lean_object* v___x_286_; uint8_t v___x_287_; 
v___x_286_ = lean_unsigned_to_nat(1024u);
v___x_287_ = lean_nat_dec_le(v___x_286_, v_prec_218_);
if (v___x_287_ == 0)
{
lean_object* v___x_288_; 
v___x_288_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18);
v___y_227_ = v___x_288_;
goto v___jp_226_;
}
else
{
lean_object* v___x_289_; 
v___x_289_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19);
v___y_227_ = v___x_289_;
goto v___jp_226_;
}
}
case 2:
{
lean_object* v___x_290_; uint8_t v___x_291_; 
v___x_290_ = lean_unsigned_to_nat(1024u);
v___x_291_ = lean_nat_dec_le(v___x_290_, v_prec_218_);
if (v___x_291_ == 0)
{
lean_object* v___x_292_; 
v___x_292_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18);
v___y_234_ = v___x_292_;
goto v___jp_233_;
}
else
{
lean_object* v___x_293_; 
v___x_293_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19);
v___y_234_ = v___x_293_;
goto v___jp_233_;
}
}
case 3:
{
lean_object* v___x_294_; uint8_t v___x_295_; 
v___x_294_ = lean_unsigned_to_nat(1024u);
v___x_295_ = lean_nat_dec_le(v___x_294_, v_prec_218_);
if (v___x_295_ == 0)
{
lean_object* v___x_296_; 
v___x_296_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18);
v___y_241_ = v___x_296_;
goto v___jp_240_;
}
else
{
lean_object* v___x_297_; 
v___x_297_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19);
v___y_241_ = v___x_297_;
goto v___jp_240_;
}
}
case 4:
{
lean_object* v___x_298_; uint8_t v___x_299_; 
v___x_298_ = lean_unsigned_to_nat(1024u);
v___x_299_ = lean_nat_dec_le(v___x_298_, v_prec_218_);
if (v___x_299_ == 0)
{
lean_object* v___x_300_; 
v___x_300_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18);
v___y_248_ = v___x_300_;
goto v___jp_247_;
}
else
{
lean_object* v___x_301_; 
v___x_301_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19);
v___y_248_ = v___x_301_;
goto v___jp_247_;
}
}
case 5:
{
lean_object* v___x_302_; uint8_t v___x_303_; 
v___x_302_ = lean_unsigned_to_nat(1024u);
v___x_303_ = lean_nat_dec_le(v___x_302_, v_prec_218_);
if (v___x_303_ == 0)
{
lean_object* v___x_304_; 
v___x_304_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18);
v___y_255_ = v___x_304_;
goto v___jp_254_;
}
else
{
lean_object* v___x_305_; 
v___x_305_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19);
v___y_255_ = v___x_305_;
goto v___jp_254_;
}
}
case 6:
{
lean_object* v___x_306_; uint8_t v___x_307_; 
v___x_306_ = lean_unsigned_to_nat(1024u);
v___x_307_ = lean_nat_dec_le(v___x_306_, v_prec_218_);
if (v___x_307_ == 0)
{
lean_object* v___x_308_; 
v___x_308_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18);
v___y_262_ = v___x_308_;
goto v___jp_261_;
}
else
{
lean_object* v___x_309_; 
v___x_309_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19);
v___y_262_ = v___x_309_;
goto v___jp_261_;
}
}
case 7:
{
lean_object* v___x_310_; uint8_t v___x_311_; 
v___x_310_ = lean_unsigned_to_nat(1024u);
v___x_311_ = lean_nat_dec_le(v___x_310_, v_prec_218_);
if (v___x_311_ == 0)
{
lean_object* v___x_312_; 
v___x_312_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18);
v___y_269_ = v___x_312_;
goto v___jp_268_;
}
else
{
lean_object* v___x_313_; 
v___x_313_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19);
v___y_269_ = v___x_313_;
goto v___jp_268_;
}
}
default: 
{
lean_object* v___x_314_; uint8_t v___x_315_; 
v___x_314_ = lean_unsigned_to_nat(1024u);
v___x_315_ = lean_nat_dec_le(v___x_314_, v_prec_218_);
if (v___x_315_ == 0)
{
lean_object* v___x_316_; 
v___x_316_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__18);
v___y_276_ = v___x_316_;
goto v___jp_275_;
}
else
{
lean_object* v___x_317_; 
v___x_317_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19, &lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19_once, _init_lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__19);
v___y_276_ = v___x_317_;
goto v___jp_275_;
}
}
}
v___jp_219_:
{
lean_object* v___x_221_; lean_object* v___x_222_; uint8_t v___x_223_; lean_object* v___x_224_; lean_object* v___x_225_; 
v___x_221_ = ((lean_object*)(lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__1));
lean_inc(v___y_220_);
v___x_222_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_222_, 0, v___y_220_);
lean_ctor_set(v___x_222_, 1, v___x_221_);
v___x_223_ = 0;
v___x_224_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_224_, 0, v___x_222_);
lean_ctor_set_uint8(v___x_224_, sizeof(void*)*1, v___x_223_);
v___x_225_ = l_Repr_addAppParen(v___x_224_, v_prec_218_);
return v___x_225_;
}
v___jp_226_:
{
lean_object* v___x_228_; lean_object* v___x_229_; uint8_t v___x_230_; lean_object* v___x_231_; lean_object* v___x_232_; 
v___x_228_ = ((lean_object*)(lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__3));
lean_inc(v___y_227_);
v___x_229_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_229_, 0, v___y_227_);
lean_ctor_set(v___x_229_, 1, v___x_228_);
v___x_230_ = 0;
v___x_231_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_231_, 0, v___x_229_);
lean_ctor_set_uint8(v___x_231_, sizeof(void*)*1, v___x_230_);
v___x_232_ = l_Repr_addAppParen(v___x_231_, v_prec_218_);
return v___x_232_;
}
v___jp_233_:
{
lean_object* v___x_235_; lean_object* v___x_236_; uint8_t v___x_237_; lean_object* v___x_238_; lean_object* v___x_239_; 
v___x_235_ = ((lean_object*)(lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__5));
lean_inc(v___y_234_);
v___x_236_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_236_, 0, v___y_234_);
lean_ctor_set(v___x_236_, 1, v___x_235_);
v___x_237_ = 0;
v___x_238_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_238_, 0, v___x_236_);
lean_ctor_set_uint8(v___x_238_, sizeof(void*)*1, v___x_237_);
v___x_239_ = l_Repr_addAppParen(v___x_238_, v_prec_218_);
return v___x_239_;
}
v___jp_240_:
{
lean_object* v___x_242_; lean_object* v___x_243_; uint8_t v___x_244_; lean_object* v___x_245_; lean_object* v___x_246_; 
v___x_242_ = ((lean_object*)(lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__7));
lean_inc(v___y_241_);
v___x_243_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_243_, 0, v___y_241_);
lean_ctor_set(v___x_243_, 1, v___x_242_);
v___x_244_ = 0;
v___x_245_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_245_, 0, v___x_243_);
lean_ctor_set_uint8(v___x_245_, sizeof(void*)*1, v___x_244_);
v___x_246_ = l_Repr_addAppParen(v___x_245_, v_prec_218_);
return v___x_246_;
}
v___jp_247_:
{
lean_object* v___x_249_; lean_object* v___x_250_; uint8_t v___x_251_; lean_object* v___x_252_; lean_object* v___x_253_; 
v___x_249_ = ((lean_object*)(lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__9));
lean_inc(v___y_248_);
v___x_250_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_250_, 0, v___y_248_);
lean_ctor_set(v___x_250_, 1, v___x_249_);
v___x_251_ = 0;
v___x_252_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_252_, 0, v___x_250_);
lean_ctor_set_uint8(v___x_252_, sizeof(void*)*1, v___x_251_);
v___x_253_ = l_Repr_addAppParen(v___x_252_, v_prec_218_);
return v___x_253_;
}
v___jp_254_:
{
lean_object* v___x_256_; lean_object* v___x_257_; uint8_t v___x_258_; lean_object* v___x_259_; lean_object* v___x_260_; 
v___x_256_ = ((lean_object*)(lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__11));
lean_inc(v___y_255_);
v___x_257_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_257_, 0, v___y_255_);
lean_ctor_set(v___x_257_, 1, v___x_256_);
v___x_258_ = 0;
v___x_259_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_259_, 0, v___x_257_);
lean_ctor_set_uint8(v___x_259_, sizeof(void*)*1, v___x_258_);
v___x_260_ = l_Repr_addAppParen(v___x_259_, v_prec_218_);
return v___x_260_;
}
v___jp_261_:
{
lean_object* v___x_263_; lean_object* v___x_264_; uint8_t v___x_265_; lean_object* v___x_266_; lean_object* v___x_267_; 
v___x_263_ = ((lean_object*)(lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__13));
lean_inc(v___y_262_);
v___x_264_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_264_, 0, v___y_262_);
lean_ctor_set(v___x_264_, 1, v___x_263_);
v___x_265_ = 0;
v___x_266_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_266_, 0, v___x_264_);
lean_ctor_set_uint8(v___x_266_, sizeof(void*)*1, v___x_265_);
v___x_267_ = l_Repr_addAppParen(v___x_266_, v_prec_218_);
return v___x_267_;
}
v___jp_268_:
{
lean_object* v___x_270_; lean_object* v___x_271_; uint8_t v___x_272_; lean_object* v___x_273_; lean_object* v___x_274_; 
v___x_270_ = ((lean_object*)(lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__15));
lean_inc(v___y_269_);
v___x_271_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_271_, 0, v___y_269_);
lean_ctor_set(v___x_271_, 1, v___x_270_);
v___x_272_ = 0;
v___x_273_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_273_, 0, v___x_271_);
lean_ctor_set_uint8(v___x_273_, sizeof(void*)*1, v___x_272_);
v___x_274_ = l_Repr_addAppParen(v___x_273_, v_prec_218_);
return v___x_274_;
}
v___jp_275_:
{
lean_object* v___x_277_; lean_object* v___x_278_; uint8_t v___x_279_; lean_object* v___x_280_; lean_object* v___x_281_; 
v___x_277_ = ((lean_object*)(lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___closed__17));
lean_inc(v___y_276_);
v___x_278_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_278_, 0, v___y_276_);
lean_ctor_set(v___x_278_, 1, v___x_277_);
v___x_279_ = 0;
v___x_280_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_280_, 0, v___x_278_);
lean_ctor_set_uint8(v___x_280_, sizeof(void*)*1, v___x_279_);
v___x_281_ = l_Repr_addAppParen(v___x_280_, v_prec_218_);
return v___x_281_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr___boxed(lean_object* v_x_318_, lean_object* v_prec_319_){
_start:
{
uint8_t v_x_513__boxed_320_; lean_object* v_res_321_; 
v_x_513__boxed_320_ = lean_unbox(v_x_318_);
v_res_321_ = lp_TensorEngine_TensorEngine_ActLower_instReprMoment_repr(v_x_513__boxed_320_, v_prec_319_);
lean_dec(v_prec_319_);
return v_res_321_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0(void){
_start:
{
lean_object* v___x_324_; lean_object* v___x_325_; 
v___x_324_ = lean_unsigned_to_nat(1u);
v___x_325_ = lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(v___x_324_);
return v___x_325_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__1(void){
_start:
{
lean_object* v___x_326_; lean_object* v___x_327_; 
v___x_326_ = lean_unsigned_to_nat(3u);
v___x_327_ = lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(v___x_326_);
return v___x_327_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2(void){
_start:
{
lean_object* v___x_328_; lean_object* v___x_329_; 
v___x_328_ = lean_unsigned_to_nat(2u);
v___x_329_ = lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(v___x_328_);
return v___x_329_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3(void){
_start:
{
lean_object* v___x_330_; lean_object* v___x_331_; 
v___x_330_ = lean_unsigned_to_nat(4u);
v___x_331_ = lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(v___x_330_);
return v___x_331_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4(void){
_start:
{
lean_object* v___x_332_; lean_object* v___x_333_; 
v___x_332_ = lean_unsigned_to_nat(0u);
v___x_333_ = lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(v___x_332_);
return v___x_333_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__5(void){
_start:
{
lean_object* v___x_334_; lean_object* v___x_335_; 
v___x_334_ = lean_unsigned_to_nat(8u);
v___x_335_ = lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(v___x_334_);
return v___x_335_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__6(void){
_start:
{
lean_object* v___x_336_; lean_object* v___x_337_; 
v___x_336_ = lean_unsigned_to_nat(256u);
v___x_337_ = lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(v___x_336_);
return v___x_337_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__7(void){
_start:
{
lean_object* v___x_338_; lean_object* v___x_339_; 
v___x_338_ = lean_unsigned_to_nat(9u);
v___x_339_ = lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(v___x_338_);
return v___x_339_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__8(void){
_start:
{
lean_object* v___x_340_; lean_object* v___x_341_; 
v___x_340_ = lean_unsigned_to_nat(13u);
v___x_341_ = lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(v___x_340_);
return v___x_341_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__9(void){
_start:
{
lean_object* v___x_342_; lean_object* v___x_343_; 
v___x_342_ = lean_unsigned_to_nat(16u);
v___x_343_ = lp_mathlib_Nat_cast___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__1(v___x_342_);
return v___x_343_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_ActLower_bracketOk(uint8_t v_x_344_, lean_object* v_x_345_, lean_object* v_x_346_, lean_object* v_x_347_, lean_object* v_x_348_){
_start:
{
uint8_t v___y_350_; uint8_t v___y_366_; uint8_t v___y_386_; uint8_t v___y_394_; uint8_t v___y_405_; uint8_t v___y_416_; uint8_t v___y_428_; uint8_t v___y_439_; uint8_t v___y_449_; uint8_t v___y_459_; 
switch(v_x_344_)
{
case 0:
{
uint8_t v___x_466_; lean_object* v___x_467_; uint8_t v___x_468_; 
lean_inc_ref(v_x_346_);
lean_inc_ref_n(v_x_345_, 2);
v___x_466_ = l_Rat_instDecidableLe(v_x_345_, v_x_346_);
v___x_467_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4);
v___x_468_ = l_Rat_instDecidableLe(v___x_467_, v_x_345_);
if (v___x_468_ == 0)
{
v___y_350_ = v___x_468_;
goto v___jp_349_;
}
else
{
v___y_350_ = v___x_466_;
goto v___jp_349_;
}
}
case 2:
{
uint8_t v___x_469_; lean_object* v___x_470_; uint8_t v___x_471_; 
lean_inc_ref(v_x_346_);
lean_inc_ref_n(v_x_345_, 2);
v___x_469_ = l_Rat_instDecidableLe(v_x_345_, v_x_346_);
v___x_470_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4);
v___x_471_ = l_Rat_instDecidableLe(v___x_470_, v_x_345_);
if (v___x_471_ == 0)
{
v___y_366_ = v___x_471_;
goto v___jp_365_;
}
else
{
v___y_366_ = v___x_469_;
goto v___jp_365_;
}
}
case 3:
{
uint8_t v___x_472_; lean_object* v___x_473_; uint8_t v___x_474_; 
lean_inc_ref(v_x_345_);
v___x_472_ = l_Rat_instDecidableLe(v_x_345_, v_x_346_);
v___x_473_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4);
v___x_474_ = l_Rat_blt(v___x_473_, v_x_345_);
if (v___x_474_ == 0)
{
v___y_386_ = v___x_474_;
goto v___jp_385_;
}
else
{
v___y_386_ = v___x_472_;
goto v___jp_385_;
}
}
case 4:
{
uint8_t v___x_475_; lean_object* v___x_476_; uint8_t v___x_477_; 
lean_inc_ref(v_x_346_);
lean_inc_ref_n(v_x_345_, 2);
v___x_475_ = l_Rat_instDecidableLe(v_x_345_, v_x_346_);
v___x_476_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4);
v___x_477_ = l_Rat_instDecidableLe(v___x_476_, v_x_345_);
if (v___x_477_ == 0)
{
v___y_405_ = v___x_477_;
goto v___jp_404_;
}
else
{
v___y_405_ = v___x_475_;
goto v___jp_404_;
}
}
case 5:
{
uint8_t v___x_478_; lean_object* v___x_479_; uint8_t v___x_480_; 
lean_inc_ref(v_x_346_);
lean_inc_ref_n(v_x_345_, 2);
v___x_478_ = l_Rat_instDecidableLe(v_x_345_, v_x_346_);
v___x_479_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4);
v___x_480_ = l_Rat_instDecidableLe(v___x_479_, v_x_345_);
if (v___x_480_ == 0)
{
v___y_428_ = v___x_480_;
goto v___jp_427_;
}
else
{
v___y_428_ = v___x_478_;
goto v___jp_427_;
}
}
case 6:
{
uint8_t v___x_481_; lean_object* v___x_482_; uint8_t v___x_483_; 
lean_inc_ref(v_x_345_);
v___x_481_ = l_Rat_instDecidableLe(v_x_345_, v_x_346_);
v___x_482_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4);
v___x_483_ = l_Rat_instDecidableLe(v___x_482_, v_x_345_);
if (v___x_483_ == 0)
{
v___y_439_ = v___x_483_;
goto v___jp_438_;
}
else
{
v___y_439_ = v___x_481_;
goto v___jp_438_;
}
}
case 8:
{
uint8_t v___x_484_; lean_object* v___x_485_; uint8_t v___x_486_; 
lean_inc_ref(v_x_345_);
v___x_484_ = l_Rat_instDecidableLe(v_x_345_, v_x_346_);
v___x_485_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4);
v___x_486_ = l_Rat_instDecidableLe(v___x_485_, v_x_345_);
if (v___x_486_ == 0)
{
v___y_449_ = v___x_486_;
goto v___jp_448_;
}
else
{
v___y_449_ = v___x_484_;
goto v___jp_448_;
}
}
default: 
{
uint8_t v___x_487_; lean_object* v___x_488_; uint8_t v___x_489_; 
lean_inc_ref(v_x_346_);
lean_inc_ref_n(v_x_345_, 2);
v___x_487_ = l_Rat_instDecidableLe(v_x_345_, v_x_346_);
v___x_488_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4);
v___x_489_ = l_Rat_instDecidableLe(v___x_488_, v_x_345_);
if (v___x_489_ == 0)
{
v___y_459_ = v___x_489_;
goto v___jp_458_;
}
else
{
v___y_459_ = v___x_487_;
goto v___jp_458_;
}
}
}
v___jp_349_:
{
if (v___y_350_ == 0)
{
lean_dec_ref(v_x_348_);
lean_dec_ref(v_x_347_);
lean_dec_ref(v_x_346_);
lean_dec_ref(v_x_345_);
return v___y_350_;
}
else
{
lean_object* v___x_351_; lean_object* v___x_352_; lean_object* v___x_353_; lean_object* v___x_354_; lean_object* v___x_355_; uint8_t v___x_356_; 
v___x_351_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0);
v___x_352_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__1, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__1_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__1);
lean_inc_ref(v_x_345_);
v___x_353_ = l_Rat_mul(v___x_352_, v_x_345_);
v___x_354_ = l_Rat_add(v___x_351_, v___x_353_);
v___x_355_ = l_Rat_mul(v_x_347_, v___x_354_);
lean_dec_ref(v_x_347_);
v___x_356_ = l_Rat_instDecidableLe(v___x_355_, v_x_345_);
if (v___x_356_ == 0)
{
lean_dec_ref(v_x_348_);
lean_dec_ref(v_x_346_);
return v___x_356_;
}
else
{
uint8_t v___x_357_; 
lean_inc_ref(v_x_348_);
v___x_357_ = l_Rat_instDecidableLe(v___x_351_, v_x_348_);
if (v___x_357_ == 0)
{
lean_object* v___x_358_; lean_object* v___x_359_; lean_object* v___x_360_; lean_object* v___x_361_; lean_object* v___x_362_; lean_object* v___x_363_; uint8_t v___x_364_; 
v___x_358_ = l_Rat_sub(v___x_351_, v_x_348_);
lean_inc_ref(v___x_358_);
v___x_359_ = l_Rat_mul(v___x_358_, v___x_358_);
lean_dec_ref(v___x_358_);
v___x_360_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2);
v___x_361_ = l_Rat_mul(v___x_360_, v_x_346_);
v___x_362_ = l_Rat_add(v___x_351_, v___x_361_);
v___x_363_ = l_Rat_mul(v___x_359_, v___x_362_);
lean_dec_ref(v___x_359_);
v___x_364_ = l_Rat_instDecidableLe(v___x_363_, v___x_351_);
return v___x_364_;
}
else
{
lean_dec_ref(v_x_348_);
lean_dec_ref(v_x_346_);
return v___x_357_;
}
}
}
}
v___jp_365_:
{
if (v___y_366_ == 0)
{
lean_dec_ref(v_x_348_);
lean_dec_ref(v_x_347_);
lean_dec_ref(v_x_346_);
lean_dec_ref(v_x_345_);
return v___y_366_;
}
else
{
lean_object* v___x_367_; lean_object* v___x_368_; lean_object* v___x_369_; lean_object* v___x_370_; lean_object* v___x_371_; lean_object* v___x_372_; lean_object* v___x_373_; lean_object* v___x_374_; uint8_t v___x_375_; 
v___x_367_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3);
v___x_368_ = l_Rat_mul(v___x_367_, v_x_347_);
v___x_369_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0);
v___x_370_ = l_Rat_sub(v___x_368_, v___x_369_);
v___x_371_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__1, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__1_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__1);
lean_inc_ref(v_x_345_);
v___x_372_ = l_Rat_mul(v___x_371_, v_x_345_);
v___x_373_ = l_Rat_add(v___x_367_, v___x_372_);
v___x_374_ = l_Rat_mul(v___x_370_, v___x_373_);
lean_dec_ref(v___x_370_);
v___x_375_ = l_Rat_instDecidableLe(v___x_374_, v_x_345_);
if (v___x_375_ == 0)
{
lean_dec_ref(v_x_348_);
lean_dec_ref(v_x_346_);
return v___x_375_;
}
else
{
lean_object* v___x_376_; lean_object* v___x_377_; uint8_t v___x_378_; 
v___x_376_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2);
v___x_377_ = l_Rat_mul(v___x_376_, v_x_348_);
lean_inc_ref(v___x_377_);
v___x_378_ = l_Rat_instDecidableLe(v___x_369_, v___x_377_);
if (v___x_378_ == 0)
{
lean_object* v___x_379_; lean_object* v___x_380_; lean_object* v___x_381_; lean_object* v___x_382_; lean_object* v___x_383_; uint8_t v___x_384_; 
v___x_379_ = l_Rat_sub(v___x_369_, v___x_377_);
lean_inc_ref(v___x_379_);
v___x_380_ = l_Rat_mul(v___x_379_, v___x_379_);
lean_dec_ref(v___x_379_);
v___x_381_ = l_Rat_mul(v___x_376_, v___x_380_);
v___x_382_ = l_Rat_add(v___x_376_, v_x_346_);
v___x_383_ = l_Rat_mul(v___x_381_, v___x_382_);
lean_dec_ref(v___x_381_);
v___x_384_ = l_Rat_instDecidableLe(v___x_383_, v___x_369_);
return v___x_384_;
}
else
{
lean_dec_ref(v___x_377_);
lean_dec_ref(v_x_346_);
return v___x_378_;
}
}
}
}
v___jp_385_:
{
if (v___y_386_ == 0)
{
lean_dec_ref(v_x_348_);
lean_dec_ref(v_x_347_);
return v___y_386_;
}
else
{
lean_object* v___x_387_; lean_object* v___x_388_; lean_object* v___x_389_; uint8_t v___x_390_; 
v___x_387_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2);
v___x_388_ = l_Rat_mul(v___x_387_, v_x_347_);
v___x_389_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0);
v___x_390_ = l_Rat_instDecidableLe(v___x_388_, v___x_389_);
if (v___x_390_ == 0)
{
lean_dec_ref(v_x_348_);
return v___x_390_;
}
else
{
lean_object* v___x_391_; uint8_t v___x_392_; 
v___x_391_ = l_Rat_mul(v___x_387_, v_x_348_);
v___x_392_ = l_Rat_instDecidableLe(v___x_389_, v___x_391_);
return v___x_392_;
}
}
}
v___jp_393_:
{
if (v___y_394_ == 0)
{
lean_dec_ref(v_x_348_);
lean_dec_ref(v_x_345_);
return v___y_394_;
}
else
{
lean_object* v___x_395_; lean_object* v___x_396_; lean_object* v___x_397_; lean_object* v___x_398_; lean_object* v___x_399_; lean_object* v___x_400_; lean_object* v___x_401_; lean_object* v___x_402_; uint8_t v___x_403_; 
v___x_395_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0);
v___x_396_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2);
lean_inc_ref(v_x_345_);
v___x_397_ = l_Rat_mul(v___x_396_, v_x_345_);
v___x_398_ = l_Rat_add(v___x_395_, v___x_397_);
v___x_399_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__1, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__1_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__1);
v___x_400_ = l_Rat_mul(v___x_399_, v_x_345_);
v___x_401_ = l_Rat_add(v___x_395_, v___x_400_);
v___x_402_ = l_Rat_mul(v_x_348_, v___x_401_);
lean_dec_ref(v_x_348_);
v___x_403_ = l_Rat_instDecidableLe(v___x_398_, v___x_402_);
return v___x_403_;
}
}
v___jp_404_:
{
if (v___y_405_ == 0)
{
lean_dec_ref(v_x_348_);
lean_dec_ref(v_x_347_);
lean_dec_ref(v_x_346_);
lean_dec_ref(v_x_345_);
return v___y_405_;
}
else
{
lean_object* v___x_406_; uint8_t v___x_407_; 
v___x_406_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4);
lean_inc_ref(v_x_347_);
v___x_407_ = l_Rat_instDecidableLe(v_x_347_, v___x_406_);
if (v___x_407_ == 0)
{
lean_object* v___x_408_; lean_object* v___x_409_; lean_object* v___x_410_; lean_object* v___x_411_; lean_object* v___x_412_; lean_object* v___x_413_; uint8_t v___x_414_; 
lean_inc_ref(v_x_347_);
v___x_408_ = l_Rat_mul(v_x_347_, v_x_347_);
lean_dec_ref(v_x_347_);
v___x_409_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0);
v___x_410_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3);
v___x_411_ = l_Rat_mul(v___x_410_, v_x_346_);
v___x_412_ = l_Rat_add(v___x_409_, v___x_411_);
v___x_413_ = l_Rat_mul(v___x_408_, v___x_412_);
lean_dec_ref(v___x_408_);
v___x_414_ = l_Rat_instDecidableLe(v___x_413_, v___x_409_);
v___y_394_ = v___x_414_;
goto v___jp_393_;
}
else
{
lean_dec_ref(v_x_347_);
lean_dec_ref(v_x_346_);
v___y_394_ = v___x_407_;
goto v___jp_393_;
}
}
}
v___jp_415_:
{
if (v___y_416_ == 0)
{
lean_dec_ref(v_x_348_);
lean_dec_ref(v_x_345_);
return v___y_416_;
}
else
{
lean_object* v___x_417_; lean_object* v___x_418_; lean_object* v___x_419_; lean_object* v___x_420_; lean_object* v___x_421_; lean_object* v___x_422_; lean_object* v___x_423_; lean_object* v___x_424_; lean_object* v___x_425_; uint8_t v___x_426_; 
v___x_417_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2);
lean_inc_ref(v_x_345_);
v___x_418_ = l_Rat_add(v___x_417_, v_x_345_);
v___x_419_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__5, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__5_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__5);
v___x_420_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3);
v___x_421_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__1, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__1_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__1);
v___x_422_ = l_Rat_mul(v___x_421_, v_x_345_);
v___x_423_ = l_Rat_add(v___x_420_, v___x_422_);
v___x_424_ = l_Rat_mul(v___x_419_, v___x_423_);
v___x_425_ = l_Rat_mul(v_x_348_, v___x_424_);
lean_dec_ref(v_x_348_);
v___x_426_ = l_Rat_instDecidableLe(v___x_418_, v___x_425_);
return v___x_426_;
}
}
v___jp_427_:
{
if (v___y_428_ == 0)
{
lean_dec_ref(v_x_348_);
lean_dec_ref(v_x_347_);
lean_dec_ref(v_x_346_);
lean_dec_ref(v_x_345_);
return v___y_428_;
}
else
{
lean_object* v___x_429_; uint8_t v___x_430_; 
v___x_429_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__4);
lean_inc_ref(v_x_347_);
v___x_430_ = l_Rat_instDecidableLe(v_x_347_, v___x_429_);
if (v___x_430_ == 0)
{
lean_object* v___x_431_; lean_object* v___x_432_; lean_object* v___x_433_; lean_object* v___x_434_; lean_object* v___x_435_; lean_object* v___x_436_; uint8_t v___x_437_; 
v___x_431_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__6, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__6_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__6);
lean_inc_ref(v_x_347_);
v___x_432_ = l_Rat_mul(v_x_347_, v_x_347_);
lean_dec_ref(v_x_347_);
v___x_433_ = l_Rat_mul(v___x_431_, v___x_432_);
v___x_434_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0);
v___x_435_ = l_Rat_add(v___x_434_, v_x_346_);
v___x_436_ = l_Rat_mul(v___x_433_, v___x_435_);
lean_dec_ref(v___x_433_);
v___x_437_ = l_Rat_instDecidableLe(v___x_436_, v___x_434_);
v___y_416_ = v___x_437_;
goto v___jp_415_;
}
else
{
lean_dec_ref(v_x_347_);
lean_dec_ref(v_x_346_);
v___y_416_ = v___x_430_;
goto v___jp_415_;
}
}
}
v___jp_438_:
{
if (v___y_439_ == 0)
{
lean_dec_ref(v_x_348_);
lean_dec_ref(v_x_347_);
return v___y_439_;
}
else
{
lean_object* v___x_440_; lean_object* v___x_441_; lean_object* v___x_442_; uint8_t v___x_443_; 
v___x_440_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__5, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__5_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__5);
v___x_441_ = l_Rat_mul(v___x_440_, v_x_347_);
v___x_442_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0);
v___x_443_ = l_Rat_instDecidableLe(v___x_441_, v___x_442_);
if (v___x_443_ == 0)
{
lean_dec_ref(v_x_348_);
return v___x_443_;
}
else
{
lean_object* v___x_444_; lean_object* v___x_445_; lean_object* v___x_446_; uint8_t v___x_447_; 
v___x_444_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__7, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__7_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__7);
v___x_445_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3);
v___x_446_ = l_Rat_mul(v___x_445_, v_x_348_);
v___x_447_ = l_Rat_instDecidableLe(v___x_444_, v___x_446_);
return v___x_447_;
}
}
}
v___jp_448_:
{
if (v___y_449_ == 0)
{
lean_dec_ref(v_x_348_);
lean_dec_ref(v_x_347_);
return v___y_449_;
}
else
{
lean_object* v___x_450_; lean_object* v___x_451_; lean_object* v___x_452_; uint8_t v___x_453_; 
v___x_450_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3);
v___x_451_ = l_Rat_mul(v___x_450_, v_x_347_);
v___x_452_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__0);
v___x_453_ = l_Rat_instDecidableLe(v___x_451_, v___x_452_);
if (v___x_453_ == 0)
{
lean_dec_ref(v_x_348_);
return v___x_453_;
}
else
{
lean_object* v___x_454_; lean_object* v___x_455_; lean_object* v___x_456_; uint8_t v___x_457_; 
v___x_454_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__8, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__8_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__8);
v___x_455_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__9, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__9_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__9);
v___x_456_ = l_Rat_mul(v___x_455_, v_x_348_);
v___x_457_ = l_Rat_instDecidableLe(v___x_454_, v___x_456_);
return v___x_457_;
}
}
}
v___jp_458_:
{
if (v___y_459_ == 0)
{
lean_dec_ref(v_x_348_);
lean_dec_ref(v_x_347_);
lean_dec_ref(v_x_346_);
lean_dec_ref(v_x_345_);
return v___y_459_;
}
else
{
lean_object* v___x_460_; lean_object* v___x_461_; uint8_t v___x_462_; 
v___x_460_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__3);
v___x_461_ = l_Rat_mul(v___x_460_, v_x_347_);
v___x_462_ = l_Rat_instDecidableLe(v___x_461_, v_x_345_);
if (v___x_462_ == 0)
{
lean_dec_ref(v_x_348_);
lean_dec_ref(v_x_346_);
return v___x_462_;
}
else
{
lean_object* v___x_463_; lean_object* v___x_464_; uint8_t v___x_465_; 
v___x_463_ = lean_obj_once(&lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2, &lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2_once, _init_lp_TensorEngine_TensorEngine_ActLower_bracketOk___closed__2);
v___x_464_ = l_Rat_mul(v___x_463_, v_x_348_);
v___x_465_ = l_Rat_instDecidableLe(v_x_346_, v___x_464_);
return v___x_465_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ActLower_bracketOk___boxed(lean_object* v_x_490_, lean_object* v_x_491_, lean_object* v_x_492_, lean_object* v_x_493_, lean_object* v_x_494_){
_start:
{
uint8_t v_x_2116__boxed_495_; uint8_t v_res_496_; lean_object* v_r_497_; 
v_x_2116__boxed_495_ = lean_unbox(v_x_490_);
v_res_496_ = lp_TensorEngine_TensorEngine_ActLower_bracketOk(v_x_2116__boxed_495_, v_x_491_, v_x_492_, v_x_493_, v_x_494_);
v_r_497_ = lean_box(v_res_496_);
return v_r_497_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Basic_Real_Basic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_ActLower_Check(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Basic_Real_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
