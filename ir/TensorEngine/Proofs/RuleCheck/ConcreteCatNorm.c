// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.ConcreteCatNorm
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.ConcreteNgpt public import TensorEngine.Proofs.RuleCheck.LowerConcat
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
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* l_Lean_Name_mkStr4(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
lean_object* l_Lean_mkAtom(lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
lean_object* l_Lean_Name_mkStr1(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_width(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Tactic"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "tacticSeq"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(212, 140, 85, 215, 241, 69, 7, 118)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__4_value;
static const lean_array_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "tacticSeq1Indented"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__7_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__7_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__7_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__7_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__7_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__7_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__6_value),LEAN_SCALAR_PTR_LITERAL(223, 90, 160, 238, 133, 180, 23, 239)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__8_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "tacticRfl"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__11_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__11_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__11_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__11_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__11_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__11_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__10_value),LEAN_SCALAR_PTR_LITERAL(201, 188, 173, 198, 169, 252, 183, 45)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "rfl"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__12_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__21;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__5_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__10;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__11_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__12_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__19;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_vals;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_CatNorm_lowerSet(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_lowerSet___boxed(lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__13(void){
_start:
{
lean_object* v___x_28_; lean_object* v___x_29_; 
v___x_28_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__12));
v___x_29_ = l_Lean_mkAtom(v___x_28_);
return v___x_29_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__14(void){
_start:
{
lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___x_32_; 
v___x_30_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__13, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__13);
v___x_31_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__5));
v___x_32_ = lean_array_push(v___x_31_, v___x_30_);
return v___x_32_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__15(void){
_start:
{
lean_object* v___x_33_; lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_33_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__14, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__14);
v___x_34_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__11));
v___x_35_ = lean_box(2);
v___x_36_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_36_, 0, v___x_35_);
lean_ctor_set(v___x_36_, 1, v___x_34_);
lean_ctor_set(v___x_36_, 2, v___x_33_);
return v___x_36_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__16(void){
_start:
{
lean_object* v___x_37_; lean_object* v___x_38_; lean_object* v___x_39_; 
v___x_37_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__15, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__15);
v___x_38_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__5));
v___x_39_ = lean_array_push(v___x_38_, v___x_37_);
return v___x_39_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__17(void){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___x_43_; 
v___x_40_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__16, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__16);
v___x_41_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__9));
v___x_42_ = lean_box(2);
v___x_43_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_43_, 0, v___x_42_);
lean_ctor_set(v___x_43_, 1, v___x_41_);
lean_ctor_set(v___x_43_, 2, v___x_40_);
return v___x_43_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__18(void){
_start:
{
lean_object* v___x_44_; lean_object* v___x_45_; lean_object* v___x_46_; 
v___x_44_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__17, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__17);
v___x_45_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__5));
v___x_46_ = lean_array_push(v___x_45_, v___x_44_);
return v___x_46_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__19(void){
_start:
{
lean_object* v___x_47_; lean_object* v___x_48_; lean_object* v___x_49_; lean_object* v___x_50_; 
v___x_47_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__18, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__18);
v___x_48_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__7));
v___x_49_ = lean_box(2);
v___x_50_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_50_, 0, v___x_49_);
lean_ctor_set(v___x_50_, 1, v___x_48_);
lean_ctor_set(v___x_50_, 2, v___x_47_);
return v___x_50_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__20(void){
_start:
{
lean_object* v___x_51_; lean_object* v___x_52_; lean_object* v___x_53_; 
v___x_51_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__19, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__19);
v___x_52_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__5));
v___x_53_ = lean_array_push(v___x_52_, v___x_51_);
return v___x_53_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__21(void){
_start:
{
lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_56_; lean_object* v___x_57_; 
v___x_54_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__20, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__20);
v___x_55_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__4));
v___x_56_ = lean_box(2);
v___x_57_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_57_, 0, v___x_56_);
lean_ctor_set(v___x_57_, 1, v___x_55_);
lean_ctor_set(v___x_57_, 2, v___x_54_);
return v___x_57_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1(void){
_start:
{
lean_object* v___x_58_; 
v___x_58_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__21, &lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1___closed__21);
return v___x_58_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__6(void){
_start:
{
lean_object* v___x_75_; lean_object* v___x_76_; 
v___x_75_ = lean_unsigned_to_nat(1u);
v___x_76_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_75_);
return v___x_76_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__7(void){
_start:
{
lean_object* v___x_77_; lean_object* v___x_78_; 
v___x_77_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__6, &lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__6);
v___x_78_ = l_Rat_neg(v___x_77_);
return v___x_78_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__8(void){
_start:
{
lean_object* v___x_79_; lean_object* v___x_80_; 
v___x_79_ = lean_unsigned_to_nat(2u);
v___x_80_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_79_);
return v___x_80_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__9(void){
_start:
{
lean_object* v___x_81_; lean_object* v___x_82_; lean_object* v___x_83_; 
v___x_81_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__8, &lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__8);
v___x_82_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__7, &lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__7);
v___x_83_ = l_Rat_div(v___x_82_, v___x_81_);
return v___x_83_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__10(void){
_start:
{
lean_object* v___x_84_; lean_object* v___x_85_; 
v___x_84_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__9, &lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__9);
v___x_85_ = lp_TensorEngine_TensorEngine_Rules_Ex_width(v___x_84_);
return v___x_85_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__13(void){
_start:
{
lean_object* v___x_92_; lean_object* v___x_93_; lean_object* v___x_94_; 
v___x_92_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__12));
v___x_93_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__10, &lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__10);
v___x_94_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_94_, 0, v___x_93_);
lean_ctor_set(v___x_94_, 1, v___x_92_);
return v___x_94_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__14(void){
_start:
{
lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; 
v___x_95_ = lean_box(0);
v___x_96_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__13, &lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__13);
v___x_97_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_97_, 0, v___x_96_);
lean_ctor_set(v___x_97_, 1, v___x_95_);
return v___x_97_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__15(void){
_start:
{
lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; 
v___x_98_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__14, &lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__14);
v___x_99_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__5));
v___x_100_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_100_, 0, v___x_99_);
lean_ctor_set(v___x_100_, 1, v___x_98_);
return v___x_100_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__16(void){
_start:
{
lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___x_103_; 
v___x_101_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__15, &lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__15);
v___x_102_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__5));
v___x_103_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_103_, 0, v___x_102_);
lean_ctor_set(v___x_103_, 1, v___x_101_);
return v___x_103_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__17(void){
_start:
{
lean_object* v___x_104_; lean_object* v___x_105_; lean_object* v___x_106_; 
v___x_104_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__16, &lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__16);
v___x_105_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__5));
v___x_106_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_106_, 0, v___x_105_);
lean_ctor_set(v___x_106_, 1, v___x_104_);
return v___x_106_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__18(void){
_start:
{
lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___x_109_; 
v___x_107_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__17, &lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__17);
v___x_108_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__5));
v___x_109_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_109_, 0, v___x_108_);
lean_ctor_set(v___x_109_, 1, v___x_107_);
return v___x_109_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__19(void){
_start:
{
lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___x_112_; 
v___x_110_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__18, &lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__18);
v___x_111_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__2));
v___x_112_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_112_, 0, v___x_111_);
lean_ctor_set(v___x_112_, 1, v___x_110_);
return v___x_112_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals(void){
_start:
{
lean_object* v___x_113_; 
v___x_113_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__19, &lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals___closed__19);
return v___x_113_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_CatNorm_lowerSet(lean_object* v_i_114_){
_start:
{
uint8_t v___y_116_; lean_object* v___x_119_; uint8_t v___x_120_; 
v___x_119_ = lean_unsigned_to_nat(0u);
v___x_120_ = lean_nat_dec_eq(v_i_114_, v___x_119_);
if (v___x_120_ == 0)
{
lean_object* v___x_121_; uint8_t v___x_122_; 
v___x_121_ = lean_unsigned_to_nat(1u);
v___x_122_ = lean_nat_dec_eq(v_i_114_, v___x_121_);
v___y_116_ = v___x_122_;
goto v___jp_115_;
}
else
{
v___y_116_ = v___x_120_;
goto v___jp_115_;
}
v___jp_115_:
{
if (v___y_116_ == 0)
{
lean_object* v___x_117_; uint8_t v___x_118_; 
v___x_117_ = lean_unsigned_to_nat(3u);
v___x_118_ = lean_nat_dec_eq(v_i_114_, v___x_117_);
return v___x_118_;
}
else
{
return v___y_116_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_lowerSet___boxed(lean_object* v_i_123_){
_start:
{
uint8_t v_res_124_; lean_object* v_r_125_; 
v_res_124_ = lp_TensorEngine_TensorEngine_Rules_CatNorm_lowerSet(v_i_123_);
lean_dec(v_i_123_);
v_r_125_ = lean_box(v_res_124_);
return v_r_125_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteNgpt(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LowerConcat(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteCatNorm(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteNgpt(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LowerConcat(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1 = _init_lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_nodeHyp__concatPair___auto__1);
lp_TensorEngine_TensorEngine_Rules_CatNorm_vals = _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_vals();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_CatNorm_vals);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
