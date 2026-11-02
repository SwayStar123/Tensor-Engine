// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.RequiresMono
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.BackwardBasic public import TensorEngine.Proofs.RuleCheck.Forward3Basic public import TensorEngine.Proofs.RuleCheck.GenRules public import TensorEngine.Rules.Delta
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
lean_object* l_Lean_Name_mkStr3(lean_object*, lean_object*, lean_object*);
lean_object* l_String_toRawSubstring_x27(lean_object*);
lean_object* l_Lean_Name_mkStr1(lean_object*);
lean_object* l_Lean_Name_mkStr4(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Name_mkStr2(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_isOfKind(lean_object*, lean_object*);
lean_object* l_Lean_SourceInfo_fromRef(lean_object*, uint8_t);
lean_object* l_Lean_addMacroScope(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node1(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node2(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Array_mkArray0(lean_object*);
lean_object* l_Lean_Syntax_node4(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node6(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_oneTerm_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_oneTerm_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "TensorEngine"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "Rules"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "tacticKr_tac"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__2_value),LEAN_SCALAR_PTR_LITERAL(81, 9, 255, 224, 194, 106, 99, 16)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "kr_tac"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 8, .m_other = 1, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__4_value),LEAN_SCALAR_PTR_LITERAL(0, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__3_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__6_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticKr__tac = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Tactic"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "repeat'"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(199, 67, 182, 138, 186, 187, 207, 59)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "tacticSeq"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__6_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__6_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__6_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__6_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__6_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__6_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(212, 140, 85, 215, 241, 69, 7, 118)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "tacticSeq1Indented"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__8_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__8_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__8_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__8_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__8_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__8_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__7_value),LEAN_SCALAR_PTR_LITERAL(223, 90, 160, 238, 133, 180, 23, 239)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__9_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__10_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "paren"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__12_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__12_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__12_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__12_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__12_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__12_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__11_value),LEAN_SCALAR_PTR_LITERAL(117, 253, 122, 28, 77, 248, 149, 120)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__12_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "("};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "first"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__15_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__15_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__15_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__15_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__15_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__15_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__14_value),LEAN_SCALAR_PTR_LITERAL(59, 232, 35, 17, 172, 62, 48, 174)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__15_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "group"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(206, 113, 20, 57, 188, 177, 187, 30)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "|"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__18_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__19_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__20_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__20_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__20_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__20_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__20_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__20_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__19_value),LEAN_SCALAR_PTR_LITERAL(108, 106, 111, 83, 219, 207, 32, 208)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__20_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Term"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__21_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "app"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__22_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__23_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__23_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__23_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__23_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__23_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__23_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__22_value),LEAN_SCALAR_PTR_LITERAL(69, 118, 10, 41, 220, 156, 243, 179)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__23_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "kr_pure"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__24_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__25;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(65, 48, 44, 219, 17, 25, 149, 225)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__26_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__27_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__27_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__27_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__27_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(146, 245, 139, 224, 179, 126, 3, 103)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__27_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__27_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__28_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__28_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__29_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "hole"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__30_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__31_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__31_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__31_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__31_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__31_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__31_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__30_value),LEAN_SCALAR_PTR_LITERAL(135, 134, 219, 115, 97, 130, 74, 55)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__31_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "_"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__32_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "kr_throw"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__33_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__34;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__33_value),LEAN_SCALAR_PTR_LITERAL(85, 26, 207, 188, 197, 253, 67, 93)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__35_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__36_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__36_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__36_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__36_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__33_value),LEAN_SCALAR_PTR_LITERAL(46, 156, 33, 125, 238, 219, 158, 143)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__36_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__36_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__37_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__37_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__38 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__38_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "kr_need"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__39 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__39_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__40;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__39_value),LEAN_SCALAR_PTR_LITERAL(209, 96, 115, 90, 246, 88, 238, 21)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__41 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__41_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__42_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__42_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__42_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__42_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__39_value),LEAN_SCALAR_PTR_LITERAL(2, 10, 69, 166, 148, 215, 209, 16)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__42 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__42_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__42_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__43 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__43_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__43_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__44 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__44_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "kr_requireLe"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__45 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__45_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__46_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__46;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__45_value),LEAN_SCALAR_PTR_LITERAL(219, 208, 60, 13, 31, 184, 206, 59)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__47 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__47_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__48_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__48_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__48_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__48_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__45_value),LEAN_SCALAR_PTR_LITERAL(120, 58, 205, 174, 104, 234, 119, 193)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__48 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__48_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__49_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__48_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__49 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__49_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__49_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__50 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__50_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "kr_present"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__51 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__51_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__52_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__52;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__51_value),LEAN_SCALAR_PTR_LITERAL(33, 153, 128, 235, 212, 218, 75, 237)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__53 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__53_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__54_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__54_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__54_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__54_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__51_value),LEAN_SCALAR_PTR_LITERAL(178, 167, 255, 237, 198, 90, 27, 80)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__54 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__54_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__55_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__54_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__55 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__55_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__55_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__56 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__56_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__57_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "kr_exponent"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__57 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__57_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__58_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__58;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__59_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__57_value),LEAN_SCALAR_PTR_LITERAL(83, 156, 242, 118, 21, 58, 165, 97)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__59 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__59_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__60_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__60_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__60_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__60_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__57_value),LEAN_SCALAR_PTR_LITERAL(48, 11, 216, 26, 252, 196, 123, 28)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__60 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__60_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__61_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__60_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__61 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__61_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__62_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__61_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__62 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__62_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__63_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "kr_lift"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__63 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__63_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__64_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__64;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__65_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__63_value),LEAN_SCALAR_PTR_LITERAL(65, 127, 124, 106, 74, 208, 251, 60)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__65 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__65_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__66_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__66_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__66_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__66_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__66_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__63_value),LEAN_SCALAR_PTR_LITERAL(146, 208, 205, 97, 3, 188, 215, 55)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__66 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__66_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__67_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__66_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__67 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__67_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__68_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__67_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__68 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__68_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__69_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "kr_emit"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__69 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__69_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__70_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__70;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__71_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__69_value),LEAN_SCALAR_PTR_LITERAL(102, 70, 59, 154, 136, 233, 27, 8)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__71 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__71_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__72_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__72_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__72_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__72_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__72_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__69_value),LEAN_SCALAR_PTR_LITERAL(109, 116, 70, 198, 149, 37, 165, 13)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__72 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__72_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__73_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__72_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__73 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__73_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__74_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__73_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__74 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__74_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__75_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "kr_requireAll"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__75 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__75_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__76_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__76;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__77_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__75_value),LEAN_SCALAR_PTR_LITERAL(245, 58, 232, 1, 3, 95, 237, 236)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__77 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__77_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__78_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__78_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__78_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__78_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__78_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__75_value),LEAN_SCALAR_PTR_LITERAL(142, 43, 198, 73, 183, 3, 112, 195)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__78 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__78_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__79_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__78_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__79 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__79_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__80_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__79_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__80 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__80_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__81_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "kr_emitAll"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__81 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__81_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__82_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__82;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__83_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__81_value),LEAN_SCALAR_PTR_LITERAL(191, 198, 19, 99, 219, 111, 205, 205)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__83 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__83_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__84_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__84_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__84_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__84_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__84_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__81_value),LEAN_SCALAR_PTR_LITERAL(68, 22, 45, 28, 53, 213, 91, 37)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__84 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__84_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__85_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__84_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__85 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__85_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__86_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__85_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__86 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__86_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__87_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "kr_oneTerm"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__87 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__87_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__88_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__88;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__89_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__87_value),LEAN_SCALAR_PTR_LITERAL(251, 135, 169, 216, 18, 114, 94, 252)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__89 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__89_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__90_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__90_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__90_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__90_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__90_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__87_value),LEAN_SCALAR_PTR_LITERAL(216, 226, 142, 242, 184, 101, 116, 59)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__90 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__90_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__91_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__90_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__91 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__91_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__92_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__91_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__92 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__92_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__93_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "refine"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__93 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__93_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__94_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__94_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__94_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__94_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__94_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__94_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__94_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__93_value),LEAN_SCALAR_PTR_LITERAL(49, 130, 130, 160, 131, 48, 178, 245)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__94 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__94_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__95_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "kr_bind"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__95 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__95_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__96_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__96;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__97_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__95_value),LEAN_SCALAR_PTR_LITERAL(155, 193, 97, 234, 190, 212, 96, 90)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__97 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__97_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__98_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__98_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__98_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__98_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__98_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__95_value),LEAN_SCALAR_PTR_LITERAL(56, 127, 110, 216, 12, 199, 255, 46)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__98 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__98_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__99_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__98_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__99 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__99_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__100_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__99_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__100 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__100_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__101_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "syntheticHole"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__101 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__101_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__102_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__102_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__102_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__102_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__102_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__102_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__102_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__101_value),LEAN_SCALAR_PTR_LITERAL(218, 189, 67, 60, 211, 196, 112, 165)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__102 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__102_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__103_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "\?"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__103 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__103_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__104_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__104_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__104_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__104_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__104_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__104_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__104_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__11_value),LEAN_SCALAR_PTR_LITERAL(124, 9, 161, 194, 227, 100, 20, 110)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__104 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__104_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__105_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "hygienicLParen"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__105 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__105_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__106_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__106_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__106_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__106_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__106_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__106_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__106_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__105_value),LEAN_SCALAR_PTR_LITERAL(41, 104, 206, 51, 21, 254, 100, 101)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__106 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__106_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__107_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "hygieneInfo"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__107 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__107_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__108_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__107_value),LEAN_SCALAR_PTR_LITERAL(27, 64, 36, 144, 170, 151, 255, 136)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__108 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__108_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__109_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__109 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__109_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__110_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__110;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__111_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__111_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__111_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__111 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__111_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__112_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__111_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__112 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__112_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__113_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Claims"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__113 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__113_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__114_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__114_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__114_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__114_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__114_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__113_value),LEAN_SCALAR_PTR_LITERAL(107, 86, 92, 125, 110, 102, 174, 65)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__114 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__114_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__115_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__114_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__115 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__115_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__116_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "Exp"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__116 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__116_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__117_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__117_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__117_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__117_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__117_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__116_value),LEAN_SCALAR_PTR_LITERAL(55, 30, 168, 112, 244, 74, 75, 64)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__117 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__117_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__118_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__117_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__118 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__118_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__119_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__118_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__119 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__119_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__120_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__115_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__119_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__120 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__120_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__121_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__112_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__120_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__121 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__121_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__122_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "fun"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__122 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__122_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__123_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__123_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__123_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__123_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__123_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__123_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__123_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__122_value),LEAN_SCALAR_PTR_LITERAL(249, 155, 133, 242, 71, 132, 191, 97)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__123 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__123_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__124_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "basicFun"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__124 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__124_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__125_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__125_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__125_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__125_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__125_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__125_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__125_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__124_value),LEAN_SCALAR_PTR_LITERAL(209, 134, 40, 160, 122, 195, 31, 223)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__125 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__125_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__126_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__126;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__127_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "=>"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__127 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__127_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__128_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ")"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__128 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__128_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__129_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "kr_ite"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__129 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__129_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__130_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__130;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__131_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__129_value),LEAN_SCALAR_PTR_LITERAL(251, 185, 72, 69, 221, 90, 104, 106)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__131 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__131_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__132_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__132_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__132_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__132_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__132_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__129_value),LEAN_SCALAR_PTR_LITERAL(216, 176, 83, 69, 145, 219, 212, 47)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__132 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__132_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__133_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__132_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__133 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__133_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__134_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__133_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__134 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__134_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__135_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "kr_map"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__135 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__135_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__136_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__136;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__137_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__135_value),LEAN_SCALAR_PTR_LITERAL(134, 17, 180, 130, 140, 99, 223, 4)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__137 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__137_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__138_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__138_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__138_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__138_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__138_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__135_value),LEAN_SCALAR_PTR_LITERAL(77, 238, 152, 192, 173, 110, 206, 173)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__138 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__138_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__139_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__138_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__139 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__139_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__140_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__139_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__140 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__140_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__141_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "kr_mapM"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__141 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__141_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__142_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__142;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__143_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__141_value),LEAN_SCALAR_PTR_LITERAL(37, 14, 191, 112, 38, 39, 16, 153)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__143 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__143_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__144_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__144_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__144_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__144_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__144_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__141_value),LEAN_SCALAR_PTR_LITERAL(94, 233, 239, 253, 25, 40, 87, 250)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__144 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__144_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__145_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__144_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__145 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__145_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__146_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__145_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__146 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__146_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__147_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "kr_forIn"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__147 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__147_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__148_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__148;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__149_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__147_value),LEAN_SCALAR_PTR_LITERAL(234, 22, 103, 17, 81, 150, 54, 159)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__149 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__149_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__150_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__150_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__150_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__150_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__150_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__147_value),LEAN_SCALAR_PTR_LITERAL(153, 37, 13, 8, 75, 212, 153, 176)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__150 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__150_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__151_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__150_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__151 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__151_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__152_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__151_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__152 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__152_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__153_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "kr_foldlM"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__153 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__153_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__154_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__154;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__155_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__153_value),LEAN_SCALAR_PTR_LITERAL(47, 22, 160, 175, 250, 68, 58, 135)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__155 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__155_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__156_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__156_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__156_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__156_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__156_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__153_value),LEAN_SCALAR_PTR_LITERAL(212, 133, 130, 45, 212, 212, 224, 238)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__156 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__156_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__157_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__156_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__157 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__157_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__158_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__157_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__158 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__158_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__159_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "split"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__159 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__159_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__160_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__160_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__160_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__160_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__160_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__160_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__160_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__159_value),LEAN_SCALAR_PTR_LITERAL(104, 58, 38, 157, 113, 69, 9, 24)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__160 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__160_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__161_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "assumption"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__161 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__161_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__162_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__162_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__162_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__162_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__162_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__162_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__162_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__161_value),LEAN_SCALAR_PTR_LITERAL(240, 50, 167, 190, 65, 82, 149, 231)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__162 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__162_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__163_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "dsimp"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__163 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__163_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__164_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__164_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__164_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__164_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__164_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__164_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__164_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__163_value),LEAN_SCALAR_PTR_LITERAL(246, 53, 215, 155, 171, 182, 123, 76)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__164 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__164_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__165_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "optConfig"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__165 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__165_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__166_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__166_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__166_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__166_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__166_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__166_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__166_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__165_value),LEAN_SCALAR_PTR_LITERAL(137, 208, 10, 74, 108, 50, 106, 48)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__166 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__166_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__167_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "only"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__167 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__167_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_alignedGain_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_alignedGain_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_l2Shift_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_l2Shift_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_normOutput_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_normOutput_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_hyperMixed_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_hyperMixed_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_broadcastMeanOf_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_broadcastMeanOf_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_propagationGain_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_propagationGain_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_Env_var_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_Env_var_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_Claim_coef_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_Claim_coef_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_optTerm_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_optTerm_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_eval_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_eval_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__3_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__3_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__5_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__5_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__9_splitter___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__9_splitter(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__11_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__11_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__13_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__13_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_oneTerm_match__1_splitter___redArg(lean_object* v_terms_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
if (lean_obj_tag(v_terms_1_) == 1)
{
lean_object* v_tail_4_; 
v_tail_4_ = lean_ctor_get(v_terms_1_, 1);
if (lean_obj_tag(v_tail_4_) == 0)
{
lean_object* v_head_5_; lean_object* v___x_6_; 
lean_dec(v_h__2_3_);
v_head_5_ = lean_ctor_get(v_terms_1_, 0);
lean_inc(v_head_5_);
lean_dec_ref_known(v_terms_1_, 2);
v___x_6_ = lean_apply_1(v_h__1_2_, v_head_5_);
return v___x_6_;
}
else
{
lean_object* v___x_7_; 
lean_dec(v_h__1_2_);
v___x_7_ = lean_apply_2(v_h__2_3_, v_terms_1_, lean_box(0));
return v___x_7_;
}
}
else
{
lean_object* v___x_8_; 
lean_dec(v_h__1_2_);
v___x_8_ = lean_apply_2(v_h__2_3_, v_terms_1_, lean_box(0));
return v___x_8_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_oneTerm_match__1_splitter(lean_object* v_motive_9_, lean_object* v_terms_10_, lean_object* v_h__1_11_, lean_object* v_h__2_12_){
_start:
{
if (lean_obj_tag(v_terms_10_) == 1)
{
lean_object* v_tail_13_; 
v_tail_13_ = lean_ctor_get(v_terms_10_, 1);
if (lean_obj_tag(v_tail_13_) == 0)
{
lean_object* v_head_14_; lean_object* v___x_15_; 
lean_dec(v_h__2_12_);
v_head_14_ = lean_ctor_get(v_terms_10_, 0);
lean_inc(v_head_14_);
lean_dec_ref_known(v_terms_10_, 2);
v___x_15_ = lean_apply_1(v_h__1_11_, v_head_14_);
return v___x_15_;
}
else
{
lean_object* v___x_16_; 
lean_dec(v_h__1_11_);
v___x_16_ = lean_apply_2(v_h__2_12_, v_terms_10_, lean_box(0));
return v___x_16_;
}
}
else
{
lean_object* v___x_17_; 
lean_dec(v_h__1_11_);
v___x_17_ = lean_apply_2(v_h__2_12_, v_terms_10_, lean_box(0));
return v___x_17_;
}
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__25(void){
_start:
{
lean_object* v___x_89_; lean_object* v___x_90_; 
v___x_89_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__24));
v___x_90_ = l_String_toRawSubstring_x27(v___x_89_);
return v___x_90_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__34(void){
_start:
{
lean_object* v___x_111_; lean_object* v___x_112_; 
v___x_111_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__33));
v___x_112_ = l_String_toRawSubstring_x27(v___x_111_);
return v___x_112_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__40(void){
_start:
{
lean_object* v___x_126_; lean_object* v___x_127_; 
v___x_126_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__39));
v___x_127_ = l_String_toRawSubstring_x27(v___x_126_);
return v___x_127_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__46(void){
_start:
{
lean_object* v___x_141_; lean_object* v___x_142_; 
v___x_141_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__45));
v___x_142_ = l_String_toRawSubstring_x27(v___x_141_);
return v___x_142_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__52(void){
_start:
{
lean_object* v___x_156_; lean_object* v___x_157_; 
v___x_156_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__51));
v___x_157_ = l_String_toRawSubstring_x27(v___x_156_);
return v___x_157_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__58(void){
_start:
{
lean_object* v___x_171_; lean_object* v___x_172_; 
v___x_171_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__57));
v___x_172_ = l_String_toRawSubstring_x27(v___x_171_);
return v___x_172_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__64(void){
_start:
{
lean_object* v___x_186_; lean_object* v___x_187_; 
v___x_186_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__63));
v___x_187_ = l_String_toRawSubstring_x27(v___x_186_);
return v___x_187_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__70(void){
_start:
{
lean_object* v___x_201_; lean_object* v___x_202_; 
v___x_201_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__69));
v___x_202_ = l_String_toRawSubstring_x27(v___x_201_);
return v___x_202_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__76(void){
_start:
{
lean_object* v___x_216_; lean_object* v___x_217_; 
v___x_216_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__75));
v___x_217_ = l_String_toRawSubstring_x27(v___x_216_);
return v___x_217_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__82(void){
_start:
{
lean_object* v___x_231_; lean_object* v___x_232_; 
v___x_231_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__81));
v___x_232_ = l_String_toRawSubstring_x27(v___x_231_);
return v___x_232_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__88(void){
_start:
{
lean_object* v___x_246_; lean_object* v___x_247_; 
v___x_246_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__87));
v___x_247_ = l_String_toRawSubstring_x27(v___x_246_);
return v___x_247_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__96(void){
_start:
{
lean_object* v___x_267_; lean_object* v___x_268_; 
v___x_267_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__95));
v___x_268_ = l_String_toRawSubstring_x27(v___x_267_);
return v___x_268_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__110(void){
_start:
{
lean_object* v___x_303_; lean_object* v___x_304_; 
v___x_303_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__109));
v___x_304_ = l_String_toRawSubstring_x27(v___x_303_);
return v___x_304_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__126(void){
_start:
{
lean_object* v___x_345_; 
v___x_345_ = l_Array_mkArray0(lean_box(0));
return v___x_345_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__130(void){
_start:
{
lean_object* v___x_349_; lean_object* v___x_350_; 
v___x_349_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__129));
v___x_350_ = l_String_toRawSubstring_x27(v___x_349_);
return v___x_350_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__136(void){
_start:
{
lean_object* v___x_364_; lean_object* v___x_365_; 
v___x_364_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__135));
v___x_365_ = l_String_toRawSubstring_x27(v___x_364_);
return v___x_365_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__142(void){
_start:
{
lean_object* v___x_379_; lean_object* v___x_380_; 
v___x_379_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__141));
v___x_380_ = l_String_toRawSubstring_x27(v___x_379_);
return v___x_380_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__148(void){
_start:
{
lean_object* v___x_394_; lean_object* v___x_395_; 
v___x_394_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__147));
v___x_395_ = l_String_toRawSubstring_x27(v___x_394_);
return v___x_395_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__154(void){
_start:
{
lean_object* v___x_409_; lean_object* v___x_410_; 
v___x_409_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__153));
v___x_410_ = l_String_toRawSubstring_x27(v___x_409_);
return v___x_410_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1(lean_object* v_x_448_, lean_object* v_a_449_, lean_object* v_a_450_){
_start:
{
lean_object* v___x_451_; uint8_t v___x_452_; 
v___x_451_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_tacticKr__tac___closed__3));
v___x_452_ = l_Lean_Syntax_isOfKind(v_x_448_, v___x_451_);
if (v___x_452_ == 0)
{
lean_object* v___x_453_; lean_object* v___x_454_; 
v___x_453_ = lean_box(1);
v___x_454_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_454_, 0, v___x_453_);
lean_ctor_set(v___x_454_, 1, v_a_450_);
return v___x_454_;
}
else
{
lean_object* v_quotContext_455_; lean_object* v_currMacroScope_456_; lean_object* v_ref_457_; uint8_t v___x_458_; lean_object* v___x_459_; lean_object* v___x_460_; lean_object* v___x_461_; lean_object* v___x_462_; lean_object* v___x_463_; lean_object* v___x_464_; lean_object* v___x_465_; lean_object* v___x_466_; lean_object* v___x_467_; lean_object* v___x_468_; lean_object* v___x_469_; lean_object* v___x_470_; lean_object* v___x_471_; lean_object* v___x_472_; lean_object* v___x_473_; lean_object* v___x_474_; lean_object* v___x_475_; lean_object* v___x_476_; lean_object* v___x_477_; lean_object* v___x_478_; lean_object* v___x_479_; lean_object* v___x_480_; lean_object* v___x_481_; lean_object* v___x_482_; lean_object* v___x_483_; lean_object* v___x_484_; lean_object* v___x_485_; lean_object* v___x_486_; lean_object* v___x_487_; lean_object* v___x_488_; lean_object* v___x_489_; lean_object* v___x_490_; lean_object* v___x_491_; lean_object* v___x_492_; lean_object* v___x_493_; lean_object* v___x_494_; lean_object* v___x_495_; lean_object* v___x_496_; lean_object* v___x_497_; lean_object* v___x_498_; lean_object* v___x_499_; lean_object* v___x_500_; lean_object* v___x_501_; lean_object* v___x_502_; lean_object* v___x_503_; lean_object* v___x_504_; lean_object* v___x_505_; lean_object* v___x_506_; lean_object* v___x_507_; lean_object* v___x_508_; lean_object* v___x_509_; lean_object* v___x_510_; lean_object* v___x_511_; lean_object* v___x_512_; lean_object* v___x_513_; lean_object* v___x_514_; lean_object* v___x_515_; lean_object* v___x_516_; lean_object* v___x_517_; lean_object* v___x_518_; lean_object* v___x_519_; lean_object* v___x_520_; lean_object* v___x_521_; lean_object* v___x_522_; lean_object* v___x_523_; lean_object* v___x_524_; lean_object* v___x_525_; lean_object* v___x_526_; lean_object* v___x_527_; lean_object* v___x_528_; lean_object* v___x_529_; lean_object* v___x_530_; lean_object* v___x_531_; lean_object* v___x_532_; lean_object* v___x_533_; lean_object* v___x_534_; lean_object* v___x_535_; lean_object* v___x_536_; lean_object* v___x_537_; lean_object* v___x_538_; lean_object* v___x_539_; lean_object* v___x_540_; lean_object* v___x_541_; lean_object* v___x_542_; lean_object* v___x_543_; lean_object* v___x_544_; lean_object* v___x_545_; lean_object* v___x_546_; lean_object* v___x_547_; lean_object* v___x_548_; lean_object* v___x_549_; lean_object* v___x_550_; lean_object* v___x_551_; lean_object* v___x_552_; lean_object* v___x_553_; lean_object* v___x_554_; lean_object* v___x_555_; lean_object* v___x_556_; lean_object* v___x_557_; lean_object* v___x_558_; lean_object* v___x_559_; lean_object* v___x_560_; lean_object* v___x_561_; lean_object* v___x_562_; lean_object* v___x_563_; lean_object* v___x_564_; lean_object* v___x_565_; lean_object* v___x_566_; lean_object* v___x_567_; lean_object* v___x_568_; lean_object* v___x_569_; lean_object* v___x_570_; lean_object* v___x_571_; lean_object* v___x_572_; lean_object* v___x_573_; lean_object* v___x_574_; lean_object* v___x_575_; lean_object* v___x_576_; lean_object* v___x_577_; lean_object* v___x_578_; lean_object* v___x_579_; lean_object* v___x_580_; lean_object* v___x_581_; lean_object* v___x_582_; lean_object* v___x_583_; lean_object* v___x_584_; lean_object* v___x_585_; lean_object* v___x_586_; lean_object* v___x_587_; lean_object* v___x_588_; lean_object* v___x_589_; lean_object* v___x_590_; lean_object* v___x_591_; lean_object* v___x_592_; lean_object* v___x_593_; lean_object* v___x_594_; lean_object* v___x_595_; lean_object* v___x_596_; lean_object* v___x_597_; lean_object* v___x_598_; lean_object* v___x_599_; lean_object* v___x_600_; lean_object* v___x_601_; lean_object* v___x_602_; lean_object* v___x_603_; lean_object* v___x_604_; lean_object* v___x_605_; lean_object* v___x_606_; lean_object* v___x_607_; lean_object* v___x_608_; lean_object* v___x_609_; lean_object* v___x_610_; lean_object* v___x_611_; lean_object* v___x_612_; lean_object* v___x_613_; lean_object* v___x_614_; lean_object* v___x_615_; lean_object* v___x_616_; lean_object* v___x_617_; lean_object* v___x_618_; lean_object* v___x_619_; lean_object* v___x_620_; lean_object* v___x_621_; lean_object* v___x_622_; lean_object* v___x_623_; lean_object* v___x_624_; lean_object* v___x_625_; lean_object* v___x_626_; lean_object* v___x_627_; lean_object* v___x_628_; lean_object* v___x_629_; lean_object* v___x_630_; lean_object* v___x_631_; lean_object* v___x_632_; lean_object* v___x_633_; lean_object* v___x_634_; lean_object* v___x_635_; lean_object* v___x_636_; lean_object* v___x_637_; lean_object* v___x_638_; lean_object* v___x_639_; lean_object* v___x_640_; lean_object* v___x_641_; lean_object* v___x_642_; lean_object* v___x_643_; lean_object* v___x_644_; lean_object* v___x_645_; lean_object* v___x_646_; lean_object* v___x_647_; lean_object* v___x_648_; lean_object* v___x_649_; lean_object* v___x_650_; lean_object* v___x_651_; lean_object* v___x_652_; lean_object* v___x_653_; lean_object* v___x_654_; lean_object* v___x_655_; lean_object* v___x_656_; lean_object* v___x_657_; lean_object* v___x_658_; lean_object* v___x_659_; lean_object* v___x_660_; lean_object* v___x_661_; lean_object* v___x_662_; lean_object* v___x_663_; lean_object* v___x_664_; lean_object* v___x_665_; lean_object* v___x_666_; lean_object* v___x_667_; lean_object* v___x_668_; lean_object* v___x_669_; lean_object* v___x_670_; lean_object* v___x_671_; lean_object* v___x_672_; lean_object* v___x_673_; lean_object* v___x_674_; lean_object* v___x_675_; lean_object* v___x_676_; lean_object* v___x_677_; lean_object* v___x_678_; lean_object* v___x_679_; lean_object* v___x_680_; lean_object* v___x_681_; lean_object* v___x_682_; lean_object* v___x_683_; lean_object* v___x_684_; lean_object* v___x_685_; lean_object* v___x_686_; lean_object* v___x_687_; lean_object* v___x_688_; lean_object* v___x_689_; lean_object* v___x_690_; lean_object* v___x_691_; lean_object* v___x_692_; lean_object* v___x_693_; lean_object* v___x_694_; lean_object* v___x_695_; lean_object* v___x_696_; lean_object* v___x_697_; lean_object* v___x_698_; lean_object* v___x_699_; lean_object* v___x_700_; lean_object* v___x_701_; lean_object* v___x_702_; lean_object* v___x_703_; lean_object* v___x_704_; lean_object* v___x_705_; lean_object* v___x_706_; lean_object* v___x_707_; lean_object* v___x_708_; lean_object* v___x_709_; lean_object* v___x_710_; lean_object* v___x_711_; lean_object* v___x_712_; lean_object* v___x_713_; lean_object* v___x_714_; lean_object* v___x_715_; lean_object* v___x_716_; lean_object* v___x_717_; lean_object* v___x_718_; lean_object* v___x_719_; lean_object* v___x_720_; lean_object* v___x_721_; lean_object* v___x_722_; lean_object* v___x_723_; lean_object* v___x_724_; lean_object* v___x_725_; lean_object* v___x_726_; lean_object* v___x_727_; lean_object* v___x_728_; lean_object* v___x_729_; lean_object* v___x_730_; lean_object* v___x_731_; lean_object* v___x_732_; lean_object* v___x_733_; lean_object* v___x_734_; lean_object* v___x_735_; lean_object* v___x_736_; lean_object* v___x_737_; lean_object* v___x_738_; lean_object* v___x_739_; lean_object* v___x_740_; lean_object* v___x_741_; lean_object* v___x_742_; lean_object* v___x_743_; lean_object* v___x_744_; lean_object* v___x_745_; lean_object* v___x_746_; lean_object* v___x_747_; lean_object* v___x_748_; lean_object* v___x_749_; lean_object* v___x_750_; lean_object* v___x_751_; lean_object* v___x_752_; lean_object* v___x_753_; lean_object* v___x_754_; lean_object* v___x_755_; lean_object* v___x_756_; lean_object* v___x_757_; lean_object* v___x_758_; lean_object* v___x_759_; lean_object* v___x_760_; lean_object* v___x_761_; lean_object* v___x_762_; lean_object* v___x_763_; lean_object* v___x_764_; lean_object* v___x_765_; lean_object* v___x_766_; lean_object* v___x_767_; lean_object* v___x_768_; lean_object* v___x_769_; lean_object* v___x_770_; lean_object* v___x_771_; lean_object* v___x_772_; 
v_quotContext_455_ = lean_ctor_get(v_a_449_, 1);
v_currMacroScope_456_ = lean_ctor_get(v_a_449_, 2);
v_ref_457_ = lean_ctor_get(v_a_449_, 5);
v___x_458_ = 0;
v___x_459_ = l_Lean_SourceInfo_fromRef(v_ref_457_, v___x_458_);
v___x_460_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__3));
v___x_461_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__4));
lean_inc_n(v___x_459_, 180);
v___x_462_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_462_, 0, v___x_459_);
lean_ctor_set(v___x_462_, 1, v___x_460_);
v___x_463_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__6));
v___x_464_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__8));
v___x_465_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__10));
v___x_466_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__12));
v___x_467_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__13));
v___x_468_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_468_, 0, v___x_459_);
lean_ctor_set(v___x_468_, 1, v___x_467_);
v___x_469_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__14));
v___x_470_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__15));
v___x_471_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_471_, 0, v___x_459_);
lean_ctor_set(v___x_471_, 1, v___x_469_);
v___x_472_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__17));
v___x_473_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__18));
v___x_474_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_474_, 0, v___x_459_);
lean_ctor_set(v___x_474_, 1, v___x_473_);
v___x_475_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__19));
v___x_476_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__20));
v___x_477_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_477_, 0, v___x_459_);
lean_ctor_set(v___x_477_, 1, v___x_475_);
v___x_478_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__23));
v___x_479_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__25, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__25);
v___x_480_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__26));
lean_inc_n(v_currMacroScope_456_, 18);
lean_inc_n(v_quotContext_455_, 18);
v___x_481_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_480_, v_currMacroScope_456_);
v___x_482_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__29));
v___x_483_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_483_, 0, v___x_459_);
lean_ctor_set(v___x_483_, 1, v___x_479_);
lean_ctor_set(v___x_483_, 2, v___x_481_);
lean_ctor_set(v___x_483_, 3, v___x_482_);
v___x_484_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__31));
v___x_485_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__32));
v___x_486_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_486_, 0, v___x_459_);
lean_ctor_set(v___x_486_, 1, v___x_485_);
lean_inc_ref(v___x_486_);
v___x_487_ = l_Lean_Syntax_node1(v___x_459_, v___x_484_, v___x_486_);
lean_inc_n(v___x_487_, 12);
v___x_488_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_487_);
lean_inc_n(v___x_488_, 5);
v___x_489_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_483_, v___x_488_);
lean_inc_ref_n(v___x_477_, 10);
v___x_490_ = l_Lean_Syntax_node2(v___x_459_, v___x_476_, v___x_477_, v___x_489_);
v___x_491_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_490_);
v___x_492_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_491_);
v___x_493_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_492_);
lean_inc_ref_n(v___x_474_, 19);
v___x_494_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_493_);
v___x_495_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__34, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__34_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__34);
v___x_496_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__35));
v___x_497_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_496_, v_currMacroScope_456_);
v___x_498_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__38));
v___x_499_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_499_, 0, v___x_459_);
lean_ctor_set(v___x_499_, 1, v___x_495_);
lean_ctor_set(v___x_499_, 2, v___x_497_);
lean_ctor_set(v___x_499_, 3, v___x_498_);
v___x_500_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_499_, v___x_488_);
v___x_501_ = l_Lean_Syntax_node2(v___x_459_, v___x_476_, v___x_477_, v___x_500_);
v___x_502_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_501_);
v___x_503_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_502_);
v___x_504_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_503_);
v___x_505_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_504_);
v___x_506_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__40, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__40_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__40);
v___x_507_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__41));
v___x_508_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_507_, v_currMacroScope_456_);
v___x_509_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__44));
v___x_510_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_510_, 0, v___x_459_);
lean_ctor_set(v___x_510_, 1, v___x_506_);
lean_ctor_set(v___x_510_, 2, v___x_508_);
lean_ctor_set(v___x_510_, 3, v___x_509_);
v___x_511_ = l_Lean_Syntax_node2(v___x_459_, v___x_465_, v___x_487_, v___x_487_);
lean_inc_n(v___x_511_, 6);
v___x_512_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_510_, v___x_511_);
v___x_513_ = l_Lean_Syntax_node2(v___x_459_, v___x_476_, v___x_477_, v___x_512_);
v___x_514_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_513_);
v___x_515_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_514_);
v___x_516_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_515_);
v___x_517_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_516_);
v___x_518_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__46, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__46_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__46);
v___x_519_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__47));
v___x_520_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_519_, v_currMacroScope_456_);
v___x_521_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__50));
v___x_522_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_522_, 0, v___x_459_);
lean_ctor_set(v___x_522_, 1, v___x_518_);
lean_ctor_set(v___x_522_, 2, v___x_520_);
lean_ctor_set(v___x_522_, 3, v___x_521_);
v___x_523_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_522_, v___x_511_);
v___x_524_ = l_Lean_Syntax_node2(v___x_459_, v___x_476_, v___x_477_, v___x_523_);
v___x_525_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_524_);
v___x_526_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_525_);
v___x_527_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_526_);
v___x_528_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_527_);
v___x_529_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__52, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__52_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__52);
v___x_530_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__53));
v___x_531_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_530_, v_currMacroScope_456_);
v___x_532_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__56));
v___x_533_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_533_, 0, v___x_459_);
lean_ctor_set(v___x_533_, 1, v___x_529_);
lean_ctor_set(v___x_533_, 2, v___x_531_);
lean_ctor_set(v___x_533_, 3, v___x_532_);
v___x_534_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_533_, v___x_511_);
v___x_535_ = l_Lean_Syntax_node2(v___x_459_, v___x_476_, v___x_477_, v___x_534_);
v___x_536_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_535_);
v___x_537_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_536_);
v___x_538_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_537_);
v___x_539_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_538_);
v___x_540_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__58, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__58_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__58);
v___x_541_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__59));
v___x_542_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_541_, v_currMacroScope_456_);
v___x_543_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__62));
v___x_544_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_544_, 0, v___x_459_);
lean_ctor_set(v___x_544_, 1, v___x_540_);
lean_ctor_set(v___x_544_, 2, v___x_542_);
lean_ctor_set(v___x_544_, 3, v___x_543_);
v___x_545_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_544_, v___x_511_);
v___x_546_ = l_Lean_Syntax_node2(v___x_459_, v___x_476_, v___x_477_, v___x_545_);
v___x_547_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_546_);
v___x_548_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_547_);
v___x_549_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_548_);
v___x_550_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_549_);
v___x_551_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__64, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__64_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__64);
v___x_552_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__65));
v___x_553_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_552_, v_currMacroScope_456_);
v___x_554_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__68));
v___x_555_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_555_, 0, v___x_459_);
lean_ctor_set(v___x_555_, 1, v___x_551_);
lean_ctor_set(v___x_555_, 2, v___x_553_);
lean_ctor_set(v___x_555_, 3, v___x_554_);
v___x_556_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_555_, v___x_488_);
v___x_557_ = l_Lean_Syntax_node2(v___x_459_, v___x_476_, v___x_477_, v___x_556_);
v___x_558_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_557_);
v___x_559_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_558_);
v___x_560_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_559_);
v___x_561_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_560_);
v___x_562_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__70, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__70_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__70);
v___x_563_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__71));
v___x_564_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_563_, v_currMacroScope_456_);
v___x_565_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__74));
v___x_566_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_566_, 0, v___x_459_);
lean_ctor_set(v___x_566_, 1, v___x_562_);
lean_ctor_set(v___x_566_, 2, v___x_564_);
lean_ctor_set(v___x_566_, 3, v___x_565_);
v___x_567_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_566_, v___x_511_);
v___x_568_ = l_Lean_Syntax_node2(v___x_459_, v___x_476_, v___x_477_, v___x_567_);
v___x_569_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_568_);
v___x_570_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_569_);
v___x_571_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_570_);
v___x_572_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_571_);
v___x_573_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__76, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__76_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__76);
v___x_574_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__77));
v___x_575_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_574_, v_currMacroScope_456_);
v___x_576_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__80));
v___x_577_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_577_, 0, v___x_459_);
lean_ctor_set(v___x_577_, 1, v___x_573_);
lean_ctor_set(v___x_577_, 2, v___x_575_);
lean_ctor_set(v___x_577_, 3, v___x_576_);
v___x_578_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_577_, v___x_488_);
v___x_579_ = l_Lean_Syntax_node2(v___x_459_, v___x_476_, v___x_477_, v___x_578_);
v___x_580_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_579_);
v___x_581_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_580_);
v___x_582_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_581_);
v___x_583_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_582_);
v___x_584_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__82, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__82_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__82);
v___x_585_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__83));
v___x_586_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_585_, v_currMacroScope_456_);
v___x_587_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__86));
v___x_588_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_588_, 0, v___x_459_);
lean_ctor_set(v___x_588_, 1, v___x_584_);
lean_ctor_set(v___x_588_, 2, v___x_586_);
lean_ctor_set(v___x_588_, 3, v___x_587_);
v___x_589_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_588_, v___x_511_);
v___x_590_ = l_Lean_Syntax_node2(v___x_459_, v___x_476_, v___x_477_, v___x_589_);
v___x_591_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_590_);
v___x_592_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_591_);
v___x_593_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_592_);
v___x_594_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_593_);
v___x_595_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__88, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__88_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__88);
v___x_596_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__89));
v___x_597_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_596_, v_currMacroScope_456_);
v___x_598_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__92));
v___x_599_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_599_, 0, v___x_459_);
lean_ctor_set(v___x_599_, 1, v___x_595_);
lean_ctor_set(v___x_599_, 2, v___x_597_);
lean_ctor_set(v___x_599_, 3, v___x_598_);
v___x_600_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_599_, v___x_488_);
v___x_601_ = l_Lean_Syntax_node2(v___x_459_, v___x_476_, v___x_477_, v___x_600_);
v___x_602_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_601_);
v___x_603_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_602_);
v___x_604_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_603_);
v___x_605_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_604_);
v___x_606_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__93));
v___x_607_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__94));
v___x_608_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_608_, 0, v___x_459_);
lean_ctor_set(v___x_608_, 1, v___x_606_);
v___x_609_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__96, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__96_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__96);
v___x_610_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__97));
v___x_611_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_610_, v_currMacroScope_456_);
v___x_612_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__100));
v___x_613_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_613_, 0, v___x_459_);
lean_ctor_set(v___x_613_, 1, v___x_609_);
lean_ctor_set(v___x_613_, 2, v___x_611_);
lean_ctor_set(v___x_613_, 3, v___x_612_);
v___x_614_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__102));
v___x_615_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__103));
v___x_616_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_616_, 0, v___x_459_);
lean_ctor_set(v___x_616_, 1, v___x_615_);
v___x_617_ = l_Lean_Syntax_node2(v___x_459_, v___x_614_, v___x_616_, v___x_486_);
v___x_618_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__104));
v___x_619_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__106));
v___x_620_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__108));
v___x_621_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__110, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__110_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__110);
v___x_622_ = lean_box(0);
v___x_623_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_622_, v_currMacroScope_456_);
v___x_624_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__121));
v___x_625_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_625_, 0, v___x_459_);
lean_ctor_set(v___x_625_, 1, v___x_621_);
lean_ctor_set(v___x_625_, 2, v___x_623_);
lean_ctor_set(v___x_625_, 3, v___x_624_);
v___x_626_ = l_Lean_Syntax_node1(v___x_459_, v___x_620_, v___x_625_);
lean_inc_ref(v___x_468_);
v___x_627_ = l_Lean_Syntax_node2(v___x_459_, v___x_619_, v___x_468_, v___x_626_);
v___x_628_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__122));
v___x_629_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__123));
v___x_630_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_630_, 0, v___x_459_);
lean_ctor_set(v___x_630_, 1, v___x_628_);
v___x_631_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__125));
v___x_632_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__126, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__126_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__126);
v___x_633_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_633_, 0, v___x_459_);
lean_ctor_set(v___x_633_, 1, v___x_465_);
lean_ctor_set(v___x_633_, 2, v___x_632_);
v___x_634_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__127));
v___x_635_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_635_, 0, v___x_459_);
lean_ctor_set(v___x_635_, 1, v___x_634_);
lean_inc_n(v___x_617_, 5);
lean_inc_ref(v___x_635_);
lean_inc_ref_n(v___x_633_, 7);
v___x_636_ = l_Lean_Syntax_node4(v___x_459_, v___x_631_, v___x_488_, v___x_633_, v___x_635_, v___x_617_);
lean_inc_ref(v___x_630_);
v___x_637_ = l_Lean_Syntax_node2(v___x_459_, v___x_629_, v___x_630_, v___x_636_);
v___x_638_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__128));
v___x_639_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_639_, 0, v___x_459_);
lean_ctor_set(v___x_639_, 1, v___x_638_);
lean_inc_ref_n(v___x_639_, 2);
lean_inc(v___x_627_);
v___x_640_ = l_Lean_Syntax_node3(v___x_459_, v___x_618_, v___x_627_, v___x_637_, v___x_639_);
lean_inc(v___x_640_);
v___x_641_ = l_Lean_Syntax_node2(v___x_459_, v___x_465_, v___x_617_, v___x_640_);
v___x_642_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_613_, v___x_641_);
lean_inc_ref_n(v___x_608_, 5);
v___x_643_ = l_Lean_Syntax_node2(v___x_459_, v___x_607_, v___x_608_, v___x_642_);
v___x_644_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_643_);
v___x_645_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_644_);
v___x_646_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_645_);
v___x_647_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_646_);
v___x_648_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__130, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__130_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__130);
v___x_649_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__131));
v___x_650_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_649_, v_currMacroScope_456_);
v___x_651_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__134));
v___x_652_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_652_, 0, v___x_459_);
lean_ctor_set(v___x_652_, 1, v___x_648_);
lean_ctor_set(v___x_652_, 2, v___x_650_);
lean_ctor_set(v___x_652_, 3, v___x_651_);
v___x_653_ = l_Lean_Syntax_node3(v___x_459_, v___x_465_, v___x_487_, v___x_617_, v___x_617_);
v___x_654_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_652_, v___x_653_);
v___x_655_ = l_Lean_Syntax_node2(v___x_459_, v___x_607_, v___x_608_, v___x_654_);
v___x_656_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_655_);
v___x_657_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_656_);
v___x_658_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_657_);
v___x_659_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_658_);
v___x_660_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__136, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__136_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__136);
v___x_661_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__137));
v___x_662_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_661_, v_currMacroScope_456_);
v___x_663_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__140));
v___x_664_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_664_, 0, v___x_459_);
lean_ctor_set(v___x_664_, 1, v___x_660_);
lean_ctor_set(v___x_664_, 2, v___x_662_);
lean_ctor_set(v___x_664_, 3, v___x_663_);
v___x_665_ = l_Lean_Syntax_node2(v___x_459_, v___x_465_, v___x_487_, v___x_617_);
v___x_666_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_664_, v___x_665_);
v___x_667_ = l_Lean_Syntax_node2(v___x_459_, v___x_607_, v___x_608_, v___x_666_);
v___x_668_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_667_);
v___x_669_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_668_);
v___x_670_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_669_);
v___x_671_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_670_);
v___x_672_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__142, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__142_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__142);
v___x_673_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__143));
v___x_674_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_673_, v_currMacroScope_456_);
v___x_675_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__146));
v___x_676_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_676_, 0, v___x_459_);
lean_ctor_set(v___x_676_, 1, v___x_672_);
lean_ctor_set(v___x_676_, 2, v___x_674_);
lean_ctor_set(v___x_676_, 3, v___x_675_);
v___x_677_ = l_Lean_Syntax_node3(v___x_459_, v___x_465_, v___x_487_, v___x_640_, v___x_487_);
v___x_678_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_676_, v___x_677_);
v___x_679_ = l_Lean_Syntax_node2(v___x_459_, v___x_607_, v___x_608_, v___x_678_);
v___x_680_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_679_);
v___x_681_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_680_);
v___x_682_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_681_);
v___x_683_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_682_);
v___x_684_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__148, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__148_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__148);
v___x_685_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__149));
v___x_686_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_685_, v_currMacroScope_456_);
v___x_687_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__152));
v___x_688_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_688_, 0, v___x_459_);
lean_ctor_set(v___x_688_, 1, v___x_684_);
lean_ctor_set(v___x_688_, 2, v___x_686_);
lean_ctor_set(v___x_688_, 3, v___x_687_);
v___x_689_ = l_Lean_Syntax_node4(v___x_459_, v___x_631_, v___x_511_, v___x_633_, v___x_635_, v___x_617_);
v___x_690_ = l_Lean_Syntax_node2(v___x_459_, v___x_629_, v___x_630_, v___x_689_);
v___x_691_ = l_Lean_Syntax_node3(v___x_459_, v___x_618_, v___x_627_, v___x_690_, v___x_639_);
lean_inc(v___x_691_);
v___x_692_ = l_Lean_Syntax_node4(v___x_459_, v___x_465_, v___x_487_, v___x_487_, v___x_487_, v___x_691_);
v___x_693_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_688_, v___x_692_);
v___x_694_ = l_Lean_Syntax_node2(v___x_459_, v___x_607_, v___x_608_, v___x_693_);
v___x_695_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_694_);
v___x_696_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_695_);
v___x_697_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_696_);
v___x_698_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_697_);
v___x_699_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__154, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__154_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__154);
v___x_700_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__155));
v___x_701_ = l_Lean_addMacroScope(v_quotContext_455_, v___x_700_, v_currMacroScope_456_);
v___x_702_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__158));
v___x_703_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_703_, 0, v___x_459_);
lean_ctor_set(v___x_703_, 1, v___x_699_);
lean_ctor_set(v___x_703_, 2, v___x_701_);
lean_ctor_set(v___x_703_, 3, v___x_702_);
v___x_704_ = l_Lean_Syntax_node4(v___x_459_, v___x_465_, v___x_487_, v___x_691_, v___x_487_, v___x_487_);
v___x_705_ = l_Lean_Syntax_node2(v___x_459_, v___x_478_, v___x_703_, v___x_704_);
v___x_706_ = l_Lean_Syntax_node2(v___x_459_, v___x_607_, v___x_608_, v___x_705_);
v___x_707_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_706_);
v___x_708_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_707_);
v___x_709_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_708_);
v___x_710_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_709_);
v___x_711_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__159));
v___x_712_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__160));
v___x_713_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_713_, 0, v___x_459_);
lean_ctor_set(v___x_713_, 1, v___x_711_);
v___x_714_ = l_Lean_Syntax_node3(v___x_459_, v___x_712_, v___x_713_, v___x_633_, v___x_633_);
v___x_715_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_714_);
v___x_716_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_715_);
v___x_717_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_716_);
v___x_718_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_717_);
v___x_719_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__161));
v___x_720_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__162));
v___x_721_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_721_, 0, v___x_459_);
lean_ctor_set(v___x_721_, 1, v___x_719_);
v___x_722_ = l_Lean_Syntax_node1(v___x_459_, v___x_720_, v___x_721_);
v___x_723_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_722_);
v___x_724_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_723_);
v___x_725_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_724_);
v___x_726_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_725_);
v___x_727_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__163));
v___x_728_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__164));
v___x_729_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_729_, 0, v___x_459_);
lean_ctor_set(v___x_729_, 1, v___x_727_);
v___x_730_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__166));
v___x_731_ = l_Lean_Syntax_node1(v___x_459_, v___x_730_, v___x_633_);
v___x_732_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___closed__167));
v___x_733_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_733_, 0, v___x_459_);
lean_ctor_set(v___x_733_, 1, v___x_732_);
v___x_734_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_733_);
v___x_735_ = l_Lean_Syntax_node6(v___x_459_, v___x_728_, v___x_729_, v___x_731_, v___x_633_, v___x_734_, v___x_633_, v___x_633_);
v___x_736_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_735_);
v___x_737_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_736_);
v___x_738_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_737_);
v___x_739_ = l_Lean_Syntax_node2(v___x_459_, v___x_472_, v___x_474_, v___x_738_);
v___x_740_ = lean_unsigned_to_nat(20u);
v___x_741_ = lean_mk_empty_array_with_capacity(v___x_740_);
v___x_742_ = lean_array_push(v___x_741_, v___x_494_);
v___x_743_ = lean_array_push(v___x_742_, v___x_505_);
v___x_744_ = lean_array_push(v___x_743_, v___x_517_);
v___x_745_ = lean_array_push(v___x_744_, v___x_528_);
v___x_746_ = lean_array_push(v___x_745_, v___x_539_);
v___x_747_ = lean_array_push(v___x_746_, v___x_550_);
v___x_748_ = lean_array_push(v___x_747_, v___x_561_);
v___x_749_ = lean_array_push(v___x_748_, v___x_572_);
v___x_750_ = lean_array_push(v___x_749_, v___x_583_);
v___x_751_ = lean_array_push(v___x_750_, v___x_594_);
v___x_752_ = lean_array_push(v___x_751_, v___x_605_);
v___x_753_ = lean_array_push(v___x_752_, v___x_647_);
v___x_754_ = lean_array_push(v___x_753_, v___x_659_);
v___x_755_ = lean_array_push(v___x_754_, v___x_671_);
v___x_756_ = lean_array_push(v___x_755_, v___x_683_);
v___x_757_ = lean_array_push(v___x_756_, v___x_698_);
v___x_758_ = lean_array_push(v___x_757_, v___x_710_);
v___x_759_ = lean_array_push(v___x_758_, v___x_718_);
v___x_760_ = lean_array_push(v___x_759_, v___x_726_);
v___x_761_ = lean_array_push(v___x_760_, v___x_739_);
v___x_762_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_762_, 0, v___x_459_);
lean_ctor_set(v___x_762_, 1, v___x_465_);
lean_ctor_set(v___x_762_, 2, v___x_761_);
v___x_763_ = l_Lean_Syntax_node2(v___x_459_, v___x_470_, v___x_471_, v___x_762_);
v___x_764_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_763_);
v___x_765_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_764_);
v___x_766_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_765_);
v___x_767_ = l_Lean_Syntax_node3(v___x_459_, v___x_466_, v___x_468_, v___x_766_, v___x_639_);
v___x_768_ = l_Lean_Syntax_node1(v___x_459_, v___x_465_, v___x_767_);
v___x_769_ = l_Lean_Syntax_node1(v___x_459_, v___x_464_, v___x_768_);
v___x_770_ = l_Lean_Syntax_node1(v___x_459_, v___x_463_, v___x_769_);
v___x_771_ = l_Lean_Syntax_node2(v___x_459_, v___x_461_, v___x_462_, v___x_770_);
v___x_772_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_772_, 0, v___x_771_);
lean_ctor_set(v___x_772_, 1, v_a_450_);
return v___x_772_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1___boxed(lean_object* v_x_773_, lean_object* v_a_774_, lean_object* v_a_775_){
_start:
{
lean_object* v_res_776_; 
v_res_776_ = lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__RequiresMono______macroRules__TensorEngine__Rules__tacticKr__tac__1(v_x_773_, v_a_774_, v_a_775_);
lean_dec_ref(v_a_774_);
return v_res_776_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_alignedGain_match__1_splitter___redArg(lean_object* v_____do__lift_777_, lean_object* v_h__1_778_, lean_object* v_h__2_779_){
_start:
{
if (lean_obj_tag(v_____do__lift_777_) == 1)
{
lean_object* v_tail_780_; 
v_tail_780_ = lean_ctor_get(v_____do__lift_777_, 1);
if (lean_obj_tag(v_tail_780_) == 0)
{
lean_object* v_head_781_; lean_object* v___x_782_; 
lean_dec(v_h__2_779_);
v_head_781_ = lean_ctor_get(v_____do__lift_777_, 0);
lean_inc(v_head_781_);
lean_dec_ref_known(v_____do__lift_777_, 2);
v___x_782_ = lean_apply_1(v_h__1_778_, v_head_781_);
return v___x_782_;
}
else
{
lean_object* v___x_783_; 
lean_dec(v_h__1_778_);
v___x_783_ = lean_apply_2(v_h__2_779_, v_____do__lift_777_, lean_box(0));
return v___x_783_;
}
}
else
{
lean_object* v___x_784_; 
lean_dec(v_h__1_778_);
v___x_784_ = lean_apply_2(v_h__2_779_, v_____do__lift_777_, lean_box(0));
return v___x_784_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_alignedGain_match__1_splitter(lean_object* v_motive_785_, lean_object* v_____do__lift_786_, lean_object* v_h__1_787_, lean_object* v_h__2_788_){
_start:
{
if (lean_obj_tag(v_____do__lift_786_) == 1)
{
lean_object* v_tail_789_; 
v_tail_789_ = lean_ctor_get(v_____do__lift_786_, 1);
if (lean_obj_tag(v_tail_789_) == 0)
{
lean_object* v_head_790_; lean_object* v___x_791_; 
lean_dec(v_h__2_788_);
v_head_790_ = lean_ctor_get(v_____do__lift_786_, 0);
lean_inc(v_head_790_);
lean_dec_ref_known(v_____do__lift_786_, 2);
v___x_791_ = lean_apply_1(v_h__1_787_, v_head_790_);
return v___x_791_;
}
else
{
lean_object* v___x_792_; 
lean_dec(v_h__1_787_);
v___x_792_ = lean_apply_2(v_h__2_788_, v_____do__lift_786_, lean_box(0));
return v___x_792_;
}
}
else
{
lean_object* v___x_793_; 
lean_dec(v_h__1_787_);
v___x_793_ = lean_apply_2(v_h__2_788_, v_____do__lift_786_, lean_box(0));
return v___x_793_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_l2Shift_match__1_splitter___redArg(lean_object* v_____do__lift_794_, lean_object* v_h__1_795_, lean_object* v_h__2_796_){
_start:
{
if (lean_obj_tag(v_____do__lift_794_) == 1)
{
lean_object* v_tail_797_; 
v_tail_797_ = lean_ctor_get(v_____do__lift_794_, 1);
if (lean_obj_tag(v_tail_797_) == 0)
{
lean_object* v_head_798_; lean_object* v___x_799_; 
lean_dec(v_h__2_796_);
v_head_798_ = lean_ctor_get(v_____do__lift_794_, 0);
lean_inc(v_head_798_);
lean_dec_ref_known(v_____do__lift_794_, 2);
v___x_799_ = lean_apply_1(v_h__1_795_, v_head_798_);
return v___x_799_;
}
else
{
lean_object* v___x_800_; 
lean_dec(v_h__1_795_);
v___x_800_ = lean_apply_2(v_h__2_796_, v_____do__lift_794_, lean_box(0));
return v___x_800_;
}
}
else
{
lean_object* v___x_801_; 
lean_dec(v_h__1_795_);
v___x_801_ = lean_apply_2(v_h__2_796_, v_____do__lift_794_, lean_box(0));
return v___x_801_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_l2Shift_match__1_splitter(lean_object* v_motive_802_, lean_object* v_____do__lift_803_, lean_object* v_h__1_804_, lean_object* v_h__2_805_){
_start:
{
if (lean_obj_tag(v_____do__lift_803_) == 1)
{
lean_object* v_tail_806_; 
v_tail_806_ = lean_ctor_get(v_____do__lift_803_, 1);
if (lean_obj_tag(v_tail_806_) == 0)
{
lean_object* v_head_807_; lean_object* v___x_808_; 
lean_dec(v_h__2_805_);
v_head_807_ = lean_ctor_get(v_____do__lift_803_, 0);
lean_inc(v_head_807_);
lean_dec_ref_known(v_____do__lift_803_, 2);
v___x_808_ = lean_apply_1(v_h__1_804_, v_head_807_);
return v___x_808_;
}
else
{
lean_object* v___x_809_; 
lean_dec(v_h__1_804_);
v___x_809_ = lean_apply_2(v_h__2_805_, v_____do__lift_803_, lean_box(0));
return v___x_809_;
}
}
else
{
lean_object* v___x_810_; 
lean_dec(v_h__1_804_);
v___x_810_ = lean_apply_2(v_h__2_805_, v_____do__lift_803_, lean_box(0));
return v___x_810_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_normOutput_match__1_splitter___redArg(lean_object* v_p_811_, lean_object* v_h__1_812_, lean_object* v_h__2_813_){
_start:
{
if (lean_obj_tag(v_p_811_) == 0)
{
lean_object* v___x_814_; lean_object* v___x_815_; 
lean_dec(v_h__1_812_);
v___x_814_ = lean_box(0);
v___x_815_ = lean_apply_1(v_h__2_813_, v___x_814_);
return v___x_815_;
}
else
{
lean_object* v_val_816_; lean_object* v___x_817_; 
lean_dec(v_h__2_813_);
v_val_816_ = lean_ctor_get(v_p_811_, 0);
lean_inc(v_val_816_);
lean_dec_ref_known(v_p_811_, 1);
v___x_817_ = lean_apply_1(v_h__1_812_, v_val_816_);
return v___x_817_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_normOutput_match__1_splitter(lean_object* v_motive_818_, lean_object* v_p_819_, lean_object* v_h__1_820_, lean_object* v_h__2_821_){
_start:
{
if (lean_obj_tag(v_p_819_) == 0)
{
lean_object* v___x_822_; lean_object* v___x_823_; 
lean_dec(v_h__1_820_);
v___x_822_ = lean_box(0);
v___x_823_ = lean_apply_1(v_h__2_821_, v___x_822_);
return v___x_823_;
}
else
{
lean_object* v_val_824_; lean_object* v___x_825_; 
lean_dec(v_h__2_821_);
v_val_824_ = lean_ctor_get(v_p_819_, 0);
lean_inc(v_val_824_);
lean_dec_ref_known(v_p_819_, 1);
v___x_825_ = lean_apply_1(v_h__1_820_, v_val_824_);
return v___x_825_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_hyperMixed_match__1_splitter___redArg(lean_object* v_x_826_, lean_object* v_h__1_827_, lean_object* v_h__2_828_){
_start:
{
if (lean_obj_tag(v_x_826_) == 1)
{
lean_object* v_val_829_; lean_object* v___x_830_; 
lean_dec(v_h__2_828_);
v_val_829_ = lean_ctor_get(v_x_826_, 0);
lean_inc(v_val_829_);
lean_dec_ref_known(v_x_826_, 1);
v___x_830_ = lean_apply_1(v_h__1_827_, v_val_829_);
return v___x_830_;
}
else
{
lean_object* v___x_831_; 
lean_dec(v_h__1_827_);
v___x_831_ = lean_apply_2(v_h__2_828_, v_x_826_, lean_box(0));
return v___x_831_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_hyperMixed_match__1_splitter(lean_object* v_motive_832_, lean_object* v_x_833_, lean_object* v_h__1_834_, lean_object* v_h__2_835_){
_start:
{
if (lean_obj_tag(v_x_833_) == 1)
{
lean_object* v_val_836_; lean_object* v___x_837_; 
lean_dec(v_h__2_835_);
v_val_836_ = lean_ctor_get(v_x_833_, 0);
lean_inc(v_val_836_);
lean_dec_ref_known(v_x_833_, 1);
v___x_837_ = lean_apply_1(v_h__1_834_, v_val_836_);
return v___x_837_;
}
else
{
lean_object* v___x_838_; 
lean_dec(v_h__1_834_);
v___x_838_ = lean_apply_2(v_h__2_835_, v_x_833_, lean_box(0));
return v___x_838_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_broadcastMeanOf_match__1_splitter___redArg(lean_object* v_x_839_, lean_object* v_h__1_840_, lean_object* v_h__2_841_){
_start:
{
if (lean_obj_tag(v_x_839_) == 0)
{
lean_object* v___x_842_; lean_object* v___x_843_; 
lean_dec(v_h__2_841_);
v___x_842_ = lean_box(0);
v___x_843_ = lean_apply_1(v_h__1_840_, v___x_842_);
return v___x_843_;
}
else
{
lean_object* v_val_844_; lean_object* v_snd_845_; lean_object* v_fst_846_; lean_object* v_fst_847_; lean_object* v_snd_848_; lean_object* v___x_849_; 
lean_dec(v_h__1_840_);
v_val_844_ = lean_ctor_get(v_x_839_, 0);
lean_inc(v_val_844_);
lean_dec_ref_known(v_x_839_, 1);
v_snd_845_ = lean_ctor_get(v_val_844_, 1);
lean_inc(v_snd_845_);
v_fst_846_ = lean_ctor_get(v_val_844_, 0);
lean_inc(v_fst_846_);
lean_dec(v_val_844_);
v_fst_847_ = lean_ctor_get(v_snd_845_, 0);
lean_inc(v_fst_847_);
v_snd_848_ = lean_ctor_get(v_snd_845_, 1);
lean_inc(v_snd_848_);
lean_dec(v_snd_845_);
v___x_849_ = lean_apply_3(v_h__2_841_, v_fst_846_, v_fst_847_, v_snd_848_);
return v___x_849_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_broadcastMeanOf_match__1_splitter(lean_object* v_motive_850_, lean_object* v_x_851_, lean_object* v_h__1_852_, lean_object* v_h__2_853_){
_start:
{
if (lean_obj_tag(v_x_851_) == 0)
{
lean_object* v___x_854_; lean_object* v___x_855_; 
lean_dec(v_h__2_853_);
v___x_854_ = lean_box(0);
v___x_855_ = lean_apply_1(v_h__1_852_, v___x_854_);
return v___x_855_;
}
else
{
lean_object* v_val_856_; lean_object* v_snd_857_; lean_object* v_fst_858_; lean_object* v_fst_859_; lean_object* v_snd_860_; lean_object* v___x_861_; 
lean_dec(v_h__1_852_);
v_val_856_ = lean_ctor_get(v_x_851_, 0);
lean_inc(v_val_856_);
lean_dec_ref_known(v_x_851_, 1);
v_snd_857_ = lean_ctor_get(v_val_856_, 1);
lean_inc(v_snd_857_);
v_fst_858_ = lean_ctor_get(v_val_856_, 0);
lean_inc(v_fst_858_);
lean_dec(v_val_856_);
v_fst_859_ = lean_ctor_get(v_snd_857_, 0);
lean_inc(v_fst_859_);
v_snd_860_ = lean_ctor_get(v_snd_857_, 1);
lean_inc(v_snd_860_);
lean_dec(v_snd_857_);
v___x_861_ = lean_apply_3(v_h__2_853_, v_fst_858_, v_fst_859_, v_snd_860_);
return v___x_861_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_propagationGain_match__1_splitter___redArg(lean_object* v_share_862_, lean_object* v_h__1_863_, lean_object* v_h__2_864_){
_start:
{
if (lean_obj_tag(v_share_862_) == 0)
{
lean_object* v___x_865_; lean_object* v___x_866_; 
lean_dec(v_h__2_864_);
v___x_865_ = lean_box(0);
v___x_866_ = lean_apply_1(v_h__1_863_, v___x_865_);
return v___x_866_;
}
else
{
lean_object* v_val_867_; lean_object* v___x_868_; 
lean_dec(v_h__1_863_);
v_val_867_ = lean_ctor_get(v_share_862_, 0);
lean_inc(v_val_867_);
lean_dec_ref_known(v_share_862_, 1);
v___x_868_ = lean_apply_1(v_h__2_864_, v_val_867_);
return v___x_868_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_propagationGain_match__1_splitter(lean_object* v_motive_869_, lean_object* v_share_870_, lean_object* v_h__1_871_, lean_object* v_h__2_872_){
_start:
{
if (lean_obj_tag(v_share_870_) == 0)
{
lean_object* v___x_873_; lean_object* v___x_874_; 
lean_dec(v_h__2_872_);
v___x_873_ = lean_box(0);
v___x_874_ = lean_apply_1(v_h__1_871_, v___x_873_);
return v___x_874_;
}
else
{
lean_object* v_val_875_; lean_object* v___x_876_; 
lean_dec(v_h__1_871_);
v_val_875_ = lean_ctor_get(v_share_870_, 0);
lean_inc(v_val_875_);
lean_dec_ref_known(v_share_870_, 1);
v___x_876_ = lean_apply_1(v_h__2_872_, v_val_875_);
return v___x_876_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_Env_var_match__1_splitter___redArg(lean_object* v_x_877_, lean_object* v_h__1_878_, lean_object* v_h__2_879_, lean_object* v_h__3_880_){
_start:
{
lean_object* v___x_881_; uint8_t v___x_882_; 
v___x_881_ = lean_unsigned_to_nat(0u);
v___x_882_ = lean_nat_dec_eq(v_x_877_, v___x_881_);
if (v___x_882_ == 0)
{
lean_object* v___x_883_; uint8_t v___x_884_; 
lean_dec(v_h__1_878_);
v___x_883_ = lean_unsigned_to_nat(1u);
v___x_884_ = lean_nat_dec_eq(v_x_877_, v___x_883_);
if (v___x_884_ == 0)
{
lean_object* v___x_885_; 
lean_dec(v_h__2_879_);
v___x_885_ = lean_apply_3(v_h__3_880_, v_x_877_, lean_box(0), lean_box(0));
return v___x_885_;
}
else
{
lean_object* v___x_886_; lean_object* v___x_887_; 
lean_dec(v_h__3_880_);
lean_dec(v_x_877_);
v___x_886_ = lean_box(0);
v___x_887_ = lean_apply_1(v_h__2_879_, v___x_886_);
return v___x_887_;
}
}
else
{
lean_object* v___x_888_; lean_object* v___x_889_; 
lean_dec(v_h__3_880_);
lean_dec(v_h__2_879_);
lean_dec(v_x_877_);
v___x_888_ = lean_box(0);
v___x_889_ = lean_apply_1(v_h__1_878_, v___x_888_);
return v___x_889_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_Env_var_match__1_splitter(lean_object* v_motive_890_, lean_object* v_x_891_, lean_object* v_h__1_892_, lean_object* v_h__2_893_, lean_object* v_h__3_894_){
_start:
{
lean_object* v___x_895_; uint8_t v___x_896_; 
v___x_895_ = lean_unsigned_to_nat(0u);
v___x_896_ = lean_nat_dec_eq(v_x_891_, v___x_895_);
if (v___x_896_ == 0)
{
lean_object* v___x_897_; uint8_t v___x_898_; 
lean_dec(v_h__1_892_);
v___x_897_ = lean_unsigned_to_nat(1u);
v___x_898_ = lean_nat_dec_eq(v_x_891_, v___x_897_);
if (v___x_898_ == 0)
{
lean_object* v___x_899_; 
lean_dec(v_h__2_893_);
v___x_899_ = lean_apply_3(v_h__3_894_, v_x_891_, lean_box(0), lean_box(0));
return v___x_899_;
}
else
{
lean_object* v___x_900_; lean_object* v___x_901_; 
lean_dec(v_h__3_894_);
lean_dec(v_x_891_);
v___x_900_ = lean_box(0);
v___x_901_ = lean_apply_1(v_h__2_893_, v___x_900_);
return v___x_901_;
}
}
else
{
lean_object* v___x_902_; lean_object* v___x_903_; 
lean_dec(v_h__3_894_);
lean_dec(v_h__2_893_);
lean_dec(v_x_891_);
v___x_902_ = lean_box(0);
v___x_903_ = lean_apply_1(v_h__1_892_, v___x_902_);
return v___x_903_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_Claim_coef_match__1_splitter___redArg(lean_object* v_x_904_, lean_object* v_h__1_905_, lean_object* v_h__2_906_){
_start:
{
if (lean_obj_tag(v_x_904_) == 0)
{
lean_object* v___x_907_; lean_object* v___x_908_; 
lean_dec(v_h__1_905_);
v___x_907_ = lean_box(0);
v___x_908_ = lean_apply_1(v_h__2_906_, v___x_907_);
return v___x_908_;
}
else
{
lean_object* v_val_909_; lean_object* v___x_910_; 
lean_dec(v_h__2_906_);
v_val_909_ = lean_ctor_get(v_x_904_, 0);
lean_inc(v_val_909_);
lean_dec_ref_known(v_x_904_, 1);
v___x_910_ = lean_apply_1(v_h__1_905_, v_val_909_);
return v___x_910_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_Claim_coef_match__1_splitter(lean_object* v_motive_911_, lean_object* v_x_912_, lean_object* v_h__1_913_, lean_object* v_h__2_914_){
_start:
{
if (lean_obj_tag(v_x_912_) == 0)
{
lean_object* v___x_915_; lean_object* v___x_916_; 
lean_dec(v_h__1_913_);
v___x_915_ = lean_box(0);
v___x_916_ = lean_apply_1(v_h__2_914_, v___x_915_);
return v___x_916_;
}
else
{
lean_object* v_val_917_; lean_object* v___x_918_; 
lean_dec(v_h__2_914_);
v_val_917_ = lean_ctor_get(v_x_912_, 0);
lean_inc(v_val_917_);
lean_dec_ref_known(v_x_912_, 1);
v___x_918_ = lean_apply_1(v_h__1_913_, v_val_917_);
return v___x_918_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_optTerm_match__1_splitter___redArg(lean_object* v_terms_919_, lean_object* v_h__1_920_, lean_object* v_h__2_921_){
_start:
{
if (lean_obj_tag(v_terms_919_) == 0)
{
lean_object* v___x_922_; lean_object* v___x_923_; 
lean_dec(v_h__2_921_);
v___x_922_ = lean_box(0);
v___x_923_ = lean_apply_1(v_h__1_920_, v___x_922_);
return v___x_923_;
}
else
{
lean_object* v___x_924_; 
lean_dec(v_h__1_920_);
v___x_924_ = lean_apply_2(v_h__2_921_, v_terms_919_, lean_box(0));
return v___x_924_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_optTerm_match__1_splitter(lean_object* v_motive_925_, lean_object* v_terms_926_, lean_object* v_h__1_927_, lean_object* v_h__2_928_){
_start:
{
if (lean_obj_tag(v_terms_926_) == 0)
{
lean_object* v___x_929_; lean_object* v___x_930_; 
lean_dec(v_h__2_928_);
v___x_929_ = lean_box(0);
v___x_930_ = lean_apply_1(v_h__1_927_, v___x_929_);
return v___x_930_;
}
else
{
lean_object* v___x_931_; 
lean_dec(v_h__1_927_);
v___x_931_ = lean_apply_2(v_h__2_928_, v_terms_926_, lean_box(0));
return v___x_931_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_eval_match__1_splitter___redArg(lean_object* v_count_932_, lean_object* v_h__1_933_, lean_object* v_h__2_934_){
_start:
{
if (lean_obj_tag(v_count_932_) == 1)
{
lean_object* v_val_935_; lean_object* v___x_936_; 
lean_dec(v_h__2_934_);
v_val_935_ = lean_ctor_get(v_count_932_, 0);
lean_inc(v_val_935_);
lean_dec_ref_known(v_count_932_, 1);
v___x_936_ = lean_apply_1(v_h__1_933_, v_val_935_);
return v___x_936_;
}
else
{
lean_object* v___x_937_; 
lean_dec(v_h__1_933_);
v___x_937_ = lean_apply_2(v_h__2_934_, v_count_932_, lean_box(0));
return v___x_937_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_eval_match__1_splitter(lean_object* v_motive_938_, lean_object* v_count_939_, lean_object* v_h__1_940_, lean_object* v_h__2_941_){
_start:
{
if (lean_obj_tag(v_count_939_) == 1)
{
lean_object* v_val_942_; lean_object* v___x_943_; 
lean_dec(v_h__2_941_);
v_val_942_ = lean_ctor_get(v_count_939_, 0);
lean_inc(v_val_942_);
lean_dec_ref_known(v_count_939_, 1);
v___x_943_ = lean_apply_1(v_h__1_940_, v_val_942_);
return v___x_943_;
}
else
{
lean_object* v___x_944_; 
lean_dec(v_h__1_940_);
v___x_944_ = lean_apply_2(v_h__2_941_, v_count_939_, lean_box(0));
return v___x_944_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__1_splitter___redArg(lean_object* v_x_945_, lean_object* v_h__1_946_, lean_object* v_h__2_947_){
_start:
{
if (lean_obj_tag(v_x_945_) == 1)
{
lean_object* v_val_948_; lean_object* v___x_949_; 
lean_dec(v_h__2_947_);
v_val_948_ = lean_ctor_get(v_x_945_, 0);
lean_inc(v_val_948_);
lean_dec_ref_known(v_x_945_, 1);
v___x_949_ = lean_apply_1(v_h__1_946_, v_val_948_);
return v___x_949_;
}
else
{
lean_object* v___x_950_; 
lean_dec(v_h__1_946_);
v___x_950_ = lean_apply_2(v_h__2_947_, v_x_945_, lean_box(0));
return v___x_950_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__1_splitter(lean_object* v_motive_951_, lean_object* v_x_952_, lean_object* v_h__1_953_, lean_object* v_h__2_954_){
_start:
{
if (lean_obj_tag(v_x_952_) == 1)
{
lean_object* v_val_955_; lean_object* v___x_956_; 
lean_dec(v_h__2_954_);
v_val_955_ = lean_ctor_get(v_x_952_, 0);
lean_inc(v_val_955_);
lean_dec_ref_known(v_x_952_, 1);
v___x_956_ = lean_apply_1(v_h__1_953_, v_val_955_);
return v___x_956_;
}
else
{
lean_object* v___x_957_; 
lean_dec(v_h__1_953_);
v___x_957_ = lean_apply_2(v_h__2_954_, v_x_952_, lean_box(0));
return v___x_957_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__3_splitter___redArg(lean_object* v_dx_958_, lean_object* v_h__1_959_, lean_object* v_h__2_960_){
_start:
{
if (lean_obj_tag(v_dx_958_) == 0)
{
lean_object* v___x_961_; lean_object* v___x_962_; 
lean_dec(v_h__2_960_);
v___x_961_ = lean_box(0);
v___x_962_ = lean_apply_1(v_h__1_959_, v___x_961_);
return v___x_962_;
}
else
{
lean_object* v_val_963_; lean_object* v___x_964_; 
lean_dec(v_h__1_959_);
v_val_963_ = lean_ctor_get(v_dx_958_, 0);
lean_inc(v_val_963_);
lean_dec_ref_known(v_dx_958_, 1);
v___x_964_ = lean_apply_1(v_h__2_960_, v_val_963_);
return v___x_964_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__3_splitter(lean_object* v_motive_965_, lean_object* v_dx_966_, lean_object* v_h__1_967_, lean_object* v_h__2_968_){
_start:
{
if (lean_obj_tag(v_dx_966_) == 0)
{
lean_object* v___x_969_; lean_object* v___x_970_; 
lean_dec(v_h__2_968_);
v___x_969_ = lean_box(0);
v___x_970_ = lean_apply_1(v_h__1_967_, v___x_969_);
return v___x_970_;
}
else
{
lean_object* v_val_971_; lean_object* v___x_972_; 
lean_dec(v_h__1_967_);
v_val_971_ = lean_ctor_get(v_dx_966_, 0);
lean_inc(v_val_971_);
lean_dec_ref_known(v_dx_966_, 1);
v___x_972_ = lean_apply_1(v_h__2_968_, v_val_971_);
return v___x_972_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__5_splitter___redArg(lean_object* v_dscore_973_, lean_object* v_normalizer_974_, lean_object* v_h__1_975_, lean_object* v_h__2_976_){
_start:
{
if (lean_obj_tag(v_dscore_973_) == 1)
{
if (lean_obj_tag(v_normalizer_974_) == 1)
{
lean_object* v_val_977_; lean_object* v_val_978_; lean_object* v___x_979_; 
lean_dec(v_h__2_976_);
v_val_977_ = lean_ctor_get(v_dscore_973_, 0);
lean_inc(v_val_977_);
lean_dec_ref_known(v_dscore_973_, 1);
v_val_978_ = lean_ctor_get(v_normalizer_974_, 0);
lean_inc(v_val_978_);
lean_dec_ref_known(v_normalizer_974_, 1);
v___x_979_ = lean_apply_2(v_h__1_975_, v_val_977_, v_val_978_);
return v___x_979_;
}
else
{
lean_object* v___x_980_; 
lean_dec(v_h__1_975_);
v___x_980_ = lean_apply_3(v_h__2_976_, v_dscore_973_, v_normalizer_974_, lean_box(0));
return v___x_980_;
}
}
else
{
lean_object* v___x_981_; 
lean_dec(v_h__1_975_);
v___x_981_ = lean_apply_3(v_h__2_976_, v_dscore_973_, v_normalizer_974_, lean_box(0));
return v___x_981_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__5_splitter(lean_object* v_motive_982_, lean_object* v_dscore_983_, lean_object* v_normalizer_984_, lean_object* v_h__1_985_, lean_object* v_h__2_986_){
_start:
{
if (lean_obj_tag(v_dscore_983_) == 1)
{
if (lean_obj_tag(v_normalizer_984_) == 1)
{
lean_object* v_val_987_; lean_object* v_val_988_; lean_object* v___x_989_; 
lean_dec(v_h__2_986_);
v_val_987_ = lean_ctor_get(v_dscore_983_, 0);
lean_inc(v_val_987_);
lean_dec_ref_known(v_dscore_983_, 1);
v_val_988_ = lean_ctor_get(v_normalizer_984_, 0);
lean_inc(v_val_988_);
lean_dec_ref_known(v_normalizer_984_, 1);
v___x_989_ = lean_apply_2(v_h__1_985_, v_val_987_, v_val_988_);
return v___x_989_;
}
else
{
lean_object* v___x_990_; 
lean_dec(v_h__1_985_);
v___x_990_ = lean_apply_3(v_h__2_986_, v_dscore_983_, v_normalizer_984_, lean_box(0));
return v___x_990_;
}
}
else
{
lean_object* v___x_991_; 
lean_dec(v_h__1_985_);
v___x_991_ = lean_apply_3(v_h__2_986_, v_dscore_983_, v_normalizer_984_, lean_box(0));
return v___x_991_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__9_splitter___redArg(lean_object* v_x_992_, lean_object* v_h__1_993_){
_start:
{
lean_object* v_fst_994_; lean_object* v_snd_995_; lean_object* v___x_996_; 
v_fst_994_ = lean_ctor_get(v_x_992_, 0);
lean_inc(v_fst_994_);
v_snd_995_ = lean_ctor_get(v_x_992_, 1);
lean_inc(v_snd_995_);
lean_dec_ref(v_x_992_);
v___x_996_ = lean_apply_2(v_h__1_993_, v_fst_994_, v_snd_995_);
return v___x_996_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__9_splitter(lean_object* v_motive_997_, lean_object* v_x_998_, lean_object* v_h__1_999_){
_start:
{
lean_object* v_fst_1000_; lean_object* v_snd_1001_; lean_object* v___x_1002_; 
v_fst_1000_ = lean_ctor_get(v_x_998_, 0);
lean_inc(v_fst_1000_);
v_snd_1001_ = lean_ctor_get(v_x_998_, 1);
lean_inc(v_snd_1001_);
lean_dec_ref(v_x_998_);
v___x_1002_ = lean_apply_2(v_h__1_999_, v_fst_1000_, v_snd_1001_);
return v___x_1002_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__11_splitter___redArg(lean_object* v_dStream_1003_, lean_object* v_h__1_1004_, lean_object* v_h__2_1005_){
_start:
{
if (lean_obj_tag(v_dStream_1003_) == 0)
{
lean_object* v___x_1006_; lean_object* v___x_1007_; 
lean_dec(v_h__1_1004_);
v___x_1006_ = lean_box(0);
v___x_1007_ = lean_apply_1(v_h__2_1005_, v___x_1006_);
return v___x_1007_;
}
else
{
lean_object* v_val_1008_; lean_object* v___x_1009_; 
lean_dec(v_h__2_1005_);
v_val_1008_ = lean_ctor_get(v_dStream_1003_, 0);
lean_inc(v_val_1008_);
lean_dec_ref_known(v_dStream_1003_, 1);
v___x_1009_ = lean_apply_1(v_h__1_1004_, v_val_1008_);
return v___x_1009_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__11_splitter(lean_object* v_motive_1010_, lean_object* v_dStream_1011_, lean_object* v_h__1_1012_, lean_object* v_h__2_1013_){
_start:
{
if (lean_obj_tag(v_dStream_1011_) == 0)
{
lean_object* v___x_1014_; lean_object* v___x_1015_; 
lean_dec(v_h__1_1012_);
v___x_1014_ = lean_box(0);
v___x_1015_ = lean_apply_1(v_h__2_1013_, v___x_1014_);
return v___x_1015_;
}
else
{
lean_object* v_val_1016_; lean_object* v___x_1017_; 
lean_dec(v_h__2_1013_);
v_val_1016_ = lean_ctor_get(v_dStream_1011_, 0);
lean_inc(v_val_1016_);
lean_dec_ref_known(v_dStream_1011_, 1);
v___x_1017_ = lean_apply_1(v_h__1_1012_, v_val_1016_);
return v___x_1017_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__13_splitter___redArg(lean_object* v_x_1018_, lean_object* v_h__1_1019_, lean_object* v_h__2_1020_){
_start:
{
if (lean_obj_tag(v_x_1018_) == 0)
{
lean_object* v___x_1021_; lean_object* v___x_1022_; 
lean_dec(v_h__1_1019_);
v___x_1021_ = lean_box(0);
v___x_1022_ = lean_apply_1(v_h__2_1020_, v___x_1021_);
return v___x_1022_;
}
else
{
lean_object* v_val_1023_; lean_object* v___x_1024_; 
lean_dec(v_h__2_1020_);
v_val_1023_ = lean_ctor_get(v_x_1018_, 0);
lean_inc(v_val_1023_);
lean_dec_ref_known(v_x_1018_, 1);
v___x_1024_ = lean_apply_1(v_h__1_1019_, v_val_1023_);
return v___x_1024_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_RequiresMono_0__TensorEngine_Rules_delta_match__13_splitter(lean_object* v_motive_1025_, lean_object* v_x_1026_, lean_object* v_h__1_1027_, lean_object* v_h__2_1028_){
_start:
{
if (lean_obj_tag(v_x_1026_) == 0)
{
lean_object* v___x_1029_; lean_object* v___x_1030_; 
lean_dec(v_h__1_1027_);
v___x_1029_ = lean_box(0);
v___x_1030_ = lean_apply_1(v_h__2_1028_, v___x_1029_);
return v___x_1030_;
}
else
{
lean_object* v_val_1031_; lean_object* v___x_1032_; 
lean_dec(v_h__2_1028_);
v_val_1031_ = lean_ctor_get(v_x_1026_, 0);
lean_inc(v_val_1031_);
lean_dec_ref_known(v_x_1026_, 1);
v___x_1032_ = lean_apply_1(v_h__1_1027_, v_val_1031_);
return v___x_1032_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_BackwardBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward3Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GenRules(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Delta(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_RequiresMono(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_BackwardBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward3Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GenRules(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Delta(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
