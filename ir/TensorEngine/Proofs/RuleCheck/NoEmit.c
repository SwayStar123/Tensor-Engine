// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.NoEmit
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
lean_object* l_Lean_Name_mkStr1(lean_object*);
lean_object* l_String_toRawSubstring_x27(lean_object*);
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_oneTerm_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_oneTerm_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "TensorEngine"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "Rules"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "tacticKe_tac"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__2_value),LEAN_SCALAR_PTR_LITERAL(229, 166, 38, 9, 147, 222, 232, 131)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "ke_tac"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 8, .m_other = 1, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__4_value),LEAN_SCALAR_PTR_LITERAL(0, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__3_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__6_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticKe__tac = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Tactic"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "repeat'"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(199, 67, 182, 138, 186, 187, 207, 59)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "tacticSeq"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__6_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__6_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__6_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__6_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__6_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__6_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(212, 140, 85, 215, 241, 69, 7, 118)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "tacticSeq1Indented"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__8_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__8_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__8_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__8_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__8_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__8_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__7_value),LEAN_SCALAR_PTR_LITERAL(223, 90, 160, 238, 133, 180, 23, 239)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__9_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__10_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "paren"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__12_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__12_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__12_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__12_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__12_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__12_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__11_value),LEAN_SCALAR_PTR_LITERAL(117, 253, 122, 28, 77, 248, 149, 120)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__12_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "("};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "first"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__15_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__15_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__15_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__15_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__15_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__15_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__14_value),LEAN_SCALAR_PTR_LITERAL(59, 232, 35, 17, 172, 62, 48, 174)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__15_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "group"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(206, 113, 20, 57, 188, 177, 187, 30)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "|"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__18_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__19_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__20_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__20_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__20_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__20_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__20_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__20_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__19_value),LEAN_SCALAR_PTR_LITERAL(108, 106, 111, 83, 219, 207, 32, 208)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__20_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Term"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__21_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "app"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__22_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__23_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__23_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__23_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__23_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__23_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__23_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__22_value),LEAN_SCALAR_PTR_LITERAL(69, 118, 10, 41, 220, 156, 243, 179)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__23_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "ke_pure"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__24_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__25;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(9, 85, 59, 22, 36, 137, 241, 87)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__26_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__27_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__27_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__27_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__27_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(250, 108, 45, 167, 148, 179, 6, 102)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__27_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__27_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__28_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__28_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__29_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "hole"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__30_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__31_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__31_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__31_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__31_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__31_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__31_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__30_value),LEAN_SCALAR_PTR_LITERAL(135, 134, 219, 115, 97, 130, 74, 55)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__31_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "_"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__32_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "ke_throw"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__33_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__34;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__33_value),LEAN_SCALAR_PTR_LITERAL(201, 209, 72, 4, 98, 61, 41, 47)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__35_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__36_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__36_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__36_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__36_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__33_value),LEAN_SCALAR_PTR_LITERAL(186, 213, 161, 234, 206, 167, 230, 199)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__36_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__36_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__37_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__37_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__38 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__38_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "ke_need"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__39 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__39_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__40;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__39_value),LEAN_SCALAR_PTR_LITERAL(24, 146, 186, 119, 119, 233, 250, 41)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__41 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__41_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__42_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__42_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__42_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__42_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__39_value),LEAN_SCALAR_PTR_LITERAL(59, 163, 113, 190, 83, 180, 180, 28)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__42 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__42_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__42_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__43 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__43_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__43_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__44 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__44_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "ke_requireLe"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__45 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__45_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__46_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__46;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__45_value),LEAN_SCALAR_PTR_LITERAL(240, 19, 55, 94, 68, 243, 4, 144)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__47 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__47_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__48_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__48_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__48_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__48_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__45_value),LEAN_SCALAR_PTR_LITERAL(19, 25, 31, 221, 0, 76, 237, 236)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__48 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__48_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__49_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__48_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__49 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__49_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__49_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__50 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__50_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "ke_present"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__51 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__51_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__52_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__52;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__51_value),LEAN_SCALAR_PTR_LITERAL(87, 204, 104, 236, 46, 195, 172, 94)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__53 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__53_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__54_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__54_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__54_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__54_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__51_value),LEAN_SCALAR_PTR_LITERAL(252, 35, 207, 17, 243, 200, 244, 20)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__54 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__54_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__55_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__54_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__55 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__55_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__55_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__56 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__56_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__57_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "ke_exponent"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__57 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__57_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__58_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__58;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__59_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__57_value),LEAN_SCALAR_PTR_LITERAL(161, 134, 0, 47, 78, 9, 191, 110)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__59 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__59_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__60_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__60_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__60_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__60_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__57_value),LEAN_SCALAR_PTR_LITERAL(50, 201, 21, 58, 0, 45, 174, 59)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__60 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__60_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__61_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__60_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__61 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__61_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__62_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__61_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__62 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__62_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__63_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "ke_lift"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__63 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__63_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__64_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__64;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__65_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__63_value),LEAN_SCALAR_PTR_LITERAL(242, 47, 166, 236, 162, 221, 232, 197)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__65 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__65_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__66_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__66_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__66_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__66_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__66_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__63_value),LEAN_SCALAR_PTR_LITERAL(97, 5, 246, 111, 107, 250, 194, 206)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__66 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__66_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__67_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__66_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__67 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__67_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__68_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__67_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__68 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__68_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__69_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "ke_requireAll"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__69 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__69_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__70_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__70;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__71_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__69_value),LEAN_SCALAR_PTR_LITERAL(210, 71, 99, 126, 136, 22, 125, 9)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__71 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__71_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__72_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__72_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__72_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__72_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__72_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__69_value),LEAN_SCALAR_PTR_LITERAL(129, 126, 246, 39, 220, 157, 1, 214)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__72 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__72_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__73_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__72_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__73 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__73_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__74_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__73_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__74 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__74_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__75_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "ke_oneTerm"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__75 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__75_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__76_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__76;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__77_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__75_value),LEAN_SCALAR_PTR_LITERAL(39, 68, 43, 22, 225, 235, 36, 185)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__77 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__77_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__78_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__78_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__78_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__78_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__78_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__75_value),LEAN_SCALAR_PTR_LITERAL(172, 11, 31, 113, 200, 238, 234, 106)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__78 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__78_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__79_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__78_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__79 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__79_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__80_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__79_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__80 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__80_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__81_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "refine"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__81 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__81_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__82_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__82_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__82_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__82_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__82_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__82_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__82_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__81_value),LEAN_SCALAR_PTR_LITERAL(49, 130, 130, 160, 131, 48, 178, 245)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__82 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__82_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__83_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "ke_bind"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__83 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__83_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__84_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__84;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__85_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__83_value),LEAN_SCALAR_PTR_LITERAL(2, 113, 6, 69, 232, 101, 210, 251)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__85 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__85_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__86_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__86_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__86_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__86_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__86_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__83_value),LEAN_SCALAR_PTR_LITERAL(209, 207, 78, 121, 31, 223, 234, 59)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__86 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__86_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__87_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__86_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__87 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__87_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__88_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__87_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__88 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__88_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__89_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "syntheticHole"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__89 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__89_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__90_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__90_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__90_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__90_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__90_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__90_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__90_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__89_value),LEAN_SCALAR_PTR_LITERAL(218, 189, 67, 60, 211, 196, 112, 165)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__90 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__90_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__91_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "\?"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__91 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__91_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__92_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__92_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__92_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__92_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__92_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__92_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__92_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__11_value),LEAN_SCALAR_PTR_LITERAL(124, 9, 161, 194, 227, 100, 20, 110)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__92 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__92_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__93_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "hygienicLParen"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__93 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__93_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__94_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__94_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__94_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__94_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__94_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__94_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__94_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__93_value),LEAN_SCALAR_PTR_LITERAL(41, 104, 206, 51, 21, 254, 100, 101)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__94 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__94_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__95_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "hygieneInfo"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__95 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__95_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__96_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__95_value),LEAN_SCALAR_PTR_LITERAL(27, 64, 36, 144, 170, 151, 255, 136)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__96 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__96_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__97_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__97 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__97_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__98_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__98;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__99_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__99_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__99_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__99 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__99_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__100_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__99_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__100 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__100_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__101_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Claims"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__101 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__101_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__102_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__102_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__102_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__102_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__102_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__101_value),LEAN_SCALAR_PTR_LITERAL(107, 86, 92, 125, 110, 102, 174, 65)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__102 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__102_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__103_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__102_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__103 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__103_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__104_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "Exp"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__104 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__104_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__105_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__105_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__105_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__105_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__105_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__104_value),LEAN_SCALAR_PTR_LITERAL(55, 30, 168, 112, 244, 74, 75, 64)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__105 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__105_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__106_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__105_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__106 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__106_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__107_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__106_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__107 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__107_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__108_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__103_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__107_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__108 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__108_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__109_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__100_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__108_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__109 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__109_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__110_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "fun"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__110 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__110_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__111_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__111_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__111_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__111_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__111_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__111_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__111_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__110_value),LEAN_SCALAR_PTR_LITERAL(249, 155, 133, 242, 71, 132, 191, 97)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__111 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__111_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__112_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "basicFun"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__112 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__112_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__113_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__113_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__113_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__113_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__113_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__113_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__113_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__112_value),LEAN_SCALAR_PTR_LITERAL(209, 134, 40, 160, 122, 195, 31, 223)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__113 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__113_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__114_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__114;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__115_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "=>"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__115 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__115_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__116_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ")"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__116 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__116_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__117_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "ke_ite"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__117 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__117_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__118_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__118;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__119_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__117_value),LEAN_SCALAR_PTR_LITERAL(12, 153, 224, 163, 200, 117, 235, 240)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__119 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__119_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__120_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__120_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__120_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__120_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__120_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__117_value),LEAN_SCALAR_PTR_LITERAL(199, 182, 137, 187, 62, 238, 44, 176)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__120 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__120_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__121_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__120_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__121 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__121_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__122_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__121_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__122 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__122_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__123_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "ke_map"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__123 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__123_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__124_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__124;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__125_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__123_value),LEAN_SCALAR_PTR_LITERAL(13, 56, 51, 67, 39, 235, 50, 205)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__125 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__125_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__126_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__126_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__126_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__126_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__126_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__123_value),LEAN_SCALAR_PTR_LITERAL(70, 211, 166, 162, 116, 89, 8, 170)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__126 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__126_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__127_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__126_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__127 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__127_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__128_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__127_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__128 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__128_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__129_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "ke_mapM"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__129 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__129_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__130_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__130;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__131_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__129_value),LEAN_SCALAR_PTR_LITERAL(207, 164, 156, 125, 173, 101, 117, 254)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__131 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__131_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__132_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__132_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__132_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__132_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__132_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__129_value),LEAN_SCALAR_PTR_LITERAL(180, 193, 74, 178, 60, 249, 120, 59)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__132 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__132_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__133_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__132_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__133 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__133_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__134_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__133_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__134 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__134_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__135_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "ke_forIn"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__135 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__135_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__136_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__136;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__137_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__135_value),LEAN_SCALAR_PTR_LITERAL(154, 228, 42, 165, 4, 251, 87, 208)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__137 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__137_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__138_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__138_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__138_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__138_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__138_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__135_value),LEAN_SCALAR_PTR_LITERAL(105, 7, 241, 222, 109, 210, 197, 132)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__138 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__138_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__139_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__138_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__139 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__139_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__140_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__139_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__140 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__140_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__141_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "ke_foldlM"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__141 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__141_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__142_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__142;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__143_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__141_value),LEAN_SCALAR_PTR_LITERAL(82, 51, 14, 124, 54, 246, 204, 144)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__143 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__143_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__144_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__144_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__144_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__144_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__144_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__141_value),LEAN_SCALAR_PTR_LITERAL(1, 2, 79, 36, 69, 217, 228, 80)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__144 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__144_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__145_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__144_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__145 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__145_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__146_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__145_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__146 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__146_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__147_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "split"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__147 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__147_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__148_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__148_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__148_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__148_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__148_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__148_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__148_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__147_value),LEAN_SCALAR_PTR_LITERAL(104, 58, 38, 157, 113, 69, 9, 24)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__148 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__148_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__149_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "assumption"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__149 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__149_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__150_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__150_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__150_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__150_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__150_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__150_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__150_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__149_value),LEAN_SCALAR_PTR_LITERAL(240, 50, 167, 190, 65, 82, 149, 231)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__150 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__150_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__151_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "dsimp"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__151 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__151_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__152_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__152_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__152_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__152_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__152_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__152_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__152_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__151_value),LEAN_SCALAR_PTR_LITERAL(246, 53, 215, 155, 171, 182, 123, 76)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__152 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__152_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__153_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "optConfig"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__153 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__153_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__154_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__154_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__154_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__154_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__154_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__154_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__154_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__153_value),LEAN_SCALAR_PTR_LITERAL(137, 208, 10, 74, 108, 50, 106, 48)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__154 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__154_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__155_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "only"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__155 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__155_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_alignedGain_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_alignedGain_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_l2Shift_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_l2Shift_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_normOutput_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_normOutput_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_broadcastMeanOf_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_broadcastMeanOf_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_propagationGain_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_propagationGain_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Cond_emitFree(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Cases_emitFree(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Args_emitFree(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_emitFree___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_emitFree___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_emitFree___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_emitFree___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Env_var_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Env_var_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_optTerm_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_optTerm_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Claim_coef_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Claim_coef_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Expr_emitFree_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Expr_emitFree_match__1_splitter___redArg___boxed(lean_object**);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Expr_emitFree_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Expr_emitFree_match__1_splitter___boxed(lean_object**);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_eval_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_eval_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Args_emitFree_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Args_emitFree_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Cases_emitFree_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Cases_emitFree_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Cond_emitFree_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Cond_emitFree_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_hyperMixed_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_hyperMixed_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__3_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__3_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__5_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__5_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__9_splitter___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__9_splitter(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__11_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__11_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__13_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__13_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_oneTerm_match__1_splitter___redArg(lean_object* v_terms_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_oneTerm_match__1_splitter(lean_object* v_motive_9_, lean_object* v_terms_10_, lean_object* v_h__1_11_, lean_object* v_h__2_12_){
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
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__25(void){
_start:
{
lean_object* v___x_89_; lean_object* v___x_90_; 
v___x_89_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__24));
v___x_90_ = l_String_toRawSubstring_x27(v___x_89_);
return v___x_90_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__34(void){
_start:
{
lean_object* v___x_111_; lean_object* v___x_112_; 
v___x_111_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__33));
v___x_112_ = l_String_toRawSubstring_x27(v___x_111_);
return v___x_112_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__40(void){
_start:
{
lean_object* v___x_126_; lean_object* v___x_127_; 
v___x_126_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__39));
v___x_127_ = l_String_toRawSubstring_x27(v___x_126_);
return v___x_127_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__46(void){
_start:
{
lean_object* v___x_141_; lean_object* v___x_142_; 
v___x_141_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__45));
v___x_142_ = l_String_toRawSubstring_x27(v___x_141_);
return v___x_142_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__52(void){
_start:
{
lean_object* v___x_156_; lean_object* v___x_157_; 
v___x_156_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__51));
v___x_157_ = l_String_toRawSubstring_x27(v___x_156_);
return v___x_157_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__58(void){
_start:
{
lean_object* v___x_171_; lean_object* v___x_172_; 
v___x_171_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__57));
v___x_172_ = l_String_toRawSubstring_x27(v___x_171_);
return v___x_172_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__64(void){
_start:
{
lean_object* v___x_186_; lean_object* v___x_187_; 
v___x_186_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__63));
v___x_187_ = l_String_toRawSubstring_x27(v___x_186_);
return v___x_187_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__70(void){
_start:
{
lean_object* v___x_201_; lean_object* v___x_202_; 
v___x_201_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__69));
v___x_202_ = l_String_toRawSubstring_x27(v___x_201_);
return v___x_202_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__76(void){
_start:
{
lean_object* v___x_216_; lean_object* v___x_217_; 
v___x_216_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__75));
v___x_217_ = l_String_toRawSubstring_x27(v___x_216_);
return v___x_217_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__84(void){
_start:
{
lean_object* v___x_237_; lean_object* v___x_238_; 
v___x_237_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__83));
v___x_238_ = l_String_toRawSubstring_x27(v___x_237_);
return v___x_238_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__98(void){
_start:
{
lean_object* v___x_273_; lean_object* v___x_274_; 
v___x_273_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__97));
v___x_274_ = l_String_toRawSubstring_x27(v___x_273_);
return v___x_274_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__114(void){
_start:
{
lean_object* v___x_315_; 
v___x_315_ = l_Array_mkArray0(lean_box(0));
return v___x_315_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__118(void){
_start:
{
lean_object* v___x_319_; lean_object* v___x_320_; 
v___x_319_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__117));
v___x_320_ = l_String_toRawSubstring_x27(v___x_319_);
return v___x_320_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__124(void){
_start:
{
lean_object* v___x_334_; lean_object* v___x_335_; 
v___x_334_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__123));
v___x_335_ = l_String_toRawSubstring_x27(v___x_334_);
return v___x_335_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__130(void){
_start:
{
lean_object* v___x_349_; lean_object* v___x_350_; 
v___x_349_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__129));
v___x_350_ = l_String_toRawSubstring_x27(v___x_349_);
return v___x_350_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__136(void){
_start:
{
lean_object* v___x_364_; lean_object* v___x_365_; 
v___x_364_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__135));
v___x_365_ = l_String_toRawSubstring_x27(v___x_364_);
return v___x_365_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__142(void){
_start:
{
lean_object* v___x_379_; lean_object* v___x_380_; 
v___x_379_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__141));
v___x_380_ = l_String_toRawSubstring_x27(v___x_379_);
return v___x_380_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1(lean_object* v_x_418_, lean_object* v_a_419_, lean_object* v_a_420_){
_start:
{
lean_object* v___x_421_; uint8_t v___x_422_; 
v___x_421_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_tacticKe__tac___closed__3));
v___x_422_ = l_Lean_Syntax_isOfKind(v_x_418_, v___x_421_);
if (v___x_422_ == 0)
{
lean_object* v___x_423_; lean_object* v___x_424_; 
v___x_423_ = lean_box(1);
v___x_424_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_424_, 0, v___x_423_);
lean_ctor_set(v___x_424_, 1, v_a_420_);
return v___x_424_;
}
else
{
lean_object* v_quotContext_425_; lean_object* v_currMacroScope_426_; lean_object* v_ref_427_; uint8_t v___x_428_; lean_object* v___x_429_; lean_object* v___x_430_; lean_object* v___x_431_; lean_object* v___x_432_; lean_object* v___x_433_; lean_object* v___x_434_; lean_object* v___x_435_; lean_object* v___x_436_; lean_object* v___x_437_; lean_object* v___x_438_; lean_object* v___x_439_; lean_object* v___x_440_; lean_object* v___x_441_; lean_object* v___x_442_; lean_object* v___x_443_; lean_object* v___x_444_; lean_object* v___x_445_; lean_object* v___x_446_; lean_object* v___x_447_; lean_object* v___x_448_; lean_object* v___x_449_; lean_object* v___x_450_; lean_object* v___x_451_; lean_object* v___x_452_; lean_object* v___x_453_; lean_object* v___x_454_; lean_object* v___x_455_; lean_object* v___x_456_; lean_object* v___x_457_; lean_object* v___x_458_; lean_object* v___x_459_; lean_object* v___x_460_; lean_object* v___x_461_; lean_object* v___x_462_; lean_object* v___x_463_; lean_object* v___x_464_; lean_object* v___x_465_; lean_object* v___x_466_; lean_object* v___x_467_; lean_object* v___x_468_; lean_object* v___x_469_; lean_object* v___x_470_; lean_object* v___x_471_; lean_object* v___x_472_; lean_object* v___x_473_; lean_object* v___x_474_; lean_object* v___x_475_; lean_object* v___x_476_; lean_object* v___x_477_; lean_object* v___x_478_; lean_object* v___x_479_; lean_object* v___x_480_; lean_object* v___x_481_; lean_object* v___x_482_; lean_object* v___x_483_; lean_object* v___x_484_; lean_object* v___x_485_; lean_object* v___x_486_; lean_object* v___x_487_; lean_object* v___x_488_; lean_object* v___x_489_; lean_object* v___x_490_; lean_object* v___x_491_; lean_object* v___x_492_; lean_object* v___x_493_; lean_object* v___x_494_; lean_object* v___x_495_; lean_object* v___x_496_; lean_object* v___x_497_; lean_object* v___x_498_; lean_object* v___x_499_; lean_object* v___x_500_; lean_object* v___x_501_; lean_object* v___x_502_; lean_object* v___x_503_; lean_object* v___x_504_; lean_object* v___x_505_; lean_object* v___x_506_; lean_object* v___x_507_; lean_object* v___x_508_; lean_object* v___x_509_; lean_object* v___x_510_; lean_object* v___x_511_; lean_object* v___x_512_; lean_object* v___x_513_; lean_object* v___x_514_; lean_object* v___x_515_; lean_object* v___x_516_; lean_object* v___x_517_; lean_object* v___x_518_; lean_object* v___x_519_; lean_object* v___x_520_; lean_object* v___x_521_; lean_object* v___x_522_; lean_object* v___x_523_; lean_object* v___x_524_; lean_object* v___x_525_; lean_object* v___x_526_; lean_object* v___x_527_; lean_object* v___x_528_; lean_object* v___x_529_; lean_object* v___x_530_; lean_object* v___x_531_; lean_object* v___x_532_; lean_object* v___x_533_; lean_object* v___x_534_; lean_object* v___x_535_; lean_object* v___x_536_; lean_object* v___x_537_; lean_object* v___x_538_; lean_object* v___x_539_; lean_object* v___x_540_; lean_object* v___x_541_; lean_object* v___x_542_; lean_object* v___x_543_; lean_object* v___x_544_; lean_object* v___x_545_; lean_object* v___x_546_; lean_object* v___x_547_; lean_object* v___x_548_; lean_object* v___x_549_; lean_object* v___x_550_; lean_object* v___x_551_; lean_object* v___x_552_; lean_object* v___x_553_; lean_object* v___x_554_; lean_object* v___x_555_; lean_object* v___x_556_; lean_object* v___x_557_; lean_object* v___x_558_; lean_object* v___x_559_; lean_object* v___x_560_; lean_object* v___x_561_; lean_object* v___x_562_; lean_object* v___x_563_; lean_object* v___x_564_; lean_object* v___x_565_; lean_object* v___x_566_; lean_object* v___x_567_; lean_object* v___x_568_; lean_object* v___x_569_; lean_object* v___x_570_; lean_object* v___x_571_; lean_object* v___x_572_; lean_object* v___x_573_; lean_object* v___x_574_; lean_object* v___x_575_; lean_object* v___x_576_; lean_object* v___x_577_; lean_object* v___x_578_; lean_object* v___x_579_; lean_object* v___x_580_; lean_object* v___x_581_; lean_object* v___x_582_; lean_object* v___x_583_; lean_object* v___x_584_; lean_object* v___x_585_; lean_object* v___x_586_; lean_object* v___x_587_; lean_object* v___x_588_; lean_object* v___x_589_; lean_object* v___x_590_; lean_object* v___x_591_; lean_object* v___x_592_; lean_object* v___x_593_; lean_object* v___x_594_; lean_object* v___x_595_; lean_object* v___x_596_; lean_object* v___x_597_; lean_object* v___x_598_; lean_object* v___x_599_; lean_object* v___x_600_; lean_object* v___x_601_; lean_object* v___x_602_; lean_object* v___x_603_; lean_object* v___x_604_; lean_object* v___x_605_; lean_object* v___x_606_; lean_object* v___x_607_; lean_object* v___x_608_; lean_object* v___x_609_; lean_object* v___x_610_; lean_object* v___x_611_; lean_object* v___x_612_; lean_object* v___x_613_; lean_object* v___x_614_; lean_object* v___x_615_; lean_object* v___x_616_; lean_object* v___x_617_; lean_object* v___x_618_; lean_object* v___x_619_; lean_object* v___x_620_; lean_object* v___x_621_; lean_object* v___x_622_; lean_object* v___x_623_; lean_object* v___x_624_; lean_object* v___x_625_; lean_object* v___x_626_; lean_object* v___x_627_; lean_object* v___x_628_; lean_object* v___x_629_; lean_object* v___x_630_; lean_object* v___x_631_; lean_object* v___x_632_; lean_object* v___x_633_; lean_object* v___x_634_; lean_object* v___x_635_; lean_object* v___x_636_; lean_object* v___x_637_; lean_object* v___x_638_; lean_object* v___x_639_; lean_object* v___x_640_; lean_object* v___x_641_; lean_object* v___x_642_; lean_object* v___x_643_; lean_object* v___x_644_; lean_object* v___x_645_; lean_object* v___x_646_; lean_object* v___x_647_; lean_object* v___x_648_; lean_object* v___x_649_; lean_object* v___x_650_; lean_object* v___x_651_; lean_object* v___x_652_; lean_object* v___x_653_; lean_object* v___x_654_; lean_object* v___x_655_; lean_object* v___x_656_; lean_object* v___x_657_; lean_object* v___x_658_; lean_object* v___x_659_; lean_object* v___x_660_; lean_object* v___x_661_; lean_object* v___x_662_; lean_object* v___x_663_; lean_object* v___x_664_; lean_object* v___x_665_; lean_object* v___x_666_; lean_object* v___x_667_; lean_object* v___x_668_; lean_object* v___x_669_; lean_object* v___x_670_; lean_object* v___x_671_; lean_object* v___x_672_; lean_object* v___x_673_; lean_object* v___x_674_; lean_object* v___x_675_; lean_object* v___x_676_; lean_object* v___x_677_; lean_object* v___x_678_; lean_object* v___x_679_; lean_object* v___x_680_; lean_object* v___x_681_; lean_object* v___x_682_; lean_object* v___x_683_; lean_object* v___x_684_; lean_object* v___x_685_; lean_object* v___x_686_; lean_object* v___x_687_; lean_object* v___x_688_; lean_object* v___x_689_; lean_object* v___x_690_; lean_object* v___x_691_; lean_object* v___x_692_; lean_object* v___x_693_; lean_object* v___x_694_; lean_object* v___x_695_; lean_object* v___x_696_; lean_object* v___x_697_; lean_object* v___x_698_; lean_object* v___x_699_; lean_object* v___x_700_; lean_object* v___x_701_; lean_object* v___x_702_; lean_object* v___x_703_; lean_object* v___x_704_; lean_object* v___x_705_; lean_object* v___x_706_; lean_object* v___x_707_; lean_object* v___x_708_; lean_object* v___x_709_; lean_object* v___x_710_; lean_object* v___x_711_; lean_object* v___x_712_; lean_object* v___x_713_; lean_object* v___x_714_; lean_object* v___x_715_; lean_object* v___x_716_; lean_object* v___x_717_; lean_object* v___x_718_; 
v_quotContext_425_ = lean_ctor_get(v_a_419_, 1);
v_currMacroScope_426_ = lean_ctor_get(v_a_419_, 2);
v_ref_427_ = lean_ctor_get(v_a_419_, 5);
v___x_428_ = 0;
v___x_429_ = l_Lean_SourceInfo_fromRef(v_ref_427_, v___x_428_);
v___x_430_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__3));
v___x_431_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__4));
lean_inc_n(v___x_429_, 166);
v___x_432_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_432_, 0, v___x_429_);
lean_ctor_set(v___x_432_, 1, v___x_430_);
v___x_433_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__6));
v___x_434_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__8));
v___x_435_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__10));
v___x_436_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__12));
v___x_437_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__13));
v___x_438_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_438_, 0, v___x_429_);
lean_ctor_set(v___x_438_, 1, v___x_437_);
v___x_439_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__14));
v___x_440_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__15));
v___x_441_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_441_, 0, v___x_429_);
lean_ctor_set(v___x_441_, 1, v___x_439_);
v___x_442_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__17));
v___x_443_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__18));
v___x_444_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_444_, 0, v___x_429_);
lean_ctor_set(v___x_444_, 1, v___x_443_);
v___x_445_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__19));
v___x_446_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__20));
v___x_447_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_447_, 0, v___x_429_);
lean_ctor_set(v___x_447_, 1, v___x_445_);
v___x_448_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__23));
v___x_449_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__25, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__25);
v___x_450_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__26));
lean_inc_n(v_currMacroScope_426_, 16);
lean_inc_n(v_quotContext_425_, 16);
v___x_451_ = l_Lean_addMacroScope(v_quotContext_425_, v___x_450_, v_currMacroScope_426_);
v___x_452_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__29));
v___x_453_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_453_, 0, v___x_429_);
lean_ctor_set(v___x_453_, 1, v___x_449_);
lean_ctor_set(v___x_453_, 2, v___x_451_);
lean_ctor_set(v___x_453_, 3, v___x_452_);
v___x_454_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__31));
v___x_455_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__32));
v___x_456_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_456_, 0, v___x_429_);
lean_ctor_set(v___x_456_, 1, v___x_455_);
lean_inc_ref(v___x_456_);
v___x_457_ = l_Lean_Syntax_node1(v___x_429_, v___x_454_, v___x_456_);
lean_inc_n(v___x_457_, 12);
v___x_458_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_457_);
lean_inc_n(v___x_458_, 5);
v___x_459_ = l_Lean_Syntax_node2(v___x_429_, v___x_448_, v___x_453_, v___x_458_);
lean_inc_ref_n(v___x_447_, 8);
v___x_460_ = l_Lean_Syntax_node2(v___x_429_, v___x_446_, v___x_447_, v___x_459_);
v___x_461_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_460_);
v___x_462_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_461_);
v___x_463_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_462_);
lean_inc_ref_n(v___x_444_, 17);
v___x_464_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_463_);
v___x_465_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__34, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__34_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__34);
v___x_466_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__35));
v___x_467_ = l_Lean_addMacroScope(v_quotContext_425_, v___x_466_, v_currMacroScope_426_);
v___x_468_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__38));
v___x_469_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_469_, 0, v___x_429_);
lean_ctor_set(v___x_469_, 1, v___x_465_);
lean_ctor_set(v___x_469_, 2, v___x_467_);
lean_ctor_set(v___x_469_, 3, v___x_468_);
v___x_470_ = l_Lean_Syntax_node2(v___x_429_, v___x_448_, v___x_469_, v___x_458_);
v___x_471_ = l_Lean_Syntax_node2(v___x_429_, v___x_446_, v___x_447_, v___x_470_);
v___x_472_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_471_);
v___x_473_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_472_);
v___x_474_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_473_);
v___x_475_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_474_);
v___x_476_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__40, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__40_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__40);
v___x_477_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__41));
v___x_478_ = l_Lean_addMacroScope(v_quotContext_425_, v___x_477_, v_currMacroScope_426_);
v___x_479_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__44));
v___x_480_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_480_, 0, v___x_429_);
lean_ctor_set(v___x_480_, 1, v___x_476_);
lean_ctor_set(v___x_480_, 2, v___x_478_);
lean_ctor_set(v___x_480_, 3, v___x_479_);
v___x_481_ = l_Lean_Syntax_node2(v___x_429_, v___x_435_, v___x_457_, v___x_457_);
lean_inc_n(v___x_481_, 4);
v___x_482_ = l_Lean_Syntax_node2(v___x_429_, v___x_448_, v___x_480_, v___x_481_);
v___x_483_ = l_Lean_Syntax_node2(v___x_429_, v___x_446_, v___x_447_, v___x_482_);
v___x_484_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_483_);
v___x_485_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_484_);
v___x_486_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_485_);
v___x_487_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_486_);
v___x_488_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__46, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__46_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__46);
v___x_489_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__47));
v___x_490_ = l_Lean_addMacroScope(v_quotContext_425_, v___x_489_, v_currMacroScope_426_);
v___x_491_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__50));
v___x_492_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_492_, 0, v___x_429_);
lean_ctor_set(v___x_492_, 1, v___x_488_);
lean_ctor_set(v___x_492_, 2, v___x_490_);
lean_ctor_set(v___x_492_, 3, v___x_491_);
v___x_493_ = l_Lean_Syntax_node2(v___x_429_, v___x_448_, v___x_492_, v___x_481_);
v___x_494_ = l_Lean_Syntax_node2(v___x_429_, v___x_446_, v___x_447_, v___x_493_);
v___x_495_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_494_);
v___x_496_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_495_);
v___x_497_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_496_);
v___x_498_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_497_);
v___x_499_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__52, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__52_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__52);
v___x_500_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__53));
v___x_501_ = l_Lean_addMacroScope(v_quotContext_425_, v___x_500_, v_currMacroScope_426_);
v___x_502_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__56));
v___x_503_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_503_, 0, v___x_429_);
lean_ctor_set(v___x_503_, 1, v___x_499_);
lean_ctor_set(v___x_503_, 2, v___x_501_);
lean_ctor_set(v___x_503_, 3, v___x_502_);
v___x_504_ = l_Lean_Syntax_node2(v___x_429_, v___x_448_, v___x_503_, v___x_481_);
v___x_505_ = l_Lean_Syntax_node2(v___x_429_, v___x_446_, v___x_447_, v___x_504_);
v___x_506_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_505_);
v___x_507_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_506_);
v___x_508_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_507_);
v___x_509_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_508_);
v___x_510_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__58, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__58_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__58);
v___x_511_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__59));
v___x_512_ = l_Lean_addMacroScope(v_quotContext_425_, v___x_511_, v_currMacroScope_426_);
v___x_513_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__62));
v___x_514_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_514_, 0, v___x_429_);
lean_ctor_set(v___x_514_, 1, v___x_510_);
lean_ctor_set(v___x_514_, 2, v___x_512_);
lean_ctor_set(v___x_514_, 3, v___x_513_);
v___x_515_ = l_Lean_Syntax_node2(v___x_429_, v___x_448_, v___x_514_, v___x_481_);
v___x_516_ = l_Lean_Syntax_node2(v___x_429_, v___x_446_, v___x_447_, v___x_515_);
v___x_517_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_516_);
v___x_518_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_517_);
v___x_519_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_518_);
v___x_520_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_519_);
v___x_521_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__64, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__64_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__64);
v___x_522_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__65));
v___x_523_ = l_Lean_addMacroScope(v_quotContext_425_, v___x_522_, v_currMacroScope_426_);
v___x_524_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__68));
v___x_525_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_525_, 0, v___x_429_);
lean_ctor_set(v___x_525_, 1, v___x_521_);
lean_ctor_set(v___x_525_, 2, v___x_523_);
lean_ctor_set(v___x_525_, 3, v___x_524_);
v___x_526_ = l_Lean_Syntax_node2(v___x_429_, v___x_448_, v___x_525_, v___x_458_);
v___x_527_ = l_Lean_Syntax_node2(v___x_429_, v___x_446_, v___x_447_, v___x_526_);
v___x_528_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_527_);
v___x_529_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_528_);
v___x_530_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_529_);
v___x_531_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_530_);
v___x_532_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__70, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__70_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__70);
v___x_533_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__71));
v___x_534_ = l_Lean_addMacroScope(v_quotContext_425_, v___x_533_, v_currMacroScope_426_);
v___x_535_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__74));
v___x_536_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_536_, 0, v___x_429_);
lean_ctor_set(v___x_536_, 1, v___x_532_);
lean_ctor_set(v___x_536_, 2, v___x_534_);
lean_ctor_set(v___x_536_, 3, v___x_535_);
v___x_537_ = l_Lean_Syntax_node2(v___x_429_, v___x_448_, v___x_536_, v___x_458_);
v___x_538_ = l_Lean_Syntax_node2(v___x_429_, v___x_446_, v___x_447_, v___x_537_);
v___x_539_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_538_);
v___x_540_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_539_);
v___x_541_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_540_);
v___x_542_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_541_);
v___x_543_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__76, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__76_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__76);
v___x_544_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__77));
v___x_545_ = l_Lean_addMacroScope(v_quotContext_425_, v___x_544_, v_currMacroScope_426_);
v___x_546_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__80));
v___x_547_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_547_, 0, v___x_429_);
lean_ctor_set(v___x_547_, 1, v___x_543_);
lean_ctor_set(v___x_547_, 2, v___x_545_);
lean_ctor_set(v___x_547_, 3, v___x_546_);
v___x_548_ = l_Lean_Syntax_node2(v___x_429_, v___x_448_, v___x_547_, v___x_458_);
v___x_549_ = l_Lean_Syntax_node2(v___x_429_, v___x_446_, v___x_447_, v___x_548_);
v___x_550_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_549_);
v___x_551_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_550_);
v___x_552_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_551_);
v___x_553_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_552_);
v___x_554_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__81));
v___x_555_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__82));
v___x_556_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_556_, 0, v___x_429_);
lean_ctor_set(v___x_556_, 1, v___x_554_);
v___x_557_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__84, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__84_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__84);
v___x_558_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__85));
v___x_559_ = l_Lean_addMacroScope(v_quotContext_425_, v___x_558_, v_currMacroScope_426_);
v___x_560_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__88));
v___x_561_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_561_, 0, v___x_429_);
lean_ctor_set(v___x_561_, 1, v___x_557_);
lean_ctor_set(v___x_561_, 2, v___x_559_);
lean_ctor_set(v___x_561_, 3, v___x_560_);
v___x_562_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__90));
v___x_563_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__91));
v___x_564_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_564_, 0, v___x_429_);
lean_ctor_set(v___x_564_, 1, v___x_563_);
v___x_565_ = l_Lean_Syntax_node2(v___x_429_, v___x_562_, v___x_564_, v___x_456_);
v___x_566_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__92));
v___x_567_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__94));
v___x_568_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__96));
v___x_569_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__98, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__98_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__98);
v___x_570_ = lean_box(0);
v___x_571_ = l_Lean_addMacroScope(v_quotContext_425_, v___x_570_, v_currMacroScope_426_);
v___x_572_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__109));
v___x_573_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_573_, 0, v___x_429_);
lean_ctor_set(v___x_573_, 1, v___x_569_);
lean_ctor_set(v___x_573_, 2, v___x_571_);
lean_ctor_set(v___x_573_, 3, v___x_572_);
v___x_574_ = l_Lean_Syntax_node1(v___x_429_, v___x_568_, v___x_573_);
lean_inc_ref(v___x_438_);
v___x_575_ = l_Lean_Syntax_node2(v___x_429_, v___x_567_, v___x_438_, v___x_574_);
v___x_576_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__110));
v___x_577_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__111));
v___x_578_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_578_, 0, v___x_429_);
lean_ctor_set(v___x_578_, 1, v___x_576_);
v___x_579_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__113));
v___x_580_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__114, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__114_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__114);
v___x_581_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_581_, 0, v___x_429_);
lean_ctor_set(v___x_581_, 1, v___x_435_);
lean_ctor_set(v___x_581_, 2, v___x_580_);
v___x_582_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__115));
v___x_583_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_583_, 0, v___x_429_);
lean_ctor_set(v___x_583_, 1, v___x_582_);
lean_inc_n(v___x_565_, 5);
lean_inc_ref(v___x_583_);
lean_inc_ref_n(v___x_581_, 7);
v___x_584_ = l_Lean_Syntax_node4(v___x_429_, v___x_579_, v___x_458_, v___x_581_, v___x_583_, v___x_565_);
lean_inc_ref(v___x_578_);
v___x_585_ = l_Lean_Syntax_node2(v___x_429_, v___x_577_, v___x_578_, v___x_584_);
v___x_586_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__116));
v___x_587_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_587_, 0, v___x_429_);
lean_ctor_set(v___x_587_, 1, v___x_586_);
lean_inc_ref_n(v___x_587_, 2);
lean_inc(v___x_575_);
v___x_588_ = l_Lean_Syntax_node3(v___x_429_, v___x_566_, v___x_575_, v___x_585_, v___x_587_);
lean_inc(v___x_588_);
v___x_589_ = l_Lean_Syntax_node2(v___x_429_, v___x_435_, v___x_565_, v___x_588_);
v___x_590_ = l_Lean_Syntax_node2(v___x_429_, v___x_448_, v___x_561_, v___x_589_);
lean_inc_ref_n(v___x_556_, 5);
v___x_591_ = l_Lean_Syntax_node2(v___x_429_, v___x_555_, v___x_556_, v___x_590_);
v___x_592_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_591_);
v___x_593_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_592_);
v___x_594_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_593_);
v___x_595_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_594_);
v___x_596_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__118, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__118_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__118);
v___x_597_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__119));
v___x_598_ = l_Lean_addMacroScope(v_quotContext_425_, v___x_597_, v_currMacroScope_426_);
v___x_599_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__122));
v___x_600_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_600_, 0, v___x_429_);
lean_ctor_set(v___x_600_, 1, v___x_596_);
lean_ctor_set(v___x_600_, 2, v___x_598_);
lean_ctor_set(v___x_600_, 3, v___x_599_);
v___x_601_ = l_Lean_Syntax_node3(v___x_429_, v___x_435_, v___x_457_, v___x_565_, v___x_565_);
v___x_602_ = l_Lean_Syntax_node2(v___x_429_, v___x_448_, v___x_600_, v___x_601_);
v___x_603_ = l_Lean_Syntax_node2(v___x_429_, v___x_555_, v___x_556_, v___x_602_);
v___x_604_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_603_);
v___x_605_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_604_);
v___x_606_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_605_);
v___x_607_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_606_);
v___x_608_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__124, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__124_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__124);
v___x_609_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__125));
v___x_610_ = l_Lean_addMacroScope(v_quotContext_425_, v___x_609_, v_currMacroScope_426_);
v___x_611_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__128));
v___x_612_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_612_, 0, v___x_429_);
lean_ctor_set(v___x_612_, 1, v___x_608_);
lean_ctor_set(v___x_612_, 2, v___x_610_);
lean_ctor_set(v___x_612_, 3, v___x_611_);
v___x_613_ = l_Lean_Syntax_node2(v___x_429_, v___x_435_, v___x_457_, v___x_565_);
v___x_614_ = l_Lean_Syntax_node2(v___x_429_, v___x_448_, v___x_612_, v___x_613_);
v___x_615_ = l_Lean_Syntax_node2(v___x_429_, v___x_555_, v___x_556_, v___x_614_);
v___x_616_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_615_);
v___x_617_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_616_);
v___x_618_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_617_);
v___x_619_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_618_);
v___x_620_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__130, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__130_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__130);
v___x_621_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__131));
v___x_622_ = l_Lean_addMacroScope(v_quotContext_425_, v___x_621_, v_currMacroScope_426_);
v___x_623_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__134));
v___x_624_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_624_, 0, v___x_429_);
lean_ctor_set(v___x_624_, 1, v___x_620_);
lean_ctor_set(v___x_624_, 2, v___x_622_);
lean_ctor_set(v___x_624_, 3, v___x_623_);
v___x_625_ = l_Lean_Syntax_node3(v___x_429_, v___x_435_, v___x_457_, v___x_588_, v___x_457_);
v___x_626_ = l_Lean_Syntax_node2(v___x_429_, v___x_448_, v___x_624_, v___x_625_);
v___x_627_ = l_Lean_Syntax_node2(v___x_429_, v___x_555_, v___x_556_, v___x_626_);
v___x_628_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_627_);
v___x_629_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_628_);
v___x_630_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_629_);
v___x_631_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_630_);
v___x_632_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__136, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__136_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__136);
v___x_633_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__137));
v___x_634_ = l_Lean_addMacroScope(v_quotContext_425_, v___x_633_, v_currMacroScope_426_);
v___x_635_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__140));
v___x_636_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_636_, 0, v___x_429_);
lean_ctor_set(v___x_636_, 1, v___x_632_);
lean_ctor_set(v___x_636_, 2, v___x_634_);
lean_ctor_set(v___x_636_, 3, v___x_635_);
v___x_637_ = l_Lean_Syntax_node4(v___x_429_, v___x_579_, v___x_481_, v___x_581_, v___x_583_, v___x_565_);
v___x_638_ = l_Lean_Syntax_node2(v___x_429_, v___x_577_, v___x_578_, v___x_637_);
v___x_639_ = l_Lean_Syntax_node3(v___x_429_, v___x_566_, v___x_575_, v___x_638_, v___x_587_);
lean_inc(v___x_639_);
v___x_640_ = l_Lean_Syntax_node4(v___x_429_, v___x_435_, v___x_457_, v___x_457_, v___x_457_, v___x_639_);
v___x_641_ = l_Lean_Syntax_node2(v___x_429_, v___x_448_, v___x_636_, v___x_640_);
v___x_642_ = l_Lean_Syntax_node2(v___x_429_, v___x_555_, v___x_556_, v___x_641_);
v___x_643_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_642_);
v___x_644_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_643_);
v___x_645_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_644_);
v___x_646_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_645_);
v___x_647_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__142, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__142_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__142);
v___x_648_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__143));
v___x_649_ = l_Lean_addMacroScope(v_quotContext_425_, v___x_648_, v_currMacroScope_426_);
v___x_650_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__146));
v___x_651_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_651_, 0, v___x_429_);
lean_ctor_set(v___x_651_, 1, v___x_647_);
lean_ctor_set(v___x_651_, 2, v___x_649_);
lean_ctor_set(v___x_651_, 3, v___x_650_);
v___x_652_ = l_Lean_Syntax_node4(v___x_429_, v___x_435_, v___x_457_, v___x_639_, v___x_457_, v___x_457_);
v___x_653_ = l_Lean_Syntax_node2(v___x_429_, v___x_448_, v___x_651_, v___x_652_);
v___x_654_ = l_Lean_Syntax_node2(v___x_429_, v___x_555_, v___x_556_, v___x_653_);
v___x_655_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_654_);
v___x_656_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_655_);
v___x_657_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_656_);
v___x_658_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_657_);
v___x_659_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__147));
v___x_660_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__148));
v___x_661_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_661_, 0, v___x_429_);
lean_ctor_set(v___x_661_, 1, v___x_659_);
v___x_662_ = l_Lean_Syntax_node3(v___x_429_, v___x_660_, v___x_661_, v___x_581_, v___x_581_);
v___x_663_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_662_);
v___x_664_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_663_);
v___x_665_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_664_);
v___x_666_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_665_);
v___x_667_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__149));
v___x_668_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__150));
v___x_669_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_669_, 0, v___x_429_);
lean_ctor_set(v___x_669_, 1, v___x_667_);
v___x_670_ = l_Lean_Syntax_node1(v___x_429_, v___x_668_, v___x_669_);
v___x_671_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_670_);
v___x_672_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_671_);
v___x_673_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_672_);
v___x_674_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_673_);
v___x_675_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__151));
v___x_676_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__152));
v___x_677_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_677_, 0, v___x_429_);
lean_ctor_set(v___x_677_, 1, v___x_675_);
v___x_678_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__154));
v___x_679_ = l_Lean_Syntax_node1(v___x_429_, v___x_678_, v___x_581_);
v___x_680_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___closed__155));
v___x_681_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_681_, 0, v___x_429_);
lean_ctor_set(v___x_681_, 1, v___x_680_);
v___x_682_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_681_);
v___x_683_ = l_Lean_Syntax_node6(v___x_429_, v___x_676_, v___x_677_, v___x_679_, v___x_581_, v___x_682_, v___x_581_, v___x_581_);
v___x_684_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_683_);
v___x_685_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_684_);
v___x_686_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_685_);
v___x_687_ = l_Lean_Syntax_node2(v___x_429_, v___x_442_, v___x_444_, v___x_686_);
v___x_688_ = lean_unsigned_to_nat(18u);
v___x_689_ = lean_mk_empty_array_with_capacity(v___x_688_);
v___x_690_ = lean_array_push(v___x_689_, v___x_464_);
v___x_691_ = lean_array_push(v___x_690_, v___x_475_);
v___x_692_ = lean_array_push(v___x_691_, v___x_487_);
v___x_693_ = lean_array_push(v___x_692_, v___x_498_);
v___x_694_ = lean_array_push(v___x_693_, v___x_509_);
v___x_695_ = lean_array_push(v___x_694_, v___x_520_);
v___x_696_ = lean_array_push(v___x_695_, v___x_531_);
v___x_697_ = lean_array_push(v___x_696_, v___x_542_);
v___x_698_ = lean_array_push(v___x_697_, v___x_553_);
v___x_699_ = lean_array_push(v___x_698_, v___x_595_);
v___x_700_ = lean_array_push(v___x_699_, v___x_607_);
v___x_701_ = lean_array_push(v___x_700_, v___x_619_);
v___x_702_ = lean_array_push(v___x_701_, v___x_631_);
v___x_703_ = lean_array_push(v___x_702_, v___x_646_);
v___x_704_ = lean_array_push(v___x_703_, v___x_658_);
v___x_705_ = lean_array_push(v___x_704_, v___x_666_);
v___x_706_ = lean_array_push(v___x_705_, v___x_674_);
v___x_707_ = lean_array_push(v___x_706_, v___x_687_);
v___x_708_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_708_, 0, v___x_429_);
lean_ctor_set(v___x_708_, 1, v___x_435_);
lean_ctor_set(v___x_708_, 2, v___x_707_);
v___x_709_ = l_Lean_Syntax_node2(v___x_429_, v___x_440_, v___x_441_, v___x_708_);
v___x_710_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_709_);
v___x_711_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_710_);
v___x_712_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_711_);
v___x_713_ = l_Lean_Syntax_node3(v___x_429_, v___x_436_, v___x_438_, v___x_712_, v___x_587_);
v___x_714_ = l_Lean_Syntax_node1(v___x_429_, v___x_435_, v___x_713_);
v___x_715_ = l_Lean_Syntax_node1(v___x_429_, v___x_434_, v___x_714_);
v___x_716_ = l_Lean_Syntax_node1(v___x_429_, v___x_433_, v___x_715_);
v___x_717_ = l_Lean_Syntax_node2(v___x_429_, v___x_431_, v___x_432_, v___x_716_);
v___x_718_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_718_, 0, v___x_717_);
lean_ctor_set(v___x_718_, 1, v_a_420_);
return v___x_718_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1___boxed(lean_object* v_x_719_, lean_object* v_a_720_, lean_object* v_a_721_){
_start:
{
lean_object* v_res_722_; 
v_res_722_ = lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__NoEmit______macroRules__TensorEngine__Rules__tacticKe__tac__1(v_x_719_, v_a_720_, v_a_721_);
lean_dec_ref(v_a_720_);
return v_res_722_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_alignedGain_match__1_splitter___redArg(lean_object* v_____do__lift_723_, lean_object* v_h__1_724_, lean_object* v_h__2_725_){
_start:
{
if (lean_obj_tag(v_____do__lift_723_) == 1)
{
lean_object* v_tail_726_; 
v_tail_726_ = lean_ctor_get(v_____do__lift_723_, 1);
if (lean_obj_tag(v_tail_726_) == 0)
{
lean_object* v_head_727_; lean_object* v___x_728_; 
lean_dec(v_h__2_725_);
v_head_727_ = lean_ctor_get(v_____do__lift_723_, 0);
lean_inc(v_head_727_);
lean_dec_ref_known(v_____do__lift_723_, 2);
v___x_728_ = lean_apply_1(v_h__1_724_, v_head_727_);
return v___x_728_;
}
else
{
lean_object* v___x_729_; 
lean_dec(v_h__1_724_);
v___x_729_ = lean_apply_2(v_h__2_725_, v_____do__lift_723_, lean_box(0));
return v___x_729_;
}
}
else
{
lean_object* v___x_730_; 
lean_dec(v_h__1_724_);
v___x_730_ = lean_apply_2(v_h__2_725_, v_____do__lift_723_, lean_box(0));
return v___x_730_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_alignedGain_match__1_splitter(lean_object* v_motive_731_, lean_object* v_____do__lift_732_, lean_object* v_h__1_733_, lean_object* v_h__2_734_){
_start:
{
if (lean_obj_tag(v_____do__lift_732_) == 1)
{
lean_object* v_tail_735_; 
v_tail_735_ = lean_ctor_get(v_____do__lift_732_, 1);
if (lean_obj_tag(v_tail_735_) == 0)
{
lean_object* v_head_736_; lean_object* v___x_737_; 
lean_dec(v_h__2_734_);
v_head_736_ = lean_ctor_get(v_____do__lift_732_, 0);
lean_inc(v_head_736_);
lean_dec_ref_known(v_____do__lift_732_, 2);
v___x_737_ = lean_apply_1(v_h__1_733_, v_head_736_);
return v___x_737_;
}
else
{
lean_object* v___x_738_; 
lean_dec(v_h__1_733_);
v___x_738_ = lean_apply_2(v_h__2_734_, v_____do__lift_732_, lean_box(0));
return v___x_738_;
}
}
else
{
lean_object* v___x_739_; 
lean_dec(v_h__1_733_);
v___x_739_ = lean_apply_2(v_h__2_734_, v_____do__lift_732_, lean_box(0));
return v___x_739_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_l2Shift_match__1_splitter___redArg(lean_object* v_____do__lift_740_, lean_object* v_h__1_741_, lean_object* v_h__2_742_){
_start:
{
if (lean_obj_tag(v_____do__lift_740_) == 1)
{
lean_object* v_tail_743_; 
v_tail_743_ = lean_ctor_get(v_____do__lift_740_, 1);
if (lean_obj_tag(v_tail_743_) == 0)
{
lean_object* v_head_744_; lean_object* v___x_745_; 
lean_dec(v_h__2_742_);
v_head_744_ = lean_ctor_get(v_____do__lift_740_, 0);
lean_inc(v_head_744_);
lean_dec_ref_known(v_____do__lift_740_, 2);
v___x_745_ = lean_apply_1(v_h__1_741_, v_head_744_);
return v___x_745_;
}
else
{
lean_object* v___x_746_; 
lean_dec(v_h__1_741_);
v___x_746_ = lean_apply_2(v_h__2_742_, v_____do__lift_740_, lean_box(0));
return v___x_746_;
}
}
else
{
lean_object* v___x_747_; 
lean_dec(v_h__1_741_);
v___x_747_ = lean_apply_2(v_h__2_742_, v_____do__lift_740_, lean_box(0));
return v___x_747_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_l2Shift_match__1_splitter(lean_object* v_motive_748_, lean_object* v_____do__lift_749_, lean_object* v_h__1_750_, lean_object* v_h__2_751_){
_start:
{
if (lean_obj_tag(v_____do__lift_749_) == 1)
{
lean_object* v_tail_752_; 
v_tail_752_ = lean_ctor_get(v_____do__lift_749_, 1);
if (lean_obj_tag(v_tail_752_) == 0)
{
lean_object* v_head_753_; lean_object* v___x_754_; 
lean_dec(v_h__2_751_);
v_head_753_ = lean_ctor_get(v_____do__lift_749_, 0);
lean_inc(v_head_753_);
lean_dec_ref_known(v_____do__lift_749_, 2);
v___x_754_ = lean_apply_1(v_h__1_750_, v_head_753_);
return v___x_754_;
}
else
{
lean_object* v___x_755_; 
lean_dec(v_h__1_750_);
v___x_755_ = lean_apply_2(v_h__2_751_, v_____do__lift_749_, lean_box(0));
return v___x_755_;
}
}
else
{
lean_object* v___x_756_; 
lean_dec(v_h__1_750_);
v___x_756_ = lean_apply_2(v_h__2_751_, v_____do__lift_749_, lean_box(0));
return v___x_756_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_normOutput_match__1_splitter___redArg(lean_object* v_p_757_, lean_object* v_h__1_758_, lean_object* v_h__2_759_){
_start:
{
if (lean_obj_tag(v_p_757_) == 0)
{
lean_object* v___x_760_; lean_object* v___x_761_; 
lean_dec(v_h__1_758_);
v___x_760_ = lean_box(0);
v___x_761_ = lean_apply_1(v_h__2_759_, v___x_760_);
return v___x_761_;
}
else
{
lean_object* v_val_762_; lean_object* v___x_763_; 
lean_dec(v_h__2_759_);
v_val_762_ = lean_ctor_get(v_p_757_, 0);
lean_inc(v_val_762_);
lean_dec_ref_known(v_p_757_, 1);
v___x_763_ = lean_apply_1(v_h__1_758_, v_val_762_);
return v___x_763_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_normOutput_match__1_splitter(lean_object* v_motive_764_, lean_object* v_p_765_, lean_object* v_h__1_766_, lean_object* v_h__2_767_){
_start:
{
if (lean_obj_tag(v_p_765_) == 0)
{
lean_object* v___x_768_; lean_object* v___x_769_; 
lean_dec(v_h__1_766_);
v___x_768_ = lean_box(0);
v___x_769_ = lean_apply_1(v_h__2_767_, v___x_768_);
return v___x_769_;
}
else
{
lean_object* v_val_770_; lean_object* v___x_771_; 
lean_dec(v_h__2_767_);
v_val_770_ = lean_ctor_get(v_p_765_, 0);
lean_inc(v_val_770_);
lean_dec_ref_known(v_p_765_, 1);
v___x_771_ = lean_apply_1(v_h__1_766_, v_val_770_);
return v___x_771_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_broadcastMeanOf_match__1_splitter___redArg(lean_object* v_x_772_, lean_object* v_h__1_773_, lean_object* v_h__2_774_){
_start:
{
if (lean_obj_tag(v_x_772_) == 0)
{
lean_object* v___x_775_; lean_object* v___x_776_; 
lean_dec(v_h__2_774_);
v___x_775_ = lean_box(0);
v___x_776_ = lean_apply_1(v_h__1_773_, v___x_775_);
return v___x_776_;
}
else
{
lean_object* v_val_777_; lean_object* v_snd_778_; lean_object* v_fst_779_; lean_object* v_fst_780_; lean_object* v_snd_781_; lean_object* v___x_782_; 
lean_dec(v_h__1_773_);
v_val_777_ = lean_ctor_get(v_x_772_, 0);
lean_inc(v_val_777_);
lean_dec_ref_known(v_x_772_, 1);
v_snd_778_ = lean_ctor_get(v_val_777_, 1);
lean_inc(v_snd_778_);
v_fst_779_ = lean_ctor_get(v_val_777_, 0);
lean_inc(v_fst_779_);
lean_dec(v_val_777_);
v_fst_780_ = lean_ctor_get(v_snd_778_, 0);
lean_inc(v_fst_780_);
v_snd_781_ = lean_ctor_get(v_snd_778_, 1);
lean_inc(v_snd_781_);
lean_dec(v_snd_778_);
v___x_782_ = lean_apply_3(v_h__2_774_, v_fst_779_, v_fst_780_, v_snd_781_);
return v___x_782_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_broadcastMeanOf_match__1_splitter(lean_object* v_motive_783_, lean_object* v_x_784_, lean_object* v_h__1_785_, lean_object* v_h__2_786_){
_start:
{
if (lean_obj_tag(v_x_784_) == 0)
{
lean_object* v___x_787_; lean_object* v___x_788_; 
lean_dec(v_h__2_786_);
v___x_787_ = lean_box(0);
v___x_788_ = lean_apply_1(v_h__1_785_, v___x_787_);
return v___x_788_;
}
else
{
lean_object* v_val_789_; lean_object* v_snd_790_; lean_object* v_fst_791_; lean_object* v_fst_792_; lean_object* v_snd_793_; lean_object* v___x_794_; 
lean_dec(v_h__1_785_);
v_val_789_ = lean_ctor_get(v_x_784_, 0);
lean_inc(v_val_789_);
lean_dec_ref_known(v_x_784_, 1);
v_snd_790_ = lean_ctor_get(v_val_789_, 1);
lean_inc(v_snd_790_);
v_fst_791_ = lean_ctor_get(v_val_789_, 0);
lean_inc(v_fst_791_);
lean_dec(v_val_789_);
v_fst_792_ = lean_ctor_get(v_snd_790_, 0);
lean_inc(v_fst_792_);
v_snd_793_ = lean_ctor_get(v_snd_790_, 1);
lean_inc(v_snd_793_);
lean_dec(v_snd_790_);
v___x_794_ = lean_apply_3(v_h__2_786_, v_fst_791_, v_fst_792_, v_snd_793_);
return v___x_794_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_propagationGain_match__1_splitter___redArg(lean_object* v_share_795_, lean_object* v_h__1_796_, lean_object* v_h__2_797_){
_start:
{
if (lean_obj_tag(v_share_795_) == 0)
{
lean_object* v___x_798_; lean_object* v___x_799_; 
lean_dec(v_h__2_797_);
v___x_798_ = lean_box(0);
v___x_799_ = lean_apply_1(v_h__1_796_, v___x_798_);
return v___x_799_;
}
else
{
lean_object* v_val_800_; lean_object* v___x_801_; 
lean_dec(v_h__1_796_);
v_val_800_ = lean_ctor_get(v_share_795_, 0);
lean_inc(v_val_800_);
lean_dec_ref_known(v_share_795_, 1);
v___x_801_ = lean_apply_1(v_h__2_797_, v_val_800_);
return v___x_801_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_propagationGain_match__1_splitter(lean_object* v_motive_802_, lean_object* v_share_803_, lean_object* v_h__1_804_, lean_object* v_h__2_805_){
_start:
{
if (lean_obj_tag(v_share_803_) == 0)
{
lean_object* v___x_806_; lean_object* v___x_807_; 
lean_dec(v_h__2_805_);
v___x_806_ = lean_box(0);
v___x_807_ = lean_apply_1(v_h__1_804_, v___x_806_);
return v___x_807_;
}
else
{
lean_object* v_val_808_; lean_object* v___x_809_; 
lean_dec(v_h__1_804_);
v_val_808_ = lean_ctor_get(v_share_803_, 0);
lean_inc(v_val_808_);
lean_dec_ref_known(v_share_803_, 1);
v___x_809_ = lean_apply_1(v_h__2_805_, v_val_808_);
return v___x_809_;
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Cond_emitFree(lean_object* v_x_810_){
_start:
{
lean_object* v_a_812_; lean_object* v_b_813_; 
switch(lean_obj_tag(v_x_810_))
{
case 0:
{
lean_object* v_e_816_; uint8_t v___x_817_; 
v_e_816_ = lean_ctor_get(v_x_810_, 0);
v___x_817_ = lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(v_e_816_);
return v___x_817_;
}
case 3:
{
lean_object* v_a_818_; lean_object* v_b_819_; uint8_t v___x_820_; 
v_a_818_ = lean_ctor_get(v_x_810_, 0);
v_b_819_ = lean_ctor_get(v_x_810_, 1);
v___x_820_ = lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(v_a_818_);
if (v___x_820_ == 0)
{
return v___x_820_;
}
else
{
uint8_t v___x_821_; 
v___x_821_ = lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(v_b_819_);
return v___x_821_;
}
}
case 4:
{
lean_object* v_c_822_; 
v_c_822_ = lean_ctor_get(v_x_810_, 0);
v_x_810_ = v_c_822_;
goto _start;
}
case 5:
{
lean_object* v_a_824_; lean_object* v_b_825_; 
v_a_824_ = lean_ctor_get(v_x_810_, 0);
v_b_825_ = lean_ctor_get(v_x_810_, 1);
v_a_812_ = v_a_824_;
v_b_813_ = v_b_825_;
goto v___jp_811_;
}
case 6:
{
lean_object* v_a_826_; lean_object* v_b_827_; 
v_a_826_ = lean_ctor_get(v_x_810_, 0);
v_b_827_ = lean_ctor_get(v_x_810_, 1);
v_a_812_ = v_a_826_;
v_b_813_ = v_b_827_;
goto v___jp_811_;
}
default: 
{
uint8_t v___x_828_; 
v___x_828_ = 1;
return v___x_828_;
}
}
v___jp_811_:
{
uint8_t v___x_814_; 
v___x_814_ = lp_TensorEngine_TensorEngine_Rules_Cond_emitFree(v_a_812_);
if (v___x_814_ == 0)
{
return v___x_814_;
}
else
{
v_x_810_ = v_b_813_;
goto _start;
}
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Cases_emitFree(lean_object* v_x_829_){
_start:
{
if (lean_obj_tag(v_x_829_) == 0)
{
uint8_t v___x_830_; 
v___x_830_ = 1;
return v___x_830_;
}
else
{
lean_object* v_e_831_; lean_object* v_rest_832_; uint8_t v___x_833_; 
v_e_831_ = lean_ctor_get(v_x_829_, 1);
v_rest_832_ = lean_ctor_get(v_x_829_, 2);
v___x_833_ = lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(v_e_831_);
if (v___x_833_ == 0)
{
return v___x_833_;
}
else
{
v_x_829_ = v_rest_832_;
goto _start;
}
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(lean_object* v_x_835_){
_start:
{
lean_object* v_a_837_; lean_object* v_b_838_; 
switch(lean_obj_tag(v_x_835_))
{
case 4:
{
uint8_t v___x_841_; 
v___x_841_ = 1;
return v___x_841_;
}
case 5:
{
uint8_t v___x_842_; 
v___x_842_ = 1;
return v___x_842_;
}
case 6:
{
lean_object* v_a_843_; lean_object* v_b_844_; 
v_a_843_ = lean_ctor_get(v_x_835_, 0);
v_b_844_ = lean_ctor_get(v_x_835_, 1);
v_a_837_ = v_a_843_;
v_b_838_ = v_b_844_;
goto v___jp_836_;
}
case 7:
{
lean_object* v_a_845_; lean_object* v_b_846_; 
v_a_845_ = lean_ctor_get(v_x_835_, 0);
v_b_846_ = lean_ctor_get(v_x_835_, 1);
v_a_837_ = v_a_845_;
v_b_838_ = v_b_846_;
goto v___jp_836_;
}
case 8:
{
lean_object* v_e_847_; 
v_e_847_ = lean_ctor_get(v_x_835_, 2);
v_x_835_ = v_e_847_;
goto _start;
}
case 9:
{
lean_object* v_a_849_; lean_object* v_b_850_; 
v_a_849_ = lean_ctor_get(v_x_835_, 0);
v_b_850_ = lean_ctor_get(v_x_835_, 1);
v_a_837_ = v_a_849_;
v_b_838_ = v_b_850_;
goto v___jp_836_;
}
case 10:
{
lean_object* v_e_851_; 
v_e_851_ = lean_ctor_get(v_x_835_, 0);
v_x_835_ = v_e_851_;
goto _start;
}
case 11:
{
lean_object* v_a_853_; lean_object* v_b_854_; 
v_a_853_ = lean_ctor_get(v_x_835_, 0);
v_b_854_ = lean_ctor_get(v_x_835_, 1);
v_a_837_ = v_a_853_;
v_b_838_ = v_b_854_;
goto v___jp_836_;
}
case 12:
{
lean_object* v_a_855_; lean_object* v_b_856_; 
v_a_855_ = lean_ctor_get(v_x_835_, 0);
v_b_856_ = lean_ctor_get(v_x_835_, 1);
v_a_837_ = v_a_855_;
v_b_838_ = v_b_856_;
goto v___jp_836_;
}
case 13:
{
lean_object* v_args_857_; uint8_t v___x_858_; 
v_args_857_ = lean_ctor_get(v_x_835_, 1);
v___x_858_ = lp_TensorEngine_TensorEngine_Rules_Args_emitFree(v_args_857_);
return v___x_858_;
}
case 14:
{
lean_object* v_e_859_; 
v_e_859_ = lean_ctor_get(v_x_835_, 0);
v_x_835_ = v_e_859_;
goto _start;
}
case 15:
{
lean_object* v_c_861_; lean_object* v_a_862_; lean_object* v_b_863_; uint8_t v___y_865_; uint8_t v___x_867_; 
v_c_861_ = lean_ctor_get(v_x_835_, 0);
v_a_862_ = lean_ctor_get(v_x_835_, 1);
v_b_863_ = lean_ctor_get(v_x_835_, 2);
v___x_867_ = lp_TensorEngine_TensorEngine_Rules_Cond_emitFree(v_c_861_);
if (v___x_867_ == 0)
{
v___y_865_ = v___x_867_;
goto v___jp_864_;
}
else
{
uint8_t v___x_868_; 
v___x_868_ = lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(v_a_862_);
v___y_865_ = v___x_868_;
goto v___jp_864_;
}
v___jp_864_:
{
if (v___y_865_ == 0)
{
return v___y_865_;
}
else
{
v_x_835_ = v_b_863_;
goto _start;
}
}
}
case 16:
{
lean_object* v_cases_869_; uint8_t v___x_870_; 
v_cases_869_ = lean_ctor_get(v_x_835_, 1);
v___x_870_ = lp_TensorEngine_TensorEngine_Rules_Cases_emitFree(v_cases_869_);
return v___x_870_;
}
case 17:
{
lean_object* v_e_871_; 
v_e_871_ = lean_ctor_get(v_x_835_, 0);
v_x_835_ = v_e_871_;
goto _start;
}
case 18:
{
lean_object* v_value_873_; lean_object* v_body_874_; uint8_t v___x_875_; 
v_value_873_ = lean_ctor_get(v_x_835_, 1);
v_body_874_ = lean_ctor_get(v_x_835_, 2);
v___x_875_ = lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(v_value_873_);
if (v___x_875_ == 0)
{
return v___x_875_;
}
else
{
v_x_835_ = v_body_874_;
goto _start;
}
}
case 20:
{
lean_object* v_e_877_; 
v_e_877_ = lean_ctor_get(v_x_835_, 0);
v_x_835_ = v_e_877_;
goto _start;
}
case 22:
{
lean_object* v_operand_879_; lean_object* v_gain_880_; uint8_t v___x_881_; 
v_operand_879_ = lean_ctor_get(v_x_835_, 0);
v_gain_880_ = lean_ctor_get(v_x_835_, 1);
v___x_881_ = lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(v_operand_879_);
if (v___x_881_ == 0)
{
return v___x_881_;
}
else
{
v_x_835_ = v_gain_880_;
goto _start;
}
}
case 23:
{
uint8_t v___x_883_; 
v___x_883_ = 0;
return v___x_883_;
}
case 24:
{
lean_object* v_effect_884_; lean_object* v_next_885_; 
v_effect_884_ = lean_ctor_get(v_x_835_, 0);
v_next_885_ = lean_ctor_get(v_x_835_, 1);
v_a_837_ = v_effect_884_;
v_b_838_ = v_next_885_;
goto v___jp_836_;
}
case 25:
{
lean_object* v_fanIn_886_; lean_object* v_fanOut_887_; lean_object* v_positions_888_; lean_object* v_rank_889_; uint8_t v___y_891_; uint8_t v___x_894_; 
v_fanIn_886_ = lean_ctor_get(v_x_835_, 0);
v_fanOut_887_ = lean_ctor_get(v_x_835_, 1);
v_positions_888_ = lean_ctor_get(v_x_835_, 3);
v_rank_889_ = lean_ctor_get(v_x_835_, 4);
v___x_894_ = lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(v_fanIn_886_);
if (v___x_894_ == 0)
{
v___y_891_ = v___x_894_;
goto v___jp_890_;
}
else
{
uint8_t v___x_895_; 
v___x_895_ = lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(v_fanOut_887_);
v___y_891_ = v___x_895_;
goto v___jp_890_;
}
v___jp_890_:
{
if (v___y_891_ == 0)
{
return v___y_891_;
}
else
{
uint8_t v___x_892_; 
v___x_892_ = lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(v_positions_888_);
if (v___x_892_ == 0)
{
return v___x_892_;
}
else
{
v_x_835_ = v_rank_889_;
goto _start;
}
}
}
}
case 26:
{
lean_object* v_size_896_; 
v_size_896_ = lean_ctor_get(v_x_835_, 0);
v_x_835_ = v_size_896_;
goto _start;
}
case 27:
{
lean_object* v_fanIn_898_; lean_object* v_fanOut_899_; lean_object* v_share_900_; uint8_t v___y_902_; uint8_t v___x_904_; 
v_fanIn_898_ = lean_ctor_get(v_x_835_, 0);
v_fanOut_899_ = lean_ctor_get(v_x_835_, 1);
v_share_900_ = lean_ctor_get(v_x_835_, 2);
v___x_904_ = lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(v_fanIn_898_);
if (v___x_904_ == 0)
{
v___y_902_ = v___x_904_;
goto v___jp_901_;
}
else
{
uint8_t v___x_905_; 
v___x_905_ = lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(v_fanOut_899_);
v___y_902_ = v___x_905_;
goto v___jp_901_;
}
v___jp_901_:
{
if (v___y_902_ == 0)
{
return v___y_902_;
}
else
{
v_x_835_ = v_share_900_;
goto _start;
}
}
}
default: 
{
uint8_t v___x_906_; 
v___x_906_ = 1;
return v___x_906_;
}
}
v___jp_836_:
{
uint8_t v___x_839_; 
v___x_839_ = lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(v_a_837_);
if (v___x_839_ == 0)
{
return v___x_839_;
}
else
{
v_x_835_ = v_b_838_;
goto _start;
}
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Args_emitFree(lean_object* v_x_907_){
_start:
{
if (lean_obj_tag(v_x_907_) == 0)
{
uint8_t v___x_908_; 
v___x_908_ = 1;
return v___x_908_;
}
else
{
lean_object* v_e_909_; lean_object* v_rest_910_; uint8_t v___x_911_; 
v_e_909_ = lean_ctor_get(v_x_907_, 1);
v_rest_910_ = lean_ctor_get(v_x_907_, 2);
v___x_911_ = lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(v_e_909_);
if (v___x_911_ == 0)
{
return v___x_911_;
}
else
{
v_x_907_ = v_rest_910_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_emitFree___boxed(lean_object* v_x_913_){
_start:
{
uint8_t v_res_914_; lean_object* v_r_915_; 
v_res_914_ = lp_TensorEngine_TensorEngine_Rules_Args_emitFree(v_x_913_);
lean_dec(v_x_913_);
v_r_915_ = lean_box(v_res_914_);
return v_r_915_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_emitFree___boxed(lean_object* v_x_916_){
_start:
{
uint8_t v_res_917_; lean_object* v_r_918_; 
v_res_917_ = lp_TensorEngine_TensorEngine_Rules_Cases_emitFree(v_x_916_);
lean_dec(v_x_916_);
v_r_918_ = lean_box(v_res_917_);
return v_r_918_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_emitFree___boxed(lean_object* v_x_919_){
_start:
{
uint8_t v_res_920_; lean_object* v_r_921_; 
v_res_920_ = lp_TensorEngine_TensorEngine_Rules_Cond_emitFree(v_x_919_);
lean_dec_ref(v_x_919_);
v_r_921_ = lean_box(v_res_920_);
return v_r_921_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_emitFree___boxed(lean_object* v_x_922_){
_start:
{
uint8_t v_res_923_; lean_object* v_r_924_; 
v_res_923_ = lp_TensorEngine_TensorEngine_Rules_Expr_emitFree(v_x_922_);
lean_dec(v_x_922_);
v_r_924_ = lean_box(v_res_923_);
return v_r_924_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Env_var_match__1_splitter___redArg(lean_object* v_x_925_, lean_object* v_h__1_926_, lean_object* v_h__2_927_, lean_object* v_h__3_928_){
_start:
{
lean_object* v___x_929_; uint8_t v___x_930_; 
v___x_929_ = lean_unsigned_to_nat(0u);
v___x_930_ = lean_nat_dec_eq(v_x_925_, v___x_929_);
if (v___x_930_ == 0)
{
lean_object* v___x_931_; uint8_t v___x_932_; 
lean_dec(v_h__1_926_);
v___x_931_ = lean_unsigned_to_nat(1u);
v___x_932_ = lean_nat_dec_eq(v_x_925_, v___x_931_);
if (v___x_932_ == 0)
{
lean_object* v___x_933_; 
lean_dec(v_h__2_927_);
v___x_933_ = lean_apply_3(v_h__3_928_, v_x_925_, lean_box(0), lean_box(0));
return v___x_933_;
}
else
{
lean_object* v___x_934_; lean_object* v___x_935_; 
lean_dec(v_h__3_928_);
lean_dec(v_x_925_);
v___x_934_ = lean_box(0);
v___x_935_ = lean_apply_1(v_h__2_927_, v___x_934_);
return v___x_935_;
}
}
else
{
lean_object* v___x_936_; lean_object* v___x_937_; 
lean_dec(v_h__3_928_);
lean_dec(v_h__2_927_);
lean_dec(v_x_925_);
v___x_936_ = lean_box(0);
v___x_937_ = lean_apply_1(v_h__1_926_, v___x_936_);
return v___x_937_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Env_var_match__1_splitter(lean_object* v_motive_938_, lean_object* v_x_939_, lean_object* v_h__1_940_, lean_object* v_h__2_941_, lean_object* v_h__3_942_){
_start:
{
lean_object* v___x_943_; uint8_t v___x_944_; 
v___x_943_ = lean_unsigned_to_nat(0u);
v___x_944_ = lean_nat_dec_eq(v_x_939_, v___x_943_);
if (v___x_944_ == 0)
{
lean_object* v___x_945_; uint8_t v___x_946_; 
lean_dec(v_h__1_940_);
v___x_945_ = lean_unsigned_to_nat(1u);
v___x_946_ = lean_nat_dec_eq(v_x_939_, v___x_945_);
if (v___x_946_ == 0)
{
lean_object* v___x_947_; 
lean_dec(v_h__2_941_);
v___x_947_ = lean_apply_3(v_h__3_942_, v_x_939_, lean_box(0), lean_box(0));
return v___x_947_;
}
else
{
lean_object* v___x_948_; lean_object* v___x_949_; 
lean_dec(v_h__3_942_);
lean_dec(v_x_939_);
v___x_948_ = lean_box(0);
v___x_949_ = lean_apply_1(v_h__2_941_, v___x_948_);
return v___x_949_;
}
}
else
{
lean_object* v___x_950_; lean_object* v___x_951_; 
lean_dec(v_h__3_942_);
lean_dec(v_h__2_941_);
lean_dec(v_x_939_);
v___x_950_ = lean_box(0);
v___x_951_ = lean_apply_1(v_h__1_940_, v___x_950_);
return v___x_951_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_optTerm_match__1_splitter___redArg(lean_object* v_terms_952_, lean_object* v_h__1_953_, lean_object* v_h__2_954_){
_start:
{
if (lean_obj_tag(v_terms_952_) == 0)
{
lean_object* v___x_955_; lean_object* v___x_956_; 
lean_dec(v_h__2_954_);
v___x_955_ = lean_box(0);
v___x_956_ = lean_apply_1(v_h__1_953_, v___x_955_);
return v___x_956_;
}
else
{
lean_object* v___x_957_; 
lean_dec(v_h__1_953_);
v___x_957_ = lean_apply_2(v_h__2_954_, v_terms_952_, lean_box(0));
return v___x_957_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_optTerm_match__1_splitter(lean_object* v_motive_958_, lean_object* v_terms_959_, lean_object* v_h__1_960_, lean_object* v_h__2_961_){
_start:
{
if (lean_obj_tag(v_terms_959_) == 0)
{
lean_object* v___x_962_; lean_object* v___x_963_; 
lean_dec(v_h__2_961_);
v___x_962_ = lean_box(0);
v___x_963_ = lean_apply_1(v_h__1_960_, v___x_962_);
return v___x_963_;
}
else
{
lean_object* v___x_964_; 
lean_dec(v_h__1_960_);
v___x_964_ = lean_apply_2(v_h__2_961_, v_terms_959_, lean_box(0));
return v___x_964_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Claim_coef_match__1_splitter___redArg(lean_object* v_x_965_, lean_object* v_h__1_966_, lean_object* v_h__2_967_){
_start:
{
if (lean_obj_tag(v_x_965_) == 0)
{
lean_object* v___x_968_; lean_object* v___x_969_; 
lean_dec(v_h__1_966_);
v___x_968_ = lean_box(0);
v___x_969_ = lean_apply_1(v_h__2_967_, v___x_968_);
return v___x_969_;
}
else
{
lean_object* v_val_970_; lean_object* v___x_971_; 
lean_dec(v_h__2_967_);
v_val_970_ = lean_ctor_get(v_x_965_, 0);
lean_inc(v_val_970_);
lean_dec_ref_known(v_x_965_, 1);
v___x_971_ = lean_apply_1(v_h__1_966_, v_val_970_);
return v___x_971_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Claim_coef_match__1_splitter(lean_object* v_motive_972_, lean_object* v_x_973_, lean_object* v_h__1_974_, lean_object* v_h__2_975_){
_start:
{
if (lean_obj_tag(v_x_973_) == 0)
{
lean_object* v___x_976_; lean_object* v___x_977_; 
lean_dec(v_h__1_974_);
v___x_976_ = lean_box(0);
v___x_977_ = lean_apply_1(v_h__2_975_, v___x_976_);
return v___x_977_;
}
else
{
lean_object* v_val_978_; lean_object* v___x_979_; 
lean_dec(v_h__2_975_);
v_val_978_ = lean_ctor_get(v_x_973_, 0);
lean_inc(v_val_978_);
lean_dec_ref_known(v_x_973_, 1);
v___x_979_ = lean_apply_1(v_h__1_974_, v_val_978_);
return v___x_979_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Expr_emitFree_match__1_splitter___redArg(lean_object* v_x_980_, lean_object* v_h__1_981_, lean_object* v_h__2_982_, lean_object* v_h__3_983_, lean_object* v_h__4_984_, lean_object* v_h__5_985_, lean_object* v_h__6_986_, lean_object* v_h__7_987_, lean_object* v_h__8_988_, lean_object* v_h__9_989_, lean_object* v_h__10_990_, lean_object* v_h__11_991_, lean_object* v_h__12_992_, lean_object* v_h__13_993_, lean_object* v_h__14_994_, lean_object* v_h__15_995_, lean_object* v_h__16_996_, lean_object* v_h__17_997_, lean_object* v_h__18_998_, lean_object* v_h__19_999_, lean_object* v_h__20_1000_, lean_object* v_h__21_1001_, lean_object* v_h__22_1002_, lean_object* v_h__23_1003_, lean_object* v_h__24_1004_, lean_object* v_h__25_1005_, lean_object* v_h__26_1006_, lean_object* v_h__27_1007_, lean_object* v_h__28_1008_){
_start:
{
switch(lean_obj_tag(v_x_980_))
{
case 0:
{
lean_object* v_i_1009_; lean_object* v___x_1010_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_i_1009_ = lean_ctor_get(v_x_980_, 0);
lean_inc(v_i_1009_);
lean_dec_ref_known(v_x_980_, 1);
v___x_1010_ = lean_apply_1(v_h__21_1001_, v_i_1009_);
return v___x_1010_;
}
case 1:
{
lean_object* v_i_1011_; lean_object* v___x_1012_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_i_1011_ = lean_ctor_get(v_x_980_, 0);
lean_inc(v_i_1011_);
lean_dec_ref_known(v_x_980_, 1);
v___x_1012_ = lean_apply_1(v_h__22_1002_, v_i_1011_);
return v___x_1012_;
}
case 2:
{
uint8_t v_v_1013_; lean_object* v___x_1014_; lean_object* v___x_1015_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_v_1013_ = lean_ctor_get_uint8(v_x_980_, 0);
lean_dec_ref_known(v_x_980_, 0);
v___x_1014_ = lean_box(v_v_1013_);
v___x_1015_ = lean_apply_1(v_h__23_1003_, v___x_1014_);
return v___x_1015_;
}
case 3:
{
uint8_t v_a_1016_; lean_object* v___x_1017_; lean_object* v___x_1018_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_a_1016_ = lean_ctor_get_uint8(v_x_980_, 0);
lean_dec_ref_known(v_x_980_, 0);
v___x_1017_ = lean_box(v_a_1016_);
v___x_1018_ = lean_apply_1(v_h__24_1004_, v___x_1017_);
return v___x_1018_;
}
case 4:
{
lean_object* v___x_1019_; lean_object* v___x_1020_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v___x_1019_ = lean_box(0);
v___x_1020_ = lean_apply_1(v_h__25_1005_, v___x_1019_);
return v___x_1020_;
}
case 5:
{
lean_object* v___x_1021_; lean_object* v___x_1022_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v___x_1021_ = lean_box(0);
v___x_1022_ = lean_apply_1(v_h__26_1006_, v___x_1021_);
return v___x_1022_;
}
case 6:
{
lean_object* v_a_1023_; lean_object* v_b_1024_; lean_object* v___x_1025_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__1_981_);
v_a_1023_ = lean_ctor_get(v_x_980_, 0);
lean_inc(v_a_1023_);
v_b_1024_ = lean_ctor_get(v_x_980_, 1);
lean_inc(v_b_1024_);
lean_dec_ref_known(v_x_980_, 2);
v___x_1025_ = lean_apply_2(v_h__2_982_, v_a_1023_, v_b_1024_);
return v___x_1025_;
}
case 7:
{
lean_object* v_a_1026_; lean_object* v_b_1027_; lean_object* v___x_1028_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_a_1026_ = lean_ctor_get(v_x_980_, 0);
lean_inc(v_a_1026_);
v_b_1027_ = lean_ctor_get(v_x_980_, 1);
lean_inc(v_b_1027_);
lean_dec_ref_known(v_x_980_, 2);
v___x_1028_ = lean_apply_2(v_h__3_983_, v_a_1026_, v_b_1027_);
return v___x_1028_;
}
case 8:
{
lean_object* v_c_1029_; lean_object* v_name_1030_; lean_object* v_e_1031_; lean_object* v___x_1032_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_c_1029_ = lean_ctor_get(v_x_980_, 0);
lean_inc_ref(v_c_1029_);
v_name_1030_ = lean_ctor_get(v_x_980_, 1);
lean_inc_ref(v_name_1030_);
v_e_1031_ = lean_ctor_get(v_x_980_, 2);
lean_inc(v_e_1031_);
lean_dec_ref_known(v_x_980_, 3);
v___x_1032_ = lean_apply_3(v_h__10_990_, v_c_1029_, v_name_1030_, v_e_1031_);
return v___x_1032_;
}
case 9:
{
lean_object* v_a_1033_; lean_object* v_b_1034_; lean_object* v___x_1035_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_a_1033_ = lean_ctor_get(v_x_980_, 0);
lean_inc(v_a_1033_);
v_b_1034_ = lean_ctor_get(v_x_980_, 1);
lean_inc(v_b_1034_);
lean_dec_ref_known(v_x_980_, 2);
v___x_1035_ = lean_apply_2(v_h__4_984_, v_a_1033_, v_b_1034_);
return v___x_1035_;
}
case 10:
{
lean_object* v_e_1036_; lean_object* v___x_1037_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_e_1036_ = lean_ctor_get(v_x_980_, 0);
lean_inc(v_e_1036_);
lean_dec_ref_known(v_x_980_, 1);
v___x_1037_ = lean_apply_1(v_h__11_991_, v_e_1036_);
return v___x_1037_;
}
case 11:
{
lean_object* v_a_1038_; lean_object* v_b_1039_; lean_object* v___x_1040_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_a_1038_ = lean_ctor_get(v_x_980_, 0);
lean_inc(v_a_1038_);
v_b_1039_ = lean_ctor_get(v_x_980_, 1);
lean_inc(v_b_1039_);
lean_dec_ref_known(v_x_980_, 2);
v___x_1040_ = lean_apply_2(v_h__5_985_, v_a_1038_, v_b_1039_);
return v___x_1040_;
}
case 12:
{
lean_object* v_a_1041_; lean_object* v_b_1042_; lean_object* v___x_1043_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_a_1041_ = lean_ctor_get(v_x_980_, 0);
lean_inc(v_a_1041_);
v_b_1042_ = lean_ctor_get(v_x_980_, 1);
lean_inc(v_b_1042_);
lean_dec_ref_known(v_x_980_, 2);
v___x_1043_ = lean_apply_2(v_h__6_986_, v_a_1041_, v_b_1042_);
return v___x_1043_;
}
case 13:
{
lean_object* v_c_1044_; lean_object* v_args_1045_; uint8_t v_present_1046_; lean_object* v___x_1047_; lean_object* v___x_1048_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_c_1044_ = lean_ctor_get(v_x_980_, 0);
lean_inc_ref(v_c_1044_);
v_args_1045_ = lean_ctor_get(v_x_980_, 1);
lean_inc(v_args_1045_);
v_present_1046_ = lean_ctor_get_uint8(v_x_980_, sizeof(void*)*2);
lean_dec_ref_known(v_x_980_, 2);
v___x_1047_ = lean_box(v_present_1046_);
v___x_1048_ = lean_apply_3(v_h__16_996_, v_c_1044_, v_args_1045_, v___x_1047_);
return v___x_1048_;
}
case 14:
{
lean_object* v_e_1049_; lean_object* v_i_1050_; lean_object* v_count_1051_; lean_object* v___x_1052_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_e_1049_ = lean_ctor_get(v_x_980_, 0);
lean_inc(v_e_1049_);
v_i_1050_ = lean_ctor_get(v_x_980_, 1);
lean_inc(v_i_1050_);
v_count_1051_ = lean_ctor_get(v_x_980_, 2);
lean_inc(v_count_1051_);
lean_dec_ref_known(v_x_980_, 3);
v___x_1052_ = lean_apply_3(v_h__12_992_, v_e_1049_, v_i_1050_, v_count_1051_);
return v___x_1052_;
}
case 15:
{
lean_object* v_c_1053_; lean_object* v_a_1054_; lean_object* v_b_1055_; lean_object* v___x_1056_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_c_1053_ = lean_ctor_get(v_x_980_, 0);
lean_inc_ref(v_c_1053_);
v_a_1054_ = lean_ctor_get(v_x_980_, 1);
lean_inc(v_a_1054_);
v_b_1055_ = lean_ctor_get(v_x_980_, 2);
lean_inc(v_b_1055_);
lean_dec_ref_known(v_x_980_, 3);
v___x_1056_ = lean_apply_3(v_h__17_997_, v_c_1053_, v_a_1054_, v_b_1055_);
return v___x_1056_;
}
case 16:
{
lean_object* v_s_1057_; lean_object* v_cases_1058_; lean_object* v___x_1059_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_s_1057_ = lean_ctor_get(v_x_980_, 0);
lean_inc_ref(v_s_1057_);
v_cases_1058_ = lean_ctor_get(v_x_980_, 1);
lean_inc(v_cases_1058_);
lean_dec_ref_known(v_x_980_, 2);
v___x_1059_ = lean_apply_2(v_h__18_998_, v_s_1057_, v_cases_1058_);
return v___x_1059_;
}
case 17:
{
lean_object* v_e_1060_; lean_object* v_what_1061_; lean_object* v___x_1062_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_e_1060_ = lean_ctor_get(v_x_980_, 0);
lean_inc(v_e_1060_);
v_what_1061_ = lean_ctor_get(v_x_980_, 1);
lean_inc_ref(v_what_1061_);
lean_dec_ref_known(v_x_980_, 2);
v___x_1062_ = lean_apply_2(v_h__13_993_, v_e_1060_, v_what_1061_);
return v___x_1062_;
}
case 18:
{
lean_object* v_name_1063_; lean_object* v_value_1064_; lean_object* v_body_1065_; lean_object* v___x_1066_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_name_1063_ = lean_ctor_get(v_x_980_, 0);
lean_inc_ref(v_name_1063_);
v_value_1064_ = lean_ctor_get(v_x_980_, 1);
lean_inc(v_value_1064_);
v_body_1065_ = lean_ctor_get(v_x_980_, 2);
lean_inc(v_body_1065_);
lean_dec_ref_known(v_x_980_, 3);
v___x_1066_ = lean_apply_3(v_h__8_988_, v_name_1063_, v_value_1064_, v_body_1065_);
return v___x_1066_;
}
case 19:
{
lean_object* v_name_1067_; lean_object* v___x_1068_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_name_1067_ = lean_ctor_get(v_x_980_, 0);
lean_inc_ref(v_name_1067_);
lean_dec_ref_known(v_x_980_, 1);
v___x_1068_ = lean_apply_1(v_h__27_1007_, v_name_1067_);
return v___x_1068_;
}
case 20:
{
lean_object* v_e_1069_; lean_object* v___x_1070_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_e_1069_ = lean_ctor_get(v_x_980_, 0);
lean_inc(v_e_1069_);
lean_dec_ref_known(v_x_980_, 1);
v___x_1070_ = lean_apply_1(v_h__14_994_, v_e_1069_);
return v___x_1070_;
}
case 21:
{
lean_object* v_what_1071_; lean_object* v___x_1072_; 
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_what_1071_ = lean_ctor_get(v_x_980_, 0);
lean_inc_ref(v_what_1071_);
lean_dec_ref_known(v_x_980_, 1);
v___x_1072_ = lean_apply_1(v_h__28_1008_, v_what_1071_);
return v___x_1072_;
}
case 22:
{
lean_object* v_operand_1073_; lean_object* v_gain_1074_; uint8_t v_saturates_1075_; lean_object* v___x_1076_; lean_object* v___x_1077_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_operand_1073_ = lean_ctor_get(v_x_980_, 0);
lean_inc(v_operand_1073_);
v_gain_1074_ = lean_ctor_get(v_x_980_, 1);
lean_inc(v_gain_1074_);
v_saturates_1075_ = lean_ctor_get_uint8(v_x_980_, sizeof(void*)*2);
lean_dec_ref_known(v_x_980_, 2);
v___x_1076_ = lean_box(v_saturates_1075_);
v___x_1077_ = lean_apply_3(v_h__9_989_, v_operand_1073_, v_gain_1074_, v___x_1076_);
return v___x_1077_;
}
case 23:
{
lean_object* v_channel_1078_; lean_object* v_e_1079_; lean_object* v___x_1080_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
v_channel_1078_ = lean_ctor_get(v_x_980_, 0);
lean_inc_ref(v_channel_1078_);
v_e_1079_ = lean_ctor_get(v_x_980_, 1);
lean_inc(v_e_1079_);
lean_dec_ref_known(v_x_980_, 2);
v___x_1080_ = lean_apply_2(v_h__1_981_, v_channel_1078_, v_e_1079_);
return v___x_1080_;
}
case 24:
{
lean_object* v_effect_1081_; lean_object* v_next_1082_; lean_object* v___x_1083_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_effect_1081_ = lean_ctor_get(v_x_980_, 0);
lean_inc(v_effect_1081_);
v_next_1082_ = lean_ctor_get(v_x_980_, 1);
lean_inc(v_next_1082_);
lean_dec_ref_known(v_x_980_, 2);
v___x_1083_ = lean_apply_2(v_h__7_987_, v_effect_1081_, v_next_1082_);
return v___x_1083_;
}
case 25:
{
lean_object* v_fanIn_1084_; lean_object* v_fanOut_1085_; lean_object* v_how_1086_; lean_object* v_positions_1087_; lean_object* v_rank_1088_; lean_object* v___x_1089_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_fanIn_1084_ = lean_ctor_get(v_x_980_, 0);
lean_inc(v_fanIn_1084_);
v_fanOut_1085_ = lean_ctor_get(v_x_980_, 1);
lean_inc(v_fanOut_1085_);
v_how_1086_ = lean_ctor_get(v_x_980_, 2);
lean_inc_ref(v_how_1086_);
v_positions_1087_ = lean_ctor_get(v_x_980_, 3);
lean_inc(v_positions_1087_);
v_rank_1088_ = lean_ctor_get(v_x_980_, 4);
lean_inc(v_rank_1088_);
lean_dec_ref_known(v_x_980_, 5);
v___x_1089_ = lean_apply_5(v_h__19_999_, v_fanIn_1084_, v_fanOut_1085_, v_how_1086_, v_positions_1087_, v_rank_1088_);
return v___x_1089_;
}
case 26:
{
lean_object* v_size_1090_; lean_object* v_how_1091_; lean_object* v___x_1092_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__20_1000_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_size_1090_ = lean_ctor_get(v_x_980_, 0);
lean_inc(v_size_1090_);
v_how_1091_ = lean_ctor_get(v_x_980_, 1);
lean_inc_ref(v_how_1091_);
lean_dec_ref_known(v_x_980_, 2);
v___x_1092_ = lean_apply_2(v_h__15_995_, v_size_1090_, v_how_1091_);
return v___x_1092_;
}
default: 
{
lean_object* v_fanIn_1093_; lean_object* v_fanOut_1094_; lean_object* v_share_1095_; lean_object* v___x_1096_; 
lean_dec(v_h__28_1008_);
lean_dec(v_h__27_1007_);
lean_dec(v_h__26_1006_);
lean_dec(v_h__25_1005_);
lean_dec(v_h__24_1004_);
lean_dec(v_h__23_1003_);
lean_dec(v_h__22_1002_);
lean_dec(v_h__21_1001_);
lean_dec(v_h__19_999_);
lean_dec(v_h__18_998_);
lean_dec(v_h__17_997_);
lean_dec(v_h__16_996_);
lean_dec(v_h__15_995_);
lean_dec(v_h__14_994_);
lean_dec(v_h__13_993_);
lean_dec(v_h__12_992_);
lean_dec(v_h__11_991_);
lean_dec(v_h__10_990_);
lean_dec(v_h__9_989_);
lean_dec(v_h__8_988_);
lean_dec(v_h__7_987_);
lean_dec(v_h__6_986_);
lean_dec(v_h__5_985_);
lean_dec(v_h__4_984_);
lean_dec(v_h__3_983_);
lean_dec(v_h__2_982_);
lean_dec(v_h__1_981_);
v_fanIn_1093_ = lean_ctor_get(v_x_980_, 0);
lean_inc(v_fanIn_1093_);
v_fanOut_1094_ = lean_ctor_get(v_x_980_, 1);
lean_inc(v_fanOut_1094_);
v_share_1095_ = lean_ctor_get(v_x_980_, 2);
lean_inc(v_share_1095_);
lean_dec_ref_known(v_x_980_, 3);
v___x_1096_ = lean_apply_3(v_h__20_1000_, v_fanIn_1093_, v_fanOut_1094_, v_share_1095_);
return v___x_1096_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Expr_emitFree_match__1_splitter___redArg___boxed(lean_object** _args){
lean_object* v_x_1097_ = _args[0];
lean_object* v_h__1_1098_ = _args[1];
lean_object* v_h__2_1099_ = _args[2];
lean_object* v_h__3_1100_ = _args[3];
lean_object* v_h__4_1101_ = _args[4];
lean_object* v_h__5_1102_ = _args[5];
lean_object* v_h__6_1103_ = _args[6];
lean_object* v_h__7_1104_ = _args[7];
lean_object* v_h__8_1105_ = _args[8];
lean_object* v_h__9_1106_ = _args[9];
lean_object* v_h__10_1107_ = _args[10];
lean_object* v_h__11_1108_ = _args[11];
lean_object* v_h__12_1109_ = _args[12];
lean_object* v_h__13_1110_ = _args[13];
lean_object* v_h__14_1111_ = _args[14];
lean_object* v_h__15_1112_ = _args[15];
lean_object* v_h__16_1113_ = _args[16];
lean_object* v_h__17_1114_ = _args[17];
lean_object* v_h__18_1115_ = _args[18];
lean_object* v_h__19_1116_ = _args[19];
lean_object* v_h__20_1117_ = _args[20];
lean_object* v_h__21_1118_ = _args[21];
lean_object* v_h__22_1119_ = _args[22];
lean_object* v_h__23_1120_ = _args[23];
lean_object* v_h__24_1121_ = _args[24];
lean_object* v_h__25_1122_ = _args[25];
lean_object* v_h__26_1123_ = _args[26];
lean_object* v_h__27_1124_ = _args[27];
lean_object* v_h__28_1125_ = _args[28];
_start:
{
lean_object* v_res_1126_; 
v_res_1126_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Expr_emitFree_match__1_splitter___redArg(v_x_1097_, v_h__1_1098_, v_h__2_1099_, v_h__3_1100_, v_h__4_1101_, v_h__5_1102_, v_h__6_1103_, v_h__7_1104_, v_h__8_1105_, v_h__9_1106_, v_h__10_1107_, v_h__11_1108_, v_h__12_1109_, v_h__13_1110_, v_h__14_1111_, v_h__15_1112_, v_h__16_1113_, v_h__17_1114_, v_h__18_1115_, v_h__19_1116_, v_h__20_1117_, v_h__21_1118_, v_h__22_1119_, v_h__23_1120_, v_h__24_1121_, v_h__25_1122_, v_h__26_1123_, v_h__27_1124_, v_h__28_1125_);
return v_res_1126_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Expr_emitFree_match__1_splitter(lean_object* v_motive_1127_, lean_object* v_x_1128_, lean_object* v_h__1_1129_, lean_object* v_h__2_1130_, lean_object* v_h__3_1131_, lean_object* v_h__4_1132_, lean_object* v_h__5_1133_, lean_object* v_h__6_1134_, lean_object* v_h__7_1135_, lean_object* v_h__8_1136_, lean_object* v_h__9_1137_, lean_object* v_h__10_1138_, lean_object* v_h__11_1139_, lean_object* v_h__12_1140_, lean_object* v_h__13_1141_, lean_object* v_h__14_1142_, lean_object* v_h__15_1143_, lean_object* v_h__16_1144_, lean_object* v_h__17_1145_, lean_object* v_h__18_1146_, lean_object* v_h__19_1147_, lean_object* v_h__20_1148_, lean_object* v_h__21_1149_, lean_object* v_h__22_1150_, lean_object* v_h__23_1151_, lean_object* v_h__24_1152_, lean_object* v_h__25_1153_, lean_object* v_h__26_1154_, lean_object* v_h__27_1155_, lean_object* v_h__28_1156_){
_start:
{
switch(lean_obj_tag(v_x_1128_))
{
case 0:
{
lean_object* v_i_1157_; lean_object* v___x_1158_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_i_1157_ = lean_ctor_get(v_x_1128_, 0);
lean_inc(v_i_1157_);
lean_dec_ref_known(v_x_1128_, 1);
v___x_1158_ = lean_apply_1(v_h__21_1149_, v_i_1157_);
return v___x_1158_;
}
case 1:
{
lean_object* v_i_1159_; lean_object* v___x_1160_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_i_1159_ = lean_ctor_get(v_x_1128_, 0);
lean_inc(v_i_1159_);
lean_dec_ref_known(v_x_1128_, 1);
v___x_1160_ = lean_apply_1(v_h__22_1150_, v_i_1159_);
return v___x_1160_;
}
case 2:
{
uint8_t v_v_1161_; lean_object* v___x_1162_; lean_object* v___x_1163_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_v_1161_ = lean_ctor_get_uint8(v_x_1128_, 0);
lean_dec_ref_known(v_x_1128_, 0);
v___x_1162_ = lean_box(v_v_1161_);
v___x_1163_ = lean_apply_1(v_h__23_1151_, v___x_1162_);
return v___x_1163_;
}
case 3:
{
uint8_t v_a_1164_; lean_object* v___x_1165_; lean_object* v___x_1166_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_a_1164_ = lean_ctor_get_uint8(v_x_1128_, 0);
lean_dec_ref_known(v_x_1128_, 0);
v___x_1165_ = lean_box(v_a_1164_);
v___x_1166_ = lean_apply_1(v_h__24_1152_, v___x_1165_);
return v___x_1166_;
}
case 4:
{
lean_object* v___x_1167_; lean_object* v___x_1168_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v___x_1167_ = lean_box(0);
v___x_1168_ = lean_apply_1(v_h__25_1153_, v___x_1167_);
return v___x_1168_;
}
case 5:
{
lean_object* v___x_1169_; lean_object* v___x_1170_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v___x_1169_ = lean_box(0);
v___x_1170_ = lean_apply_1(v_h__26_1154_, v___x_1169_);
return v___x_1170_;
}
case 6:
{
lean_object* v_a_1171_; lean_object* v_b_1172_; lean_object* v___x_1173_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__1_1129_);
v_a_1171_ = lean_ctor_get(v_x_1128_, 0);
lean_inc(v_a_1171_);
v_b_1172_ = lean_ctor_get(v_x_1128_, 1);
lean_inc(v_b_1172_);
lean_dec_ref_known(v_x_1128_, 2);
v___x_1173_ = lean_apply_2(v_h__2_1130_, v_a_1171_, v_b_1172_);
return v___x_1173_;
}
case 7:
{
lean_object* v_a_1174_; lean_object* v_b_1175_; lean_object* v___x_1176_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_a_1174_ = lean_ctor_get(v_x_1128_, 0);
lean_inc(v_a_1174_);
v_b_1175_ = lean_ctor_get(v_x_1128_, 1);
lean_inc(v_b_1175_);
lean_dec_ref_known(v_x_1128_, 2);
v___x_1176_ = lean_apply_2(v_h__3_1131_, v_a_1174_, v_b_1175_);
return v___x_1176_;
}
case 8:
{
lean_object* v_c_1177_; lean_object* v_name_1178_; lean_object* v_e_1179_; lean_object* v___x_1180_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_c_1177_ = lean_ctor_get(v_x_1128_, 0);
lean_inc_ref(v_c_1177_);
v_name_1178_ = lean_ctor_get(v_x_1128_, 1);
lean_inc_ref(v_name_1178_);
v_e_1179_ = lean_ctor_get(v_x_1128_, 2);
lean_inc(v_e_1179_);
lean_dec_ref_known(v_x_1128_, 3);
v___x_1180_ = lean_apply_3(v_h__10_1138_, v_c_1177_, v_name_1178_, v_e_1179_);
return v___x_1180_;
}
case 9:
{
lean_object* v_a_1181_; lean_object* v_b_1182_; lean_object* v___x_1183_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_a_1181_ = lean_ctor_get(v_x_1128_, 0);
lean_inc(v_a_1181_);
v_b_1182_ = lean_ctor_get(v_x_1128_, 1);
lean_inc(v_b_1182_);
lean_dec_ref_known(v_x_1128_, 2);
v___x_1183_ = lean_apply_2(v_h__4_1132_, v_a_1181_, v_b_1182_);
return v___x_1183_;
}
case 10:
{
lean_object* v_e_1184_; lean_object* v___x_1185_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_e_1184_ = lean_ctor_get(v_x_1128_, 0);
lean_inc(v_e_1184_);
lean_dec_ref_known(v_x_1128_, 1);
v___x_1185_ = lean_apply_1(v_h__11_1139_, v_e_1184_);
return v___x_1185_;
}
case 11:
{
lean_object* v_a_1186_; lean_object* v_b_1187_; lean_object* v___x_1188_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_a_1186_ = lean_ctor_get(v_x_1128_, 0);
lean_inc(v_a_1186_);
v_b_1187_ = lean_ctor_get(v_x_1128_, 1);
lean_inc(v_b_1187_);
lean_dec_ref_known(v_x_1128_, 2);
v___x_1188_ = lean_apply_2(v_h__5_1133_, v_a_1186_, v_b_1187_);
return v___x_1188_;
}
case 12:
{
lean_object* v_a_1189_; lean_object* v_b_1190_; lean_object* v___x_1191_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_a_1189_ = lean_ctor_get(v_x_1128_, 0);
lean_inc(v_a_1189_);
v_b_1190_ = lean_ctor_get(v_x_1128_, 1);
lean_inc(v_b_1190_);
lean_dec_ref_known(v_x_1128_, 2);
v___x_1191_ = lean_apply_2(v_h__6_1134_, v_a_1189_, v_b_1190_);
return v___x_1191_;
}
case 13:
{
lean_object* v_c_1192_; lean_object* v_args_1193_; uint8_t v_present_1194_; lean_object* v___x_1195_; lean_object* v___x_1196_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_c_1192_ = lean_ctor_get(v_x_1128_, 0);
lean_inc_ref(v_c_1192_);
v_args_1193_ = lean_ctor_get(v_x_1128_, 1);
lean_inc(v_args_1193_);
v_present_1194_ = lean_ctor_get_uint8(v_x_1128_, sizeof(void*)*2);
lean_dec_ref_known(v_x_1128_, 2);
v___x_1195_ = lean_box(v_present_1194_);
v___x_1196_ = lean_apply_3(v_h__16_1144_, v_c_1192_, v_args_1193_, v___x_1195_);
return v___x_1196_;
}
case 14:
{
lean_object* v_e_1197_; lean_object* v_i_1198_; lean_object* v_count_1199_; lean_object* v___x_1200_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_e_1197_ = lean_ctor_get(v_x_1128_, 0);
lean_inc(v_e_1197_);
v_i_1198_ = lean_ctor_get(v_x_1128_, 1);
lean_inc(v_i_1198_);
v_count_1199_ = lean_ctor_get(v_x_1128_, 2);
lean_inc(v_count_1199_);
lean_dec_ref_known(v_x_1128_, 3);
v___x_1200_ = lean_apply_3(v_h__12_1140_, v_e_1197_, v_i_1198_, v_count_1199_);
return v___x_1200_;
}
case 15:
{
lean_object* v_c_1201_; lean_object* v_a_1202_; lean_object* v_b_1203_; lean_object* v___x_1204_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_c_1201_ = lean_ctor_get(v_x_1128_, 0);
lean_inc_ref(v_c_1201_);
v_a_1202_ = lean_ctor_get(v_x_1128_, 1);
lean_inc(v_a_1202_);
v_b_1203_ = lean_ctor_get(v_x_1128_, 2);
lean_inc(v_b_1203_);
lean_dec_ref_known(v_x_1128_, 3);
v___x_1204_ = lean_apply_3(v_h__17_1145_, v_c_1201_, v_a_1202_, v_b_1203_);
return v___x_1204_;
}
case 16:
{
lean_object* v_s_1205_; lean_object* v_cases_1206_; lean_object* v___x_1207_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_s_1205_ = lean_ctor_get(v_x_1128_, 0);
lean_inc_ref(v_s_1205_);
v_cases_1206_ = lean_ctor_get(v_x_1128_, 1);
lean_inc(v_cases_1206_);
lean_dec_ref_known(v_x_1128_, 2);
v___x_1207_ = lean_apply_2(v_h__18_1146_, v_s_1205_, v_cases_1206_);
return v___x_1207_;
}
case 17:
{
lean_object* v_e_1208_; lean_object* v_what_1209_; lean_object* v___x_1210_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_e_1208_ = lean_ctor_get(v_x_1128_, 0);
lean_inc(v_e_1208_);
v_what_1209_ = lean_ctor_get(v_x_1128_, 1);
lean_inc_ref(v_what_1209_);
lean_dec_ref_known(v_x_1128_, 2);
v___x_1210_ = lean_apply_2(v_h__13_1141_, v_e_1208_, v_what_1209_);
return v___x_1210_;
}
case 18:
{
lean_object* v_name_1211_; lean_object* v_value_1212_; lean_object* v_body_1213_; lean_object* v___x_1214_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_name_1211_ = lean_ctor_get(v_x_1128_, 0);
lean_inc_ref(v_name_1211_);
v_value_1212_ = lean_ctor_get(v_x_1128_, 1);
lean_inc(v_value_1212_);
v_body_1213_ = lean_ctor_get(v_x_1128_, 2);
lean_inc(v_body_1213_);
lean_dec_ref_known(v_x_1128_, 3);
v___x_1214_ = lean_apply_3(v_h__8_1136_, v_name_1211_, v_value_1212_, v_body_1213_);
return v___x_1214_;
}
case 19:
{
lean_object* v_name_1215_; lean_object* v___x_1216_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_name_1215_ = lean_ctor_get(v_x_1128_, 0);
lean_inc_ref(v_name_1215_);
lean_dec_ref_known(v_x_1128_, 1);
v___x_1216_ = lean_apply_1(v_h__27_1155_, v_name_1215_);
return v___x_1216_;
}
case 20:
{
lean_object* v_e_1217_; lean_object* v___x_1218_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_e_1217_ = lean_ctor_get(v_x_1128_, 0);
lean_inc(v_e_1217_);
lean_dec_ref_known(v_x_1128_, 1);
v___x_1218_ = lean_apply_1(v_h__14_1142_, v_e_1217_);
return v___x_1218_;
}
case 21:
{
lean_object* v_what_1219_; lean_object* v___x_1220_; 
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_what_1219_ = lean_ctor_get(v_x_1128_, 0);
lean_inc_ref(v_what_1219_);
lean_dec_ref_known(v_x_1128_, 1);
v___x_1220_ = lean_apply_1(v_h__28_1156_, v_what_1219_);
return v___x_1220_;
}
case 22:
{
lean_object* v_operand_1221_; lean_object* v_gain_1222_; uint8_t v_saturates_1223_; lean_object* v___x_1224_; lean_object* v___x_1225_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_operand_1221_ = lean_ctor_get(v_x_1128_, 0);
lean_inc(v_operand_1221_);
v_gain_1222_ = lean_ctor_get(v_x_1128_, 1);
lean_inc(v_gain_1222_);
v_saturates_1223_ = lean_ctor_get_uint8(v_x_1128_, sizeof(void*)*2);
lean_dec_ref_known(v_x_1128_, 2);
v___x_1224_ = lean_box(v_saturates_1223_);
v___x_1225_ = lean_apply_3(v_h__9_1137_, v_operand_1221_, v_gain_1222_, v___x_1224_);
return v___x_1225_;
}
case 23:
{
lean_object* v_channel_1226_; lean_object* v_e_1227_; lean_object* v___x_1228_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
v_channel_1226_ = lean_ctor_get(v_x_1128_, 0);
lean_inc_ref(v_channel_1226_);
v_e_1227_ = lean_ctor_get(v_x_1128_, 1);
lean_inc(v_e_1227_);
lean_dec_ref_known(v_x_1128_, 2);
v___x_1228_ = lean_apply_2(v_h__1_1129_, v_channel_1226_, v_e_1227_);
return v___x_1228_;
}
case 24:
{
lean_object* v_effect_1229_; lean_object* v_next_1230_; lean_object* v___x_1231_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_effect_1229_ = lean_ctor_get(v_x_1128_, 0);
lean_inc(v_effect_1229_);
v_next_1230_ = lean_ctor_get(v_x_1128_, 1);
lean_inc(v_next_1230_);
lean_dec_ref_known(v_x_1128_, 2);
v___x_1231_ = lean_apply_2(v_h__7_1135_, v_effect_1229_, v_next_1230_);
return v___x_1231_;
}
case 25:
{
lean_object* v_fanIn_1232_; lean_object* v_fanOut_1233_; lean_object* v_how_1234_; lean_object* v_positions_1235_; lean_object* v_rank_1236_; lean_object* v___x_1237_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_fanIn_1232_ = lean_ctor_get(v_x_1128_, 0);
lean_inc(v_fanIn_1232_);
v_fanOut_1233_ = lean_ctor_get(v_x_1128_, 1);
lean_inc(v_fanOut_1233_);
v_how_1234_ = lean_ctor_get(v_x_1128_, 2);
lean_inc_ref(v_how_1234_);
v_positions_1235_ = lean_ctor_get(v_x_1128_, 3);
lean_inc(v_positions_1235_);
v_rank_1236_ = lean_ctor_get(v_x_1128_, 4);
lean_inc(v_rank_1236_);
lean_dec_ref_known(v_x_1128_, 5);
v___x_1237_ = lean_apply_5(v_h__19_1147_, v_fanIn_1232_, v_fanOut_1233_, v_how_1234_, v_positions_1235_, v_rank_1236_);
return v___x_1237_;
}
case 26:
{
lean_object* v_size_1238_; lean_object* v_how_1239_; lean_object* v___x_1240_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__20_1148_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_size_1238_ = lean_ctor_get(v_x_1128_, 0);
lean_inc(v_size_1238_);
v_how_1239_ = lean_ctor_get(v_x_1128_, 1);
lean_inc_ref(v_how_1239_);
lean_dec_ref_known(v_x_1128_, 2);
v___x_1240_ = lean_apply_2(v_h__15_1143_, v_size_1238_, v_how_1239_);
return v___x_1240_;
}
default: 
{
lean_object* v_fanIn_1241_; lean_object* v_fanOut_1242_; lean_object* v_share_1243_; lean_object* v___x_1244_; 
lean_dec(v_h__28_1156_);
lean_dec(v_h__27_1155_);
lean_dec(v_h__26_1154_);
lean_dec(v_h__25_1153_);
lean_dec(v_h__24_1152_);
lean_dec(v_h__23_1151_);
lean_dec(v_h__22_1150_);
lean_dec(v_h__21_1149_);
lean_dec(v_h__19_1147_);
lean_dec(v_h__18_1146_);
lean_dec(v_h__17_1145_);
lean_dec(v_h__16_1144_);
lean_dec(v_h__15_1143_);
lean_dec(v_h__14_1142_);
lean_dec(v_h__13_1141_);
lean_dec(v_h__12_1140_);
lean_dec(v_h__11_1139_);
lean_dec(v_h__10_1138_);
lean_dec(v_h__9_1137_);
lean_dec(v_h__8_1136_);
lean_dec(v_h__7_1135_);
lean_dec(v_h__6_1134_);
lean_dec(v_h__5_1133_);
lean_dec(v_h__4_1132_);
lean_dec(v_h__3_1131_);
lean_dec(v_h__2_1130_);
lean_dec(v_h__1_1129_);
v_fanIn_1241_ = lean_ctor_get(v_x_1128_, 0);
lean_inc(v_fanIn_1241_);
v_fanOut_1242_ = lean_ctor_get(v_x_1128_, 1);
lean_inc(v_fanOut_1242_);
v_share_1243_ = lean_ctor_get(v_x_1128_, 2);
lean_inc(v_share_1243_);
lean_dec_ref_known(v_x_1128_, 3);
v___x_1244_ = lean_apply_3(v_h__20_1148_, v_fanIn_1241_, v_fanOut_1242_, v_share_1243_);
return v___x_1244_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Expr_emitFree_match__1_splitter___boxed(lean_object** _args){
lean_object* v_motive_1245_ = _args[0];
lean_object* v_x_1246_ = _args[1];
lean_object* v_h__1_1247_ = _args[2];
lean_object* v_h__2_1248_ = _args[3];
lean_object* v_h__3_1249_ = _args[4];
lean_object* v_h__4_1250_ = _args[5];
lean_object* v_h__5_1251_ = _args[6];
lean_object* v_h__6_1252_ = _args[7];
lean_object* v_h__7_1253_ = _args[8];
lean_object* v_h__8_1254_ = _args[9];
lean_object* v_h__9_1255_ = _args[10];
lean_object* v_h__10_1256_ = _args[11];
lean_object* v_h__11_1257_ = _args[12];
lean_object* v_h__12_1258_ = _args[13];
lean_object* v_h__13_1259_ = _args[14];
lean_object* v_h__14_1260_ = _args[15];
lean_object* v_h__15_1261_ = _args[16];
lean_object* v_h__16_1262_ = _args[17];
lean_object* v_h__17_1263_ = _args[18];
lean_object* v_h__18_1264_ = _args[19];
lean_object* v_h__19_1265_ = _args[20];
lean_object* v_h__20_1266_ = _args[21];
lean_object* v_h__21_1267_ = _args[22];
lean_object* v_h__22_1268_ = _args[23];
lean_object* v_h__23_1269_ = _args[24];
lean_object* v_h__24_1270_ = _args[25];
lean_object* v_h__25_1271_ = _args[26];
lean_object* v_h__26_1272_ = _args[27];
lean_object* v_h__27_1273_ = _args[28];
lean_object* v_h__28_1274_ = _args[29];
_start:
{
lean_object* v_res_1275_; 
v_res_1275_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Expr_emitFree_match__1_splitter(v_motive_1245_, v_x_1246_, v_h__1_1247_, v_h__2_1248_, v_h__3_1249_, v_h__4_1250_, v_h__5_1251_, v_h__6_1252_, v_h__7_1253_, v_h__8_1254_, v_h__9_1255_, v_h__10_1256_, v_h__11_1257_, v_h__12_1258_, v_h__13_1259_, v_h__14_1260_, v_h__15_1261_, v_h__16_1262_, v_h__17_1263_, v_h__18_1264_, v_h__19_1265_, v_h__20_1266_, v_h__21_1267_, v_h__22_1268_, v_h__23_1269_, v_h__24_1270_, v_h__25_1271_, v_h__26_1272_, v_h__27_1273_, v_h__28_1274_);
return v_res_1275_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_eval_match__1_splitter___redArg(lean_object* v_count_1276_, lean_object* v_h__1_1277_, lean_object* v_h__2_1278_){
_start:
{
if (lean_obj_tag(v_count_1276_) == 1)
{
lean_object* v_val_1279_; lean_object* v___x_1280_; 
lean_dec(v_h__2_1278_);
v_val_1279_ = lean_ctor_get(v_count_1276_, 0);
lean_inc(v_val_1279_);
lean_dec_ref_known(v_count_1276_, 1);
v___x_1280_ = lean_apply_1(v_h__1_1277_, v_val_1279_);
return v___x_1280_;
}
else
{
lean_object* v___x_1281_; 
lean_dec(v_h__1_1277_);
v___x_1281_ = lean_apply_2(v_h__2_1278_, v_count_1276_, lean_box(0));
return v___x_1281_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_eval_match__1_splitter(lean_object* v_motive_1282_, lean_object* v_count_1283_, lean_object* v_h__1_1284_, lean_object* v_h__2_1285_){
_start:
{
if (lean_obj_tag(v_count_1283_) == 1)
{
lean_object* v_val_1286_; lean_object* v___x_1287_; 
lean_dec(v_h__2_1285_);
v_val_1286_ = lean_ctor_get(v_count_1283_, 0);
lean_inc(v_val_1286_);
lean_dec_ref_known(v_count_1283_, 1);
v___x_1287_ = lean_apply_1(v_h__1_1284_, v_val_1286_);
return v___x_1287_;
}
else
{
lean_object* v___x_1288_; 
lean_dec(v_h__1_1284_);
v___x_1288_ = lean_apply_2(v_h__2_1285_, v_count_1283_, lean_box(0));
return v___x_1288_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Args_emitFree_match__1_splitter___redArg(lean_object* v_x_1289_, lean_object* v_h__1_1290_, lean_object* v_h__2_1291_){
_start:
{
if (lean_obj_tag(v_x_1289_) == 0)
{
lean_object* v___x_1292_; lean_object* v___x_1293_; 
lean_dec(v_h__2_1291_);
v___x_1292_ = lean_box(0);
v___x_1293_ = lean_apply_1(v_h__1_1290_, v___x_1292_);
return v___x_1293_;
}
else
{
lean_object* v_name_1294_; lean_object* v_e_1295_; lean_object* v_rest_1296_; lean_object* v___x_1297_; 
lean_dec(v_h__1_1290_);
v_name_1294_ = lean_ctor_get(v_x_1289_, 0);
lean_inc_ref(v_name_1294_);
v_e_1295_ = lean_ctor_get(v_x_1289_, 1);
lean_inc(v_e_1295_);
v_rest_1296_ = lean_ctor_get(v_x_1289_, 2);
lean_inc(v_rest_1296_);
lean_dec_ref_known(v_x_1289_, 3);
v___x_1297_ = lean_apply_3(v_h__2_1291_, v_name_1294_, v_e_1295_, v_rest_1296_);
return v___x_1297_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Args_emitFree_match__1_splitter(lean_object* v_motive_1298_, lean_object* v_x_1299_, lean_object* v_h__1_1300_, lean_object* v_h__2_1301_){
_start:
{
if (lean_obj_tag(v_x_1299_) == 0)
{
lean_object* v___x_1302_; lean_object* v___x_1303_; 
lean_dec(v_h__2_1301_);
v___x_1302_ = lean_box(0);
v___x_1303_ = lean_apply_1(v_h__1_1300_, v___x_1302_);
return v___x_1303_;
}
else
{
lean_object* v_name_1304_; lean_object* v_e_1305_; lean_object* v_rest_1306_; lean_object* v___x_1307_; 
lean_dec(v_h__1_1300_);
v_name_1304_ = lean_ctor_get(v_x_1299_, 0);
lean_inc_ref(v_name_1304_);
v_e_1305_ = lean_ctor_get(v_x_1299_, 1);
lean_inc(v_e_1305_);
v_rest_1306_ = lean_ctor_get(v_x_1299_, 2);
lean_inc(v_rest_1306_);
lean_dec_ref_known(v_x_1299_, 3);
v___x_1307_ = lean_apply_3(v_h__2_1301_, v_name_1304_, v_e_1305_, v_rest_1306_);
return v___x_1307_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Cases_emitFree_match__1_splitter___redArg(lean_object* v_x_1308_, lean_object* v_h__1_1309_, lean_object* v_h__2_1310_){
_start:
{
if (lean_obj_tag(v_x_1308_) == 0)
{
lean_object* v___x_1311_; lean_object* v___x_1312_; 
lean_dec(v_h__2_1310_);
v___x_1311_ = lean_box(0);
v___x_1312_ = lean_apply_1(v_h__1_1309_, v___x_1311_);
return v___x_1312_;
}
else
{
lean_object* v_values_1313_; lean_object* v_e_1314_; lean_object* v_rest_1315_; lean_object* v___x_1316_; 
lean_dec(v_h__1_1309_);
v_values_1313_ = lean_ctor_get(v_x_1308_, 0);
lean_inc(v_values_1313_);
v_e_1314_ = lean_ctor_get(v_x_1308_, 1);
lean_inc(v_e_1314_);
v_rest_1315_ = lean_ctor_get(v_x_1308_, 2);
lean_inc(v_rest_1315_);
lean_dec_ref_known(v_x_1308_, 3);
v___x_1316_ = lean_apply_3(v_h__2_1310_, v_values_1313_, v_e_1314_, v_rest_1315_);
return v___x_1316_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Cases_emitFree_match__1_splitter(lean_object* v_motive_1317_, lean_object* v_x_1318_, lean_object* v_h__1_1319_, lean_object* v_h__2_1320_){
_start:
{
if (lean_obj_tag(v_x_1318_) == 0)
{
lean_object* v___x_1321_; lean_object* v___x_1322_; 
lean_dec(v_h__2_1320_);
v___x_1321_ = lean_box(0);
v___x_1322_ = lean_apply_1(v_h__1_1319_, v___x_1321_);
return v___x_1322_;
}
else
{
lean_object* v_values_1323_; lean_object* v_e_1324_; lean_object* v_rest_1325_; lean_object* v___x_1326_; 
lean_dec(v_h__1_1319_);
v_values_1323_ = lean_ctor_get(v_x_1318_, 0);
lean_inc(v_values_1323_);
v_e_1324_ = lean_ctor_get(v_x_1318_, 1);
lean_inc(v_e_1324_);
v_rest_1325_ = lean_ctor_get(v_x_1318_, 2);
lean_inc(v_rest_1325_);
lean_dec_ref_known(v_x_1318_, 3);
v___x_1326_ = lean_apply_3(v_h__2_1320_, v_values_1323_, v_e_1324_, v_rest_1325_);
return v___x_1326_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Cond_emitFree_match__1_splitter___redArg(lean_object* v_x_1327_, lean_object* v_h__1_1328_, lean_object* v_h__2_1329_, lean_object* v_h__3_1330_, lean_object* v_h__4_1331_, lean_object* v_h__5_1332_, lean_object* v_h__6_1333_, lean_object* v_h__7_1334_){
_start:
{
switch(lean_obj_tag(v_x_1327_))
{
case 0:
{
lean_object* v_e_1335_; lean_object* v___x_1336_; 
lean_dec(v_h__7_1334_);
lean_dec(v_h__6_1333_);
lean_dec(v_h__5_1332_);
lean_dec(v_h__4_1331_);
lean_dec(v_h__3_1330_);
lean_dec(v_h__2_1329_);
v_e_1335_ = lean_ctor_get(v_x_1327_, 0);
lean_inc(v_e_1335_);
lean_dec_ref_known(v_x_1327_, 1);
v___x_1336_ = lean_apply_1(v_h__1_1328_, v_e_1335_);
return v___x_1336_;
}
case 1:
{
uint8_t v_f_1337_; lean_object* v___x_1338_; lean_object* v___x_1339_; 
lean_dec(v_h__7_1334_);
lean_dec(v_h__5_1332_);
lean_dec(v_h__4_1331_);
lean_dec(v_h__3_1330_);
lean_dec(v_h__2_1329_);
lean_dec(v_h__1_1328_);
v_f_1337_ = lean_ctor_get_uint8(v_x_1327_, 0);
lean_dec_ref_known(v_x_1327_, 0);
v___x_1338_ = lean_box(v_f_1337_);
v___x_1339_ = lean_apply_1(v_h__6_1333_, v___x_1338_);
return v___x_1339_;
}
case 2:
{
lean_object* v_s_1340_; lean_object* v_values_1341_; lean_object* v___x_1342_; 
lean_dec(v_h__6_1333_);
lean_dec(v_h__5_1332_);
lean_dec(v_h__4_1331_);
lean_dec(v_h__3_1330_);
lean_dec(v_h__2_1329_);
lean_dec(v_h__1_1328_);
v_s_1340_ = lean_ctor_get(v_x_1327_, 0);
lean_inc_ref(v_s_1340_);
v_values_1341_ = lean_ctor_get(v_x_1327_, 1);
lean_inc(v_values_1341_);
lean_dec_ref_known(v_x_1327_, 2);
v___x_1342_ = lean_apply_2(v_h__7_1334_, v_s_1340_, v_values_1341_);
return v___x_1342_;
}
case 3:
{
lean_object* v_a_1343_; lean_object* v_b_1344_; lean_object* v___x_1345_; 
lean_dec(v_h__7_1334_);
lean_dec(v_h__6_1333_);
lean_dec(v_h__5_1332_);
lean_dec(v_h__4_1331_);
lean_dec(v_h__3_1330_);
lean_dec(v_h__1_1328_);
v_a_1343_ = lean_ctor_get(v_x_1327_, 0);
lean_inc(v_a_1343_);
v_b_1344_ = lean_ctor_get(v_x_1327_, 1);
lean_inc(v_b_1344_);
lean_dec_ref_known(v_x_1327_, 2);
v___x_1345_ = lean_apply_2(v_h__2_1329_, v_a_1343_, v_b_1344_);
return v___x_1345_;
}
case 4:
{
lean_object* v_c_1346_; lean_object* v___x_1347_; 
lean_dec(v_h__7_1334_);
lean_dec(v_h__6_1333_);
lean_dec(v_h__5_1332_);
lean_dec(v_h__4_1331_);
lean_dec(v_h__2_1329_);
lean_dec(v_h__1_1328_);
v_c_1346_ = lean_ctor_get(v_x_1327_, 0);
lean_inc_ref(v_c_1346_);
lean_dec_ref_known(v_x_1327_, 1);
v___x_1347_ = lean_apply_1(v_h__3_1330_, v_c_1346_);
return v___x_1347_;
}
case 5:
{
lean_object* v_a_1348_; lean_object* v_b_1349_; lean_object* v___x_1350_; 
lean_dec(v_h__7_1334_);
lean_dec(v_h__6_1333_);
lean_dec(v_h__5_1332_);
lean_dec(v_h__3_1330_);
lean_dec(v_h__2_1329_);
lean_dec(v_h__1_1328_);
v_a_1348_ = lean_ctor_get(v_x_1327_, 0);
lean_inc_ref(v_a_1348_);
v_b_1349_ = lean_ctor_get(v_x_1327_, 1);
lean_inc_ref(v_b_1349_);
lean_dec_ref_known(v_x_1327_, 2);
v___x_1350_ = lean_apply_2(v_h__4_1331_, v_a_1348_, v_b_1349_);
return v___x_1350_;
}
default: 
{
lean_object* v_a_1351_; lean_object* v_b_1352_; lean_object* v___x_1353_; 
lean_dec(v_h__7_1334_);
lean_dec(v_h__6_1333_);
lean_dec(v_h__4_1331_);
lean_dec(v_h__3_1330_);
lean_dec(v_h__2_1329_);
lean_dec(v_h__1_1328_);
v_a_1351_ = lean_ctor_get(v_x_1327_, 0);
lean_inc_ref(v_a_1351_);
v_b_1352_ = lean_ctor_get(v_x_1327_, 1);
lean_inc_ref(v_b_1352_);
lean_dec_ref_known(v_x_1327_, 2);
v___x_1353_ = lean_apply_2(v_h__5_1332_, v_a_1351_, v_b_1352_);
return v___x_1353_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_Cond_emitFree_match__1_splitter(lean_object* v_motive_1354_, lean_object* v_x_1355_, lean_object* v_h__1_1356_, lean_object* v_h__2_1357_, lean_object* v_h__3_1358_, lean_object* v_h__4_1359_, lean_object* v_h__5_1360_, lean_object* v_h__6_1361_, lean_object* v_h__7_1362_){
_start:
{
switch(lean_obj_tag(v_x_1355_))
{
case 0:
{
lean_object* v_e_1363_; lean_object* v___x_1364_; 
lean_dec(v_h__7_1362_);
lean_dec(v_h__6_1361_);
lean_dec(v_h__5_1360_);
lean_dec(v_h__4_1359_);
lean_dec(v_h__3_1358_);
lean_dec(v_h__2_1357_);
v_e_1363_ = lean_ctor_get(v_x_1355_, 0);
lean_inc(v_e_1363_);
lean_dec_ref_known(v_x_1355_, 1);
v___x_1364_ = lean_apply_1(v_h__1_1356_, v_e_1363_);
return v___x_1364_;
}
case 1:
{
uint8_t v_f_1365_; lean_object* v___x_1366_; lean_object* v___x_1367_; 
lean_dec(v_h__7_1362_);
lean_dec(v_h__5_1360_);
lean_dec(v_h__4_1359_);
lean_dec(v_h__3_1358_);
lean_dec(v_h__2_1357_);
lean_dec(v_h__1_1356_);
v_f_1365_ = lean_ctor_get_uint8(v_x_1355_, 0);
lean_dec_ref_known(v_x_1355_, 0);
v___x_1366_ = lean_box(v_f_1365_);
v___x_1367_ = lean_apply_1(v_h__6_1361_, v___x_1366_);
return v___x_1367_;
}
case 2:
{
lean_object* v_s_1368_; lean_object* v_values_1369_; lean_object* v___x_1370_; 
lean_dec(v_h__6_1361_);
lean_dec(v_h__5_1360_);
lean_dec(v_h__4_1359_);
lean_dec(v_h__3_1358_);
lean_dec(v_h__2_1357_);
lean_dec(v_h__1_1356_);
v_s_1368_ = lean_ctor_get(v_x_1355_, 0);
lean_inc_ref(v_s_1368_);
v_values_1369_ = lean_ctor_get(v_x_1355_, 1);
lean_inc(v_values_1369_);
lean_dec_ref_known(v_x_1355_, 2);
v___x_1370_ = lean_apply_2(v_h__7_1362_, v_s_1368_, v_values_1369_);
return v___x_1370_;
}
case 3:
{
lean_object* v_a_1371_; lean_object* v_b_1372_; lean_object* v___x_1373_; 
lean_dec(v_h__7_1362_);
lean_dec(v_h__6_1361_);
lean_dec(v_h__5_1360_);
lean_dec(v_h__4_1359_);
lean_dec(v_h__3_1358_);
lean_dec(v_h__1_1356_);
v_a_1371_ = lean_ctor_get(v_x_1355_, 0);
lean_inc(v_a_1371_);
v_b_1372_ = lean_ctor_get(v_x_1355_, 1);
lean_inc(v_b_1372_);
lean_dec_ref_known(v_x_1355_, 2);
v___x_1373_ = lean_apply_2(v_h__2_1357_, v_a_1371_, v_b_1372_);
return v___x_1373_;
}
case 4:
{
lean_object* v_c_1374_; lean_object* v___x_1375_; 
lean_dec(v_h__7_1362_);
lean_dec(v_h__6_1361_);
lean_dec(v_h__5_1360_);
lean_dec(v_h__4_1359_);
lean_dec(v_h__2_1357_);
lean_dec(v_h__1_1356_);
v_c_1374_ = lean_ctor_get(v_x_1355_, 0);
lean_inc_ref(v_c_1374_);
lean_dec_ref_known(v_x_1355_, 1);
v___x_1375_ = lean_apply_1(v_h__3_1358_, v_c_1374_);
return v___x_1375_;
}
case 5:
{
lean_object* v_a_1376_; lean_object* v_b_1377_; lean_object* v___x_1378_; 
lean_dec(v_h__7_1362_);
lean_dec(v_h__6_1361_);
lean_dec(v_h__5_1360_);
lean_dec(v_h__3_1358_);
lean_dec(v_h__2_1357_);
lean_dec(v_h__1_1356_);
v_a_1376_ = lean_ctor_get(v_x_1355_, 0);
lean_inc_ref(v_a_1376_);
v_b_1377_ = lean_ctor_get(v_x_1355_, 1);
lean_inc_ref(v_b_1377_);
lean_dec_ref_known(v_x_1355_, 2);
v___x_1378_ = lean_apply_2(v_h__4_1359_, v_a_1376_, v_b_1377_);
return v___x_1378_;
}
default: 
{
lean_object* v_a_1379_; lean_object* v_b_1380_; lean_object* v___x_1381_; 
lean_dec(v_h__7_1362_);
lean_dec(v_h__6_1361_);
lean_dec(v_h__4_1359_);
lean_dec(v_h__3_1358_);
lean_dec(v_h__2_1357_);
lean_dec(v_h__1_1356_);
v_a_1379_ = lean_ctor_get(v_x_1355_, 0);
lean_inc_ref(v_a_1379_);
v_b_1380_ = lean_ctor_get(v_x_1355_, 1);
lean_inc_ref(v_b_1380_);
lean_dec_ref_known(v_x_1355_, 2);
v___x_1381_ = lean_apply_2(v_h__5_1360_, v_a_1379_, v_b_1380_);
return v___x_1381_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_hyperMixed_match__1_splitter___redArg(lean_object* v_x_1382_, lean_object* v_h__1_1383_, lean_object* v_h__2_1384_){
_start:
{
if (lean_obj_tag(v_x_1382_) == 1)
{
lean_object* v_val_1385_; lean_object* v___x_1386_; 
lean_dec(v_h__2_1384_);
v_val_1385_ = lean_ctor_get(v_x_1382_, 0);
lean_inc(v_val_1385_);
lean_dec_ref_known(v_x_1382_, 1);
v___x_1386_ = lean_apply_1(v_h__1_1383_, v_val_1385_);
return v___x_1386_;
}
else
{
lean_object* v___x_1387_; 
lean_dec(v_h__1_1383_);
v___x_1387_ = lean_apply_2(v_h__2_1384_, v_x_1382_, lean_box(0));
return v___x_1387_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_hyperMixed_match__1_splitter(lean_object* v_motive_1388_, lean_object* v_x_1389_, lean_object* v_h__1_1390_, lean_object* v_h__2_1391_){
_start:
{
if (lean_obj_tag(v_x_1389_) == 1)
{
lean_object* v_val_1392_; lean_object* v___x_1393_; 
lean_dec(v_h__2_1391_);
v_val_1392_ = lean_ctor_get(v_x_1389_, 0);
lean_inc(v_val_1392_);
lean_dec_ref_known(v_x_1389_, 1);
v___x_1393_ = lean_apply_1(v_h__1_1390_, v_val_1392_);
return v___x_1393_;
}
else
{
lean_object* v___x_1394_; 
lean_dec(v_h__1_1390_);
v___x_1394_ = lean_apply_2(v_h__2_1391_, v_x_1389_, lean_box(0));
return v___x_1394_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__1_splitter___redArg(lean_object* v_x_1395_, lean_object* v_h__1_1396_, lean_object* v_h__2_1397_){
_start:
{
if (lean_obj_tag(v_x_1395_) == 1)
{
lean_object* v_val_1398_; lean_object* v___x_1399_; 
lean_dec(v_h__2_1397_);
v_val_1398_ = lean_ctor_get(v_x_1395_, 0);
lean_inc(v_val_1398_);
lean_dec_ref_known(v_x_1395_, 1);
v___x_1399_ = lean_apply_1(v_h__1_1396_, v_val_1398_);
return v___x_1399_;
}
else
{
lean_object* v___x_1400_; 
lean_dec(v_h__1_1396_);
v___x_1400_ = lean_apply_2(v_h__2_1397_, v_x_1395_, lean_box(0));
return v___x_1400_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__1_splitter(lean_object* v_motive_1401_, lean_object* v_x_1402_, lean_object* v_h__1_1403_, lean_object* v_h__2_1404_){
_start:
{
if (lean_obj_tag(v_x_1402_) == 1)
{
lean_object* v_val_1405_; lean_object* v___x_1406_; 
lean_dec(v_h__2_1404_);
v_val_1405_ = lean_ctor_get(v_x_1402_, 0);
lean_inc(v_val_1405_);
lean_dec_ref_known(v_x_1402_, 1);
v___x_1406_ = lean_apply_1(v_h__1_1403_, v_val_1405_);
return v___x_1406_;
}
else
{
lean_object* v___x_1407_; 
lean_dec(v_h__1_1403_);
v___x_1407_ = lean_apply_2(v_h__2_1404_, v_x_1402_, lean_box(0));
return v___x_1407_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__3_splitter___redArg(lean_object* v_dx_1408_, lean_object* v_h__1_1409_, lean_object* v_h__2_1410_){
_start:
{
if (lean_obj_tag(v_dx_1408_) == 0)
{
lean_object* v___x_1411_; lean_object* v___x_1412_; 
lean_dec(v_h__2_1410_);
v___x_1411_ = lean_box(0);
v___x_1412_ = lean_apply_1(v_h__1_1409_, v___x_1411_);
return v___x_1412_;
}
else
{
lean_object* v_val_1413_; lean_object* v___x_1414_; 
lean_dec(v_h__1_1409_);
v_val_1413_ = lean_ctor_get(v_dx_1408_, 0);
lean_inc(v_val_1413_);
lean_dec_ref_known(v_dx_1408_, 1);
v___x_1414_ = lean_apply_1(v_h__2_1410_, v_val_1413_);
return v___x_1414_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__3_splitter(lean_object* v_motive_1415_, lean_object* v_dx_1416_, lean_object* v_h__1_1417_, lean_object* v_h__2_1418_){
_start:
{
if (lean_obj_tag(v_dx_1416_) == 0)
{
lean_object* v___x_1419_; lean_object* v___x_1420_; 
lean_dec(v_h__2_1418_);
v___x_1419_ = lean_box(0);
v___x_1420_ = lean_apply_1(v_h__1_1417_, v___x_1419_);
return v___x_1420_;
}
else
{
lean_object* v_val_1421_; lean_object* v___x_1422_; 
lean_dec(v_h__1_1417_);
v_val_1421_ = lean_ctor_get(v_dx_1416_, 0);
lean_inc(v_val_1421_);
lean_dec_ref_known(v_dx_1416_, 1);
v___x_1422_ = lean_apply_1(v_h__2_1418_, v_val_1421_);
return v___x_1422_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__5_splitter___redArg(lean_object* v_dscore_1423_, lean_object* v_normalizer_1424_, lean_object* v_h__1_1425_, lean_object* v_h__2_1426_){
_start:
{
if (lean_obj_tag(v_dscore_1423_) == 1)
{
if (lean_obj_tag(v_normalizer_1424_) == 1)
{
lean_object* v_val_1427_; lean_object* v_val_1428_; lean_object* v___x_1429_; 
lean_dec(v_h__2_1426_);
v_val_1427_ = lean_ctor_get(v_dscore_1423_, 0);
lean_inc(v_val_1427_);
lean_dec_ref_known(v_dscore_1423_, 1);
v_val_1428_ = lean_ctor_get(v_normalizer_1424_, 0);
lean_inc(v_val_1428_);
lean_dec_ref_known(v_normalizer_1424_, 1);
v___x_1429_ = lean_apply_2(v_h__1_1425_, v_val_1427_, v_val_1428_);
return v___x_1429_;
}
else
{
lean_object* v___x_1430_; 
lean_dec(v_h__1_1425_);
v___x_1430_ = lean_apply_3(v_h__2_1426_, v_dscore_1423_, v_normalizer_1424_, lean_box(0));
return v___x_1430_;
}
}
else
{
lean_object* v___x_1431_; 
lean_dec(v_h__1_1425_);
v___x_1431_ = lean_apply_3(v_h__2_1426_, v_dscore_1423_, v_normalizer_1424_, lean_box(0));
return v___x_1431_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__5_splitter(lean_object* v_motive_1432_, lean_object* v_dscore_1433_, lean_object* v_normalizer_1434_, lean_object* v_h__1_1435_, lean_object* v_h__2_1436_){
_start:
{
if (lean_obj_tag(v_dscore_1433_) == 1)
{
if (lean_obj_tag(v_normalizer_1434_) == 1)
{
lean_object* v_val_1437_; lean_object* v_val_1438_; lean_object* v___x_1439_; 
lean_dec(v_h__2_1436_);
v_val_1437_ = lean_ctor_get(v_dscore_1433_, 0);
lean_inc(v_val_1437_);
lean_dec_ref_known(v_dscore_1433_, 1);
v_val_1438_ = lean_ctor_get(v_normalizer_1434_, 0);
lean_inc(v_val_1438_);
lean_dec_ref_known(v_normalizer_1434_, 1);
v___x_1439_ = lean_apply_2(v_h__1_1435_, v_val_1437_, v_val_1438_);
return v___x_1439_;
}
else
{
lean_object* v___x_1440_; 
lean_dec(v_h__1_1435_);
v___x_1440_ = lean_apply_3(v_h__2_1436_, v_dscore_1433_, v_normalizer_1434_, lean_box(0));
return v___x_1440_;
}
}
else
{
lean_object* v___x_1441_; 
lean_dec(v_h__1_1435_);
v___x_1441_ = lean_apply_3(v_h__2_1436_, v_dscore_1433_, v_normalizer_1434_, lean_box(0));
return v___x_1441_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__9_splitter___redArg(lean_object* v_x_1442_, lean_object* v_h__1_1443_){
_start:
{
lean_object* v_fst_1444_; lean_object* v_snd_1445_; lean_object* v___x_1446_; 
v_fst_1444_ = lean_ctor_get(v_x_1442_, 0);
lean_inc(v_fst_1444_);
v_snd_1445_ = lean_ctor_get(v_x_1442_, 1);
lean_inc(v_snd_1445_);
lean_dec_ref(v_x_1442_);
v___x_1446_ = lean_apply_2(v_h__1_1443_, v_fst_1444_, v_snd_1445_);
return v___x_1446_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__9_splitter(lean_object* v_motive_1447_, lean_object* v_x_1448_, lean_object* v_h__1_1449_){
_start:
{
lean_object* v_fst_1450_; lean_object* v_snd_1451_; lean_object* v___x_1452_; 
v_fst_1450_ = lean_ctor_get(v_x_1448_, 0);
lean_inc(v_fst_1450_);
v_snd_1451_ = lean_ctor_get(v_x_1448_, 1);
lean_inc(v_snd_1451_);
lean_dec_ref(v_x_1448_);
v___x_1452_ = lean_apply_2(v_h__1_1449_, v_fst_1450_, v_snd_1451_);
return v___x_1452_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__11_splitter___redArg(lean_object* v_dStream_1453_, lean_object* v_h__1_1454_, lean_object* v_h__2_1455_){
_start:
{
if (lean_obj_tag(v_dStream_1453_) == 0)
{
lean_object* v___x_1456_; lean_object* v___x_1457_; 
lean_dec(v_h__1_1454_);
v___x_1456_ = lean_box(0);
v___x_1457_ = lean_apply_1(v_h__2_1455_, v___x_1456_);
return v___x_1457_;
}
else
{
lean_object* v_val_1458_; lean_object* v___x_1459_; 
lean_dec(v_h__2_1455_);
v_val_1458_ = lean_ctor_get(v_dStream_1453_, 0);
lean_inc(v_val_1458_);
lean_dec_ref_known(v_dStream_1453_, 1);
v___x_1459_ = lean_apply_1(v_h__1_1454_, v_val_1458_);
return v___x_1459_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__11_splitter(lean_object* v_motive_1460_, lean_object* v_dStream_1461_, lean_object* v_h__1_1462_, lean_object* v_h__2_1463_){
_start:
{
if (lean_obj_tag(v_dStream_1461_) == 0)
{
lean_object* v___x_1464_; lean_object* v___x_1465_; 
lean_dec(v_h__1_1462_);
v___x_1464_ = lean_box(0);
v___x_1465_ = lean_apply_1(v_h__2_1463_, v___x_1464_);
return v___x_1465_;
}
else
{
lean_object* v_val_1466_; lean_object* v___x_1467_; 
lean_dec(v_h__2_1463_);
v_val_1466_ = lean_ctor_get(v_dStream_1461_, 0);
lean_inc(v_val_1466_);
lean_dec_ref_known(v_dStream_1461_, 1);
v___x_1467_ = lean_apply_1(v_h__1_1462_, v_val_1466_);
return v___x_1467_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__13_splitter___redArg(lean_object* v_x_1468_, lean_object* v_h__1_1469_, lean_object* v_h__2_1470_){
_start:
{
if (lean_obj_tag(v_x_1468_) == 0)
{
lean_object* v___x_1471_; lean_object* v___x_1472_; 
lean_dec(v_h__1_1469_);
v___x_1471_ = lean_box(0);
v___x_1472_ = lean_apply_1(v_h__2_1470_, v___x_1471_);
return v___x_1472_;
}
else
{
lean_object* v_val_1473_; lean_object* v___x_1474_; 
lean_dec(v_h__2_1470_);
v_val_1473_ = lean_ctor_get(v_x_1468_, 0);
lean_inc(v_val_1473_);
lean_dec_ref_known(v_x_1468_, 1);
v___x_1474_ = lean_apply_1(v_h__1_1469_, v_val_1473_);
return v___x_1474_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_NoEmit_0__TensorEngine_Rules_delta_match__13_splitter(lean_object* v_motive_1475_, lean_object* v_x_1476_, lean_object* v_h__1_1477_, lean_object* v_h__2_1478_){
_start:
{
if (lean_obj_tag(v_x_1476_) == 0)
{
lean_object* v___x_1479_; lean_object* v___x_1480_; 
lean_dec(v_h__1_1477_);
v___x_1479_ = lean_box(0);
v___x_1480_ = lean_apply_1(v_h__2_1478_, v___x_1479_);
return v___x_1480_;
}
else
{
lean_object* v_val_1481_; lean_object* v___x_1482_; 
lean_dec(v_h__2_1478_);
v_val_1481_ = lean_ctor_get(v_x_1476_, 0);
lean_inc(v_val_1481_);
lean_dec_ref_known(v_x_1476_, 1);
v___x_1482_ = lean_apply_1(v_h__1_1477_, v_val_1481_);
return v___x_1482_;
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
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_NoEmit(uint8_t builtin) {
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
