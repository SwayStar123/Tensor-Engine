// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.Concrete
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.ChannelGraphBasic public import TensorEngine.Rules.ExamplesBasic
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
lean_object* l_instDecidableEqString___boxed(lean_object*, lean_object*);
lean_object* l_instDecidableEqRat___boxed(lean_object*, lean_object*);
uint8_t l_instDecidableEqProd___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Name_mkStr3(lean_object*, lean_object*, lean_object*);
uint8_t l_instDecidableEqList___redArg(lean_object*, lean_object*, lean_object*);
uint8_t l_Option_instDecidableEq___redArg(lean_object*, lean_object*, lean_object*);
lean_object* l_instDecidableEqProd___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_String_toRawSubstring_x27(lean_object*);
lean_object* l_Lean_Name_mkStr4(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalRPow_spec__0(lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
lean_object* l_Lean_Name_mkStr1(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_width(lean_object*);
lean_object* l_Lean_Name_mkStr2(lean_object*, lean_object*);
lean_object* l_instDecidableEqBool___boxed(lean_object*, lean_object*);
lean_object* l_instDecidableEqNat___boxed(lean_object*, lean_object*);
lean_object* l_instDecidableEqList___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Array_mkArray0(lean_object*);
uint8_t l_Lean_Syntax_isOfKind(lean_object*, lean_object*);
lean_object* l_Lean_SourceInfo_fromRef(lean_object*, uint8_t);
lean_object* l_Lean_addMacroScope(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node1(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node2(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node4(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node6(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node8(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqOptExp___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqOptExp___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqOptExp___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqOptExp___lam__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_decEqOptExp___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_decEqOptExp___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_decEqOptExp___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_decEqOptExp___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_decEqOptExp___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_decEqOptExp___lam__1___boxed, .m_arity = 3, .m_num_fixed = 1, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_decEqOptExp___closed__0_value)} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_decEqOptExp___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_decEqOptExp___closed__1_value;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqOptExp(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqOptExp___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___closed__1;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqChangeVal(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_decEqStreams___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_decEqStreams___closed__0;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqStreams(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqStreams___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___lam__0___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__3;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqEvaluation(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___boxed(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "TensorEngine"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "Rules"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "tacticPl_tac"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__2_value),LEAN_SCALAR_PTR_LITERAL(91, 115, 204, 235, 27, 106, 153, 56)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "pl_tac"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 8, .m_other = 1, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__4_value),LEAN_SCALAR_PTR_LITERAL(0, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__3_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__6_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticPl__tac = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Tactic"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "repeat'"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(199, 67, 182, 138, 186, 187, 207, 59)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "tacticSeq"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__6_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__6_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__6_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__6_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__6_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__6_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(212, 140, 85, 215, 241, 69, 7, 118)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "tacticSeq1Indented"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__8_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__8_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__8_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__8_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__8_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__8_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__7_value),LEAN_SCALAR_PTR_LITERAL(223, 90, 160, 238, 133, 180, 23, 239)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__9_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__10_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "paren"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__12_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__12_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__12_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__12_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__12_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__12_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__11_value),LEAN_SCALAR_PTR_LITERAL(117, 253, 122, 28, 77, 248, 149, 120)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__12_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "("};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "first"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__15_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__15_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__15_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__15_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__15_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__15_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__14_value),LEAN_SCALAR_PTR_LITERAL(59, 232, 35, 17, 172, 62, 48, 174)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__15_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "group"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(206, 113, 20, 57, 188, 177, 187, 30)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "|"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__18_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__19_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__20_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__20_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__20_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__20_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__20_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__20_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__19_value),LEAN_SCALAR_PTR_LITERAL(108, 106, 111, 83, 219, 207, 32, 208)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__20_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Term"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__21_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "app"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__22_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__23_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__23_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__23_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__23_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__23_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__23_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__22_value),LEAN_SCALAR_PTR_LITERAL(69, 118, 10, 41, 220, 156, 243, 179)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__23_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "pureLike_pure"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__24_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__25;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(70, 184, 136, 184, 74, 202, 74, 42)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__26_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__27_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__27_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__27_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__27_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(13, 125, 180, 63, 195, 228, 194, 41)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__27_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__27_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__28_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__28_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__29_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "hole"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__30_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__31_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__31_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__31_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__31_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__31_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__31_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__30_value),LEAN_SCALAR_PTR_LITERAL(135, 134, 219, 115, 97, 130, 74, 55)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__31_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "_"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__32_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "pureLike_throw"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__33_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__34;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__33_value),LEAN_SCALAR_PTR_LITERAL(156, 49, 217, 195, 59, 115, 147, 245)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__35_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__36_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__36_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__36_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__36_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__33_value),LEAN_SCALAR_PTR_LITERAL(183, 148, 96, 26, 31, 142, 35, 81)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__36_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__36_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__37_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__37_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__38 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__38_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "pureLike_need"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__39 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__39_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__40;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__39_value),LEAN_SCALAR_PTR_LITERAL(255, 7, 95, 100, 177, 106, 38, 25)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__41 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__41_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__42_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__42_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__42_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__42_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__39_value),LEAN_SCALAR_PTR_LITERAL(132, 239, 144, 8, 209, 93, 172, 94)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__42 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__42_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__42_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__43 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__43_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__43_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__44 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__44_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "pureLike_lift"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__45 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__45_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__46_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__46;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__45_value),LEAN_SCALAR_PTR_LITERAL(77, 144, 189, 72, 199, 2, 190, 119)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__47 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__47_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__48_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__48_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__48_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__48_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__45_value),LEAN_SCALAR_PTR_LITERAL(134, 191, 60, 234, 211, 230, 205, 136)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__48 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__48_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__49_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__48_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__49 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__49_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__49_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__50 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__50_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "refine"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__51 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__51_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__52_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__52_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__52_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__52_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__52_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__52_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__52_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__51_value),LEAN_SCALAR_PTR_LITERAL(49, 130, 130, 160, 131, 48, 178, 245)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__52 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__52_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "pureLike_bind"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__53 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__53_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__54_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__54;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__55_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__53_value),LEAN_SCALAR_PTR_LITERAL(5, 144, 69, 113, 204, 115, 93, 144)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__55 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__55_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__56_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__56_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__56_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__56_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__53_value),LEAN_SCALAR_PTR_LITERAL(254, 225, 153, 209, 116, 69, 165, 3)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__56 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__56_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__57_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__56_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__57 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__57_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__58_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__57_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__58 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__58_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__59_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "syntheticHole"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__59 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__59_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__60_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__60_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__60_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__60_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__60_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__60_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__59_value),LEAN_SCALAR_PTR_LITERAL(218, 189, 67, 60, 211, 196, 112, 165)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__60 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__60_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__61_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "\?"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__61 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__61_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__62_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__62_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__62_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__62_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__62_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__62_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__62_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__11_value),LEAN_SCALAR_PTR_LITERAL(124, 9, 161, 194, 227, 100, 20, 110)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__62 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__62_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__63_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "hygienicLParen"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__63 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__63_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__64_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__64_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__64_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__64_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__64_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__64_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__64_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__63_value),LEAN_SCALAR_PTR_LITERAL(41, 104, 206, 51, 21, 254, 100, 101)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__64 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__64_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__65_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "hygieneInfo"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__65 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__65_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__66_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__65_value),LEAN_SCALAR_PTR_LITERAL(27, 64, 36, 144, 170, 151, 255, 136)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__66 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__66_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__67_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__67 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__67_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__68_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__68;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__69_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__69_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__69_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__69 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__69_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__70_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__69_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__70 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__70_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__71_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "Exp"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__71 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__71_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__72_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__72_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__72_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__72_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__72_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__71_value),LEAN_SCALAR_PTR_LITERAL(55, 30, 168, 112, 244, 74, 75, 64)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__72 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__72_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__73_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__72_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__73 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__73_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__74_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__73_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__74 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__74_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__75_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__70_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__74_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__75 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__75_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__76_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "fun"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__76 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__76_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__77_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__77_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__77_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__77_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__77_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__77_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__77_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__76_value),LEAN_SCALAR_PTR_LITERAL(249, 155, 133, 242, 71, 132, 191, 97)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__77 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__77_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__78_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "basicFun"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__78 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__78_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__79_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__79_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__79_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__79_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__79_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__79_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__79_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__78_value),LEAN_SCALAR_PTR_LITERAL(209, 134, 40, 160, 122, 195, 31, 223)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__79 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__79_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__80_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__80;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__81_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "=>"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__81 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__81_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__82_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ")"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__82 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__82_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__83_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "pureLike_ite"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__83 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__83_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__84_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__84;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__85_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__83_value),LEAN_SCALAR_PTR_LITERAL(148, 109, 23, 0, 47, 89, 46, 41)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__85 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__85_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__86_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__86_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__86_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__86_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__86_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__83_value),LEAN_SCALAR_PTR_LITERAL(239, 137, 103, 141, 188, 66, 106, 249)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__86 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__86_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__87_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__86_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__87 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__87_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__88_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__87_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__88 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__88_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__89_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "split"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__89 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__89_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__90_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__90_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__90_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__90_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__90_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__90_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__90_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__89_value),LEAN_SCALAR_PTR_LITERAL(104, 58, 38, 157, 113, 69, 9, 24)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__90 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__90_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__91_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "dsimp"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__91 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__91_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__92_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__92_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__92_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__92_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__92_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__92_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__92_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__91_value),LEAN_SCALAR_PTR_LITERAL(246, 53, 215, 155, 171, 182, 123, 76)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__92 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__92_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__93_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "optConfig"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__93 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__93_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__94_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__94_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__94_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__94_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__94_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__94_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__94_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__93_value),LEAN_SCALAR_PTR_LITERAL(137, 208, 10, 74, 108, 50, 106, 48)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__94 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__94_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__95_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "only"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__95 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__95_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Concrete_0__TensorEngine_Rules_Claim_coef_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Concrete_0__TensorEngine_Rules_Claim_coef_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__2___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__0___boxed(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3___closed__1;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__2___boxed, .m_arity = 3, .m_num_fixed = 1, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_decEqOptExp___closed__1_value)} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___closed__1_value;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects___boxed(lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__8_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__14;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__8_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__15_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__23;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_vals;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqOptExp___lam__0(lean_object* v_a_1_, lean_object* v_b_2_){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; uint8_t v___x_5_; 
v___x_3_ = lean_alloc_closure((void*)(l_instDecidableEqString___boxed), 2, 0);
v___x_4_ = lean_alloc_closure((void*)(l_instDecidableEqRat___boxed), 2, 0);
v___x_5_ = l_instDecidableEqProd___redArg(v___x_3_, v___x_4_, v_a_1_, v_b_2_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqOptExp___lam__0___boxed(lean_object* v_a_6_, lean_object* v_b_7_){
_start:
{
uint8_t v_res_8_; lean_object* v_r_9_; 
v_res_8_ = lp_TensorEngine_TensorEngine_Rules_decEqOptExp___lam__0(v_a_6_, v_b_7_);
v_r_9_ = lean_box(v_res_8_);
return v_r_9_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqOptExp___lam__1(lean_object* v___f_10_, lean_object* v_a_11_, lean_object* v_b_12_){
_start:
{
uint8_t v___x_13_; 
v___x_13_ = l_instDecidableEqList___redArg(v___f_10_, v_a_11_, v_b_12_);
return v___x_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqOptExp___lam__1___boxed(lean_object* v___f_14_, lean_object* v_a_15_, lean_object* v_b_16_){
_start:
{
uint8_t v_res_17_; lean_object* v_r_18_; 
v_res_17_ = lp_TensorEngine_TensorEngine_Rules_decEqOptExp___lam__1(v___f_14_, v_a_15_, v_b_16_);
v_r_18_ = lean_box(v_res_17_);
return v_r_18_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqOptExp(lean_object* v_a_22_, lean_object* v_b_23_){
_start:
{
lean_object* v___f_24_; uint8_t v___x_25_; 
v___f_24_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_decEqOptExp___closed__1));
v___x_25_ = l_Option_instDecidableEq___redArg(v___f_24_, v_a_22_, v_b_23_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqOptExp___boxed(lean_object* v_a_26_, lean_object* v_b_27_){
_start:
{
uint8_t v_res_28_; lean_object* v_r_29_; 
v_res_28_ = lp_TensorEngine_TensorEngine_Rules_decEqOptExp(v_a_26_, v_b_27_);
v_r_29_ = lean_box(v_res_28_);
return v_r_29_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___closed__0(void){
_start:
{
lean_object* v___x_30_; lean_object* v___x_31_; 
v___x_30_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_decEqOptExp___boxed), 2, 0);
lean_inc_ref(v___x_30_);
v___x_31_ = lean_alloc_closure((void*)(l_instDecidableEqProd___boxed), 6, 4);
lean_closure_set(v___x_31_, 0, lean_box(0));
lean_closure_set(v___x_31_, 1, lean_box(0));
lean_closure_set(v___x_31_, 2, v___x_30_);
lean_closure_set(v___x_31_, 3, v___x_30_);
return v___x_31_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___closed__1(void){
_start:
{
lean_object* v___x_32_; lean_object* v___x_33_; lean_object* v___x_34_; 
v___x_32_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___closed__0, &lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___closed__0);
v___x_33_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_decEqOptExp___boxed), 2, 0);
v___x_34_ = lean_alloc_closure((void*)(l_instDecidableEqProd___boxed), 6, 4);
lean_closure_set(v___x_34_, 0, lean_box(0));
lean_closure_set(v___x_34_, 1, lean_box(0));
lean_closure_set(v___x_34_, 2, v___x_33_);
lean_closure_set(v___x_34_, 3, v___x_32_);
return v___x_34_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqChangeVal(lean_object* v_a_35_, lean_object* v_b_36_){
_start:
{
lean_object* v___f_37_; lean_object* v___x_38_; uint8_t v___x_39_; 
v___f_37_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_decEqOptExp___closed__1));
v___x_38_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___closed__1, &lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___closed__1);
v___x_39_ = l_instDecidableEqProd___redArg(v___f_37_, v___x_38_, v_a_35_, v_b_36_);
return v___x_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___boxed(lean_object* v_a_40_, lean_object* v_b_41_){
_start:
{
uint8_t v_res_42_; lean_object* v_r_43_; 
v_res_42_ = lp_TensorEngine_TensorEngine_Rules_decEqChangeVal(v_a_40_, v_b_41_);
v_r_43_ = lean_box(v_res_42_);
return v_r_43_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_decEqStreams___closed__0(void){
_start:
{
lean_object* v___x_44_; lean_object* v___x_45_; lean_object* v___x_46_; 
v___x_44_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_decEqOptExp___boxed), 2, 0);
v___x_45_ = lean_alloc_closure((void*)(l_instDecidableEqString___boxed), 2, 0);
v___x_46_ = lean_alloc_closure((void*)(l_instDecidableEqProd___boxed), 6, 4);
lean_closure_set(v___x_46_, 0, lean_box(0));
lean_closure_set(v___x_46_, 1, lean_box(0));
lean_closure_set(v___x_46_, 2, v___x_45_);
lean_closure_set(v___x_46_, 3, v___x_44_);
return v___x_46_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqStreams(lean_object* v_a_47_, lean_object* v_b_48_){
_start:
{
lean_object* v___x_49_; uint8_t v___x_50_; 
v___x_49_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_decEqStreams___closed__0, &lp_TensorEngine_TensorEngine_Rules_decEqStreams___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_decEqStreams___closed__0);
v___x_50_ = l_instDecidableEqList___redArg(v___x_49_, v_a_47_, v_b_48_);
return v___x_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqStreams___boxed(lean_object* v_a_51_, lean_object* v_b_52_){
_start:
{
uint8_t v_res_53_; lean_object* v_r_54_; 
v_res_53_ = lp_TensorEngine_TensorEngine_Rules_decEqStreams(v_a_51_, v_b_52_);
v_r_54_ = lean_box(v_res_53_);
return v_r_54_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___lam__0(lean_object* v_a_55_, lean_object* v_b_56_){
_start:
{
lean_object* v___x_57_; lean_object* v___x_58_; uint8_t v___x_59_; 
v___x_57_ = lean_alloc_closure((void*)(l_instDecidableEqBool___boxed), 2, 0);
v___x_58_ = lean_alloc_closure((void*)(l_instDecidableEqNat___boxed), 2, 0);
v___x_59_ = l_instDecidableEqProd___redArg(v___x_57_, v___x_58_, v_a_55_, v_b_56_);
return v___x_59_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___lam__0___boxed(lean_object* v_a_60_, lean_object* v_b_61_){
_start:
{
uint8_t v_res_62_; lean_object* v_r_63_; 
v_res_62_ = lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___lam__0(v_a_60_, v_b_61_);
v_r_63_ = lean_box(v_res_62_);
return v_r_63_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__1(void){
_start:
{
lean_object* v___x_65_; lean_object* v___x_66_; 
v___x_65_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_decEqChangeVal___boxed), 2, 0);
v___x_66_ = lean_alloc_closure((void*)(l_instDecidableEqList___boxed), 4, 2);
lean_closure_set(v___x_66_, 0, lean_box(0));
lean_closure_set(v___x_66_, 1, v___x_65_);
return v___x_66_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__2(void){
_start:
{
lean_object* v___f_67_; lean_object* v___x_68_; lean_object* v___x_69_; 
v___f_67_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__0));
v___x_68_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_decEqStreams___boxed), 2, 0);
v___x_69_ = lean_alloc_closure((void*)(l_instDecidableEqProd___boxed), 6, 4);
lean_closure_set(v___x_69_, 0, lean_box(0));
lean_closure_set(v___x_69_, 1, lean_box(0));
lean_closure_set(v___x_69_, 2, v___x_68_);
lean_closure_set(v___x_69_, 3, v___f_67_);
return v___x_69_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__3(void){
_start:
{
lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___x_72_; 
v___x_70_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__2, &lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__2);
v___x_71_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__1, &lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__1);
v___x_72_ = lean_alloc_closure((void*)(l_instDecidableEqProd___boxed), 6, 4);
lean_closure_set(v___x_72_, 0, lean_box(0));
lean_closure_set(v___x_72_, 1, lean_box(0));
lean_closure_set(v___x_72_, 2, v___x_71_);
lean_closure_set(v___x_72_, 3, v___x_70_);
return v___x_72_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_decEqEvaluation(lean_object* v_a_73_, lean_object* v_b_74_){
_start:
{
lean_object* v___x_75_; uint8_t v___x_76_; 
v___x_75_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__3, &lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___closed__3);
v___x_76_ = l_Option_instDecidableEq___redArg(v___x_75_, v_a_73_, v_b_74_);
return v___x_76_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_decEqEvaluation___boxed(lean_object* v_a_77_, lean_object* v_b_78_){
_start:
{
uint8_t v_res_79_; lean_object* v_r_80_; 
v_res_79_ = lp_TensorEngine_TensorEngine_Rules_decEqEvaluation(v_a_77_, v_b_78_);
v_r_80_ = lean_box(v_res_79_);
return v_r_80_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__25(void){
_start:
{
lean_object* v___x_152_; lean_object* v___x_153_; 
v___x_152_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__24));
v___x_153_ = l_String_toRawSubstring_x27(v___x_152_);
return v___x_153_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__34(void){
_start:
{
lean_object* v___x_174_; lean_object* v___x_175_; 
v___x_174_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__33));
v___x_175_ = l_String_toRawSubstring_x27(v___x_174_);
return v___x_175_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__40(void){
_start:
{
lean_object* v___x_189_; lean_object* v___x_190_; 
v___x_189_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__39));
v___x_190_ = l_String_toRawSubstring_x27(v___x_189_);
return v___x_190_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__46(void){
_start:
{
lean_object* v___x_204_; lean_object* v___x_205_; 
v___x_204_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__45));
v___x_205_ = l_String_toRawSubstring_x27(v___x_204_);
return v___x_205_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__54(void){
_start:
{
lean_object* v___x_225_; lean_object* v___x_226_; 
v___x_225_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__53));
v___x_226_ = l_String_toRawSubstring_x27(v___x_225_);
return v___x_226_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__68(void){
_start:
{
lean_object* v___x_261_; lean_object* v___x_262_; 
v___x_261_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__67));
v___x_262_ = l_String_toRawSubstring_x27(v___x_261_);
return v___x_262_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__80(void){
_start:
{
lean_object* v___x_293_; 
v___x_293_ = l_Array_mkArray0(lean_box(0));
return v___x_293_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__84(void){
_start:
{
lean_object* v___x_297_; lean_object* v___x_298_; 
v___x_297_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__83));
v___x_298_ = l_String_toRawSubstring_x27(v___x_297_);
return v___x_298_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1(lean_object* v_x_330_, lean_object* v_a_331_, lean_object* v_a_332_){
_start:
{
lean_object* v___x_333_; uint8_t v___x_334_; 
v___x_333_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_tacticPl__tac___closed__3));
v___x_334_ = l_Lean_Syntax_isOfKind(v_x_330_, v___x_333_);
if (v___x_334_ == 0)
{
lean_object* v___x_335_; lean_object* v___x_336_; 
v___x_335_ = lean_box(1);
v___x_336_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_336_, 0, v___x_335_);
lean_ctor_set(v___x_336_, 1, v_a_332_);
return v___x_336_;
}
else
{
lean_object* v_quotContext_337_; lean_object* v_currMacroScope_338_; lean_object* v_ref_339_; uint8_t v___x_340_; lean_object* v___x_341_; lean_object* v___x_342_; lean_object* v___x_343_; lean_object* v___x_344_; lean_object* v___x_345_; lean_object* v___x_346_; lean_object* v___x_347_; lean_object* v___x_348_; lean_object* v___x_349_; lean_object* v___x_350_; lean_object* v___x_351_; lean_object* v___x_352_; lean_object* v___x_353_; lean_object* v___x_354_; lean_object* v___x_355_; lean_object* v___x_356_; lean_object* v___x_357_; lean_object* v___x_358_; lean_object* v___x_359_; lean_object* v___x_360_; lean_object* v___x_361_; lean_object* v___x_362_; lean_object* v___x_363_; lean_object* v___x_364_; lean_object* v___x_365_; lean_object* v___x_366_; lean_object* v___x_367_; lean_object* v___x_368_; lean_object* v___x_369_; lean_object* v___x_370_; lean_object* v___x_371_; lean_object* v___x_372_; lean_object* v___x_373_; lean_object* v___x_374_; lean_object* v___x_375_; lean_object* v___x_376_; lean_object* v___x_377_; lean_object* v___x_378_; lean_object* v___x_379_; lean_object* v___x_380_; lean_object* v___x_381_; lean_object* v___x_382_; lean_object* v___x_383_; lean_object* v___x_384_; lean_object* v___x_385_; lean_object* v___x_386_; lean_object* v___x_387_; lean_object* v___x_388_; lean_object* v___x_389_; lean_object* v___x_390_; lean_object* v___x_391_; lean_object* v___x_392_; lean_object* v___x_393_; lean_object* v___x_394_; lean_object* v___x_395_; lean_object* v___x_396_; lean_object* v___x_397_; lean_object* v___x_398_; lean_object* v___x_399_; lean_object* v___x_400_; lean_object* v___x_401_; lean_object* v___x_402_; lean_object* v___x_403_; lean_object* v___x_404_; lean_object* v___x_405_; lean_object* v___x_406_; lean_object* v___x_407_; lean_object* v___x_408_; lean_object* v___x_409_; lean_object* v___x_410_; lean_object* v___x_411_; lean_object* v___x_412_; lean_object* v___x_413_; lean_object* v___x_414_; lean_object* v___x_415_; lean_object* v___x_416_; lean_object* v___x_417_; lean_object* v___x_418_; lean_object* v___x_419_; lean_object* v___x_420_; lean_object* v___x_421_; lean_object* v___x_422_; lean_object* v___x_423_; lean_object* v___x_424_; lean_object* v___x_425_; lean_object* v___x_426_; lean_object* v___x_427_; lean_object* v___x_428_; lean_object* v___x_429_; lean_object* v___x_430_; lean_object* v___x_431_; lean_object* v___x_432_; lean_object* v___x_433_; lean_object* v___x_434_; lean_object* v___x_435_; lean_object* v___x_436_; lean_object* v___x_437_; lean_object* v___x_438_; lean_object* v___x_439_; lean_object* v___x_440_; lean_object* v___x_441_; lean_object* v___x_442_; lean_object* v___x_443_; lean_object* v___x_444_; lean_object* v___x_445_; lean_object* v___x_446_; lean_object* v___x_447_; lean_object* v___x_448_; lean_object* v___x_449_; lean_object* v___x_450_; lean_object* v___x_451_; lean_object* v___x_452_; lean_object* v___x_453_; lean_object* v___x_454_; lean_object* v___x_455_; lean_object* v___x_456_; lean_object* v___x_457_; lean_object* v___x_458_; lean_object* v___x_459_; lean_object* v___x_460_; lean_object* v___x_461_; lean_object* v___x_462_; lean_object* v___x_463_; lean_object* v___x_464_; lean_object* v___x_465_; lean_object* v___x_466_; lean_object* v___x_467_; lean_object* v___x_468_; lean_object* v___x_469_; lean_object* v___x_470_; lean_object* v___x_471_; lean_object* v___x_472_; lean_object* v___x_473_; lean_object* v___x_474_; lean_object* v___x_475_; lean_object* v___x_476_; lean_object* v___x_477_; lean_object* v___x_478_; lean_object* v___x_479_; lean_object* v___x_480_; lean_object* v___x_481_; lean_object* v___x_482_; lean_object* v___x_483_; lean_object* v___x_484_; lean_object* v___x_485_; lean_object* v___x_486_; lean_object* v___x_487_; lean_object* v___x_488_; lean_object* v___x_489_; lean_object* v___x_490_; lean_object* v___x_491_; lean_object* v___x_492_; lean_object* v___x_493_; lean_object* v___x_494_; lean_object* v___x_495_; lean_object* v___x_496_; 
v_quotContext_337_ = lean_ctor_get(v_a_331_, 1);
v_currMacroScope_338_ = lean_ctor_get(v_a_331_, 2);
v_ref_339_ = lean_ctor_get(v_a_331_, 5);
v___x_340_ = 0;
v___x_341_ = l_Lean_SourceInfo_fromRef(v_ref_339_, v___x_340_);
v___x_342_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__3));
v___x_343_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__4));
lean_inc_n(v___x_341_, 90);
v___x_344_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_344_, 0, v___x_341_);
lean_ctor_set(v___x_344_, 1, v___x_342_);
v___x_345_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__6));
v___x_346_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__8));
v___x_347_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__10));
v___x_348_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__12));
v___x_349_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__13));
v___x_350_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_350_, 0, v___x_341_);
lean_ctor_set(v___x_350_, 1, v___x_349_);
v___x_351_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__14));
v___x_352_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__15));
v___x_353_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_353_, 0, v___x_341_);
lean_ctor_set(v___x_353_, 1, v___x_351_);
v___x_354_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__17));
v___x_355_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__18));
v___x_356_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_356_, 0, v___x_341_);
lean_ctor_set(v___x_356_, 1, v___x_355_);
v___x_357_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__19));
v___x_358_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__20));
v___x_359_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_359_, 0, v___x_341_);
lean_ctor_set(v___x_359_, 1, v___x_357_);
v___x_360_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__23));
v___x_361_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__25, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__25);
v___x_362_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__26));
lean_inc_n(v_currMacroScope_338_, 7);
lean_inc_n(v_quotContext_337_, 7);
v___x_363_ = l_Lean_addMacroScope(v_quotContext_337_, v___x_362_, v_currMacroScope_338_);
v___x_364_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__29));
v___x_365_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_365_, 0, v___x_341_);
lean_ctor_set(v___x_365_, 1, v___x_361_);
lean_ctor_set(v___x_365_, 2, v___x_363_);
lean_ctor_set(v___x_365_, 3, v___x_364_);
v___x_366_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__31));
v___x_367_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__32));
v___x_368_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_368_, 0, v___x_341_);
lean_ctor_set(v___x_368_, 1, v___x_367_);
lean_inc_ref(v___x_368_);
v___x_369_ = l_Lean_Syntax_node1(v___x_341_, v___x_366_, v___x_368_);
lean_inc_n(v___x_369_, 3);
v___x_370_ = l_Lean_Syntax_node1(v___x_341_, v___x_347_, v___x_369_);
lean_inc_n(v___x_370_, 3);
v___x_371_ = l_Lean_Syntax_node2(v___x_341_, v___x_360_, v___x_365_, v___x_370_);
lean_inc_ref_n(v___x_359_, 3);
v___x_372_ = l_Lean_Syntax_node2(v___x_341_, v___x_358_, v___x_359_, v___x_371_);
v___x_373_ = l_Lean_Syntax_node1(v___x_341_, v___x_347_, v___x_372_);
v___x_374_ = l_Lean_Syntax_node1(v___x_341_, v___x_346_, v___x_373_);
v___x_375_ = l_Lean_Syntax_node1(v___x_341_, v___x_345_, v___x_374_);
lean_inc_ref_n(v___x_356_, 7);
v___x_376_ = l_Lean_Syntax_node2(v___x_341_, v___x_354_, v___x_356_, v___x_375_);
v___x_377_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__34, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__34_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__34);
v___x_378_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__35));
v___x_379_ = l_Lean_addMacroScope(v_quotContext_337_, v___x_378_, v_currMacroScope_338_);
v___x_380_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__38));
v___x_381_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_381_, 0, v___x_341_);
lean_ctor_set(v___x_381_, 1, v___x_377_);
lean_ctor_set(v___x_381_, 2, v___x_379_);
lean_ctor_set(v___x_381_, 3, v___x_380_);
v___x_382_ = l_Lean_Syntax_node2(v___x_341_, v___x_360_, v___x_381_, v___x_370_);
v___x_383_ = l_Lean_Syntax_node2(v___x_341_, v___x_358_, v___x_359_, v___x_382_);
v___x_384_ = l_Lean_Syntax_node1(v___x_341_, v___x_347_, v___x_383_);
v___x_385_ = l_Lean_Syntax_node1(v___x_341_, v___x_346_, v___x_384_);
v___x_386_ = l_Lean_Syntax_node1(v___x_341_, v___x_345_, v___x_385_);
v___x_387_ = l_Lean_Syntax_node2(v___x_341_, v___x_354_, v___x_356_, v___x_386_);
v___x_388_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__40, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__40_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__40);
v___x_389_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__41));
v___x_390_ = l_Lean_addMacroScope(v_quotContext_337_, v___x_389_, v_currMacroScope_338_);
v___x_391_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__44));
v___x_392_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_392_, 0, v___x_341_);
lean_ctor_set(v___x_392_, 1, v___x_388_);
lean_ctor_set(v___x_392_, 2, v___x_390_);
lean_ctor_set(v___x_392_, 3, v___x_391_);
v___x_393_ = l_Lean_Syntax_node2(v___x_341_, v___x_347_, v___x_369_, v___x_369_);
v___x_394_ = l_Lean_Syntax_node2(v___x_341_, v___x_360_, v___x_392_, v___x_393_);
v___x_395_ = l_Lean_Syntax_node2(v___x_341_, v___x_358_, v___x_359_, v___x_394_);
v___x_396_ = l_Lean_Syntax_node1(v___x_341_, v___x_347_, v___x_395_);
v___x_397_ = l_Lean_Syntax_node1(v___x_341_, v___x_346_, v___x_396_);
v___x_398_ = l_Lean_Syntax_node1(v___x_341_, v___x_345_, v___x_397_);
v___x_399_ = l_Lean_Syntax_node2(v___x_341_, v___x_354_, v___x_356_, v___x_398_);
v___x_400_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__46, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__46_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__46);
v___x_401_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__47));
v___x_402_ = l_Lean_addMacroScope(v_quotContext_337_, v___x_401_, v_currMacroScope_338_);
v___x_403_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__50));
v___x_404_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_404_, 0, v___x_341_);
lean_ctor_set(v___x_404_, 1, v___x_400_);
lean_ctor_set(v___x_404_, 2, v___x_402_);
lean_ctor_set(v___x_404_, 3, v___x_403_);
v___x_405_ = l_Lean_Syntax_node2(v___x_341_, v___x_360_, v___x_404_, v___x_370_);
v___x_406_ = l_Lean_Syntax_node2(v___x_341_, v___x_358_, v___x_359_, v___x_405_);
v___x_407_ = l_Lean_Syntax_node1(v___x_341_, v___x_347_, v___x_406_);
v___x_408_ = l_Lean_Syntax_node1(v___x_341_, v___x_346_, v___x_407_);
v___x_409_ = l_Lean_Syntax_node1(v___x_341_, v___x_345_, v___x_408_);
v___x_410_ = l_Lean_Syntax_node2(v___x_341_, v___x_354_, v___x_356_, v___x_409_);
v___x_411_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__51));
v___x_412_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__52));
v___x_413_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_413_, 0, v___x_341_);
lean_ctor_set(v___x_413_, 1, v___x_411_);
v___x_414_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__54, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__54_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__54);
v___x_415_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__55));
v___x_416_ = l_Lean_addMacroScope(v_quotContext_337_, v___x_415_, v_currMacroScope_338_);
v___x_417_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__58));
v___x_418_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_418_, 0, v___x_341_);
lean_ctor_set(v___x_418_, 1, v___x_414_);
lean_ctor_set(v___x_418_, 2, v___x_416_);
lean_ctor_set(v___x_418_, 3, v___x_417_);
v___x_419_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__60));
v___x_420_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__61));
v___x_421_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_421_, 0, v___x_341_);
lean_ctor_set(v___x_421_, 1, v___x_420_);
v___x_422_ = l_Lean_Syntax_node2(v___x_341_, v___x_419_, v___x_421_, v___x_368_);
v___x_423_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__62));
v___x_424_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__64));
v___x_425_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__66));
v___x_426_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__68, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__68_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__68);
v___x_427_ = lean_box(0);
v___x_428_ = l_Lean_addMacroScope(v_quotContext_337_, v___x_427_, v_currMacroScope_338_);
v___x_429_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__75));
v___x_430_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_430_, 0, v___x_341_);
lean_ctor_set(v___x_430_, 1, v___x_426_);
lean_ctor_set(v___x_430_, 2, v___x_428_);
lean_ctor_set(v___x_430_, 3, v___x_429_);
v___x_431_ = l_Lean_Syntax_node1(v___x_341_, v___x_425_, v___x_430_);
lean_inc_ref(v___x_350_);
v___x_432_ = l_Lean_Syntax_node2(v___x_341_, v___x_424_, v___x_350_, v___x_431_);
v___x_433_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__76));
v___x_434_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__77));
v___x_435_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_435_, 0, v___x_341_);
lean_ctor_set(v___x_435_, 1, v___x_433_);
v___x_436_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__79));
v___x_437_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__80, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__80_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__80);
v___x_438_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_438_, 0, v___x_341_);
lean_ctor_set(v___x_438_, 1, v___x_347_);
lean_ctor_set(v___x_438_, 2, v___x_437_);
v___x_439_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__81));
v___x_440_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_440_, 0, v___x_341_);
lean_ctor_set(v___x_440_, 1, v___x_439_);
lean_inc_n(v___x_422_, 3);
lean_inc_ref_n(v___x_438_, 6);
v___x_441_ = l_Lean_Syntax_node4(v___x_341_, v___x_436_, v___x_370_, v___x_438_, v___x_440_, v___x_422_);
v___x_442_ = l_Lean_Syntax_node2(v___x_341_, v___x_434_, v___x_435_, v___x_441_);
v___x_443_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__82));
v___x_444_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_444_, 0, v___x_341_);
lean_ctor_set(v___x_444_, 1, v___x_443_);
lean_inc_ref(v___x_444_);
v___x_445_ = l_Lean_Syntax_node3(v___x_341_, v___x_423_, v___x_432_, v___x_442_, v___x_444_);
v___x_446_ = l_Lean_Syntax_node2(v___x_341_, v___x_347_, v___x_422_, v___x_445_);
v___x_447_ = l_Lean_Syntax_node2(v___x_341_, v___x_360_, v___x_418_, v___x_446_);
lean_inc_ref(v___x_413_);
v___x_448_ = l_Lean_Syntax_node2(v___x_341_, v___x_412_, v___x_413_, v___x_447_);
v___x_449_ = l_Lean_Syntax_node1(v___x_341_, v___x_347_, v___x_448_);
v___x_450_ = l_Lean_Syntax_node1(v___x_341_, v___x_346_, v___x_449_);
v___x_451_ = l_Lean_Syntax_node1(v___x_341_, v___x_345_, v___x_450_);
v___x_452_ = l_Lean_Syntax_node2(v___x_341_, v___x_354_, v___x_356_, v___x_451_);
v___x_453_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__84, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__84_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__84);
v___x_454_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__85));
v___x_455_ = l_Lean_addMacroScope(v_quotContext_337_, v___x_454_, v_currMacroScope_338_);
v___x_456_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__88));
v___x_457_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_457_, 0, v___x_341_);
lean_ctor_set(v___x_457_, 1, v___x_453_);
lean_ctor_set(v___x_457_, 2, v___x_455_);
lean_ctor_set(v___x_457_, 3, v___x_456_);
v___x_458_ = l_Lean_Syntax_node3(v___x_341_, v___x_347_, v___x_369_, v___x_422_, v___x_422_);
v___x_459_ = l_Lean_Syntax_node2(v___x_341_, v___x_360_, v___x_457_, v___x_458_);
v___x_460_ = l_Lean_Syntax_node2(v___x_341_, v___x_412_, v___x_413_, v___x_459_);
v___x_461_ = l_Lean_Syntax_node1(v___x_341_, v___x_347_, v___x_460_);
v___x_462_ = l_Lean_Syntax_node1(v___x_341_, v___x_346_, v___x_461_);
v___x_463_ = l_Lean_Syntax_node1(v___x_341_, v___x_345_, v___x_462_);
v___x_464_ = l_Lean_Syntax_node2(v___x_341_, v___x_354_, v___x_356_, v___x_463_);
v___x_465_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__89));
v___x_466_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__90));
v___x_467_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_467_, 0, v___x_341_);
lean_ctor_set(v___x_467_, 1, v___x_465_);
v___x_468_ = l_Lean_Syntax_node3(v___x_341_, v___x_466_, v___x_467_, v___x_438_, v___x_438_);
v___x_469_ = l_Lean_Syntax_node1(v___x_341_, v___x_347_, v___x_468_);
v___x_470_ = l_Lean_Syntax_node1(v___x_341_, v___x_346_, v___x_469_);
v___x_471_ = l_Lean_Syntax_node1(v___x_341_, v___x_345_, v___x_470_);
v___x_472_ = l_Lean_Syntax_node2(v___x_341_, v___x_354_, v___x_356_, v___x_471_);
v___x_473_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__91));
v___x_474_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__92));
v___x_475_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_475_, 0, v___x_341_);
lean_ctor_set(v___x_475_, 1, v___x_473_);
v___x_476_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__94));
v___x_477_ = l_Lean_Syntax_node1(v___x_341_, v___x_476_, v___x_438_);
v___x_478_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___closed__95));
v___x_479_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_479_, 0, v___x_341_);
lean_ctor_set(v___x_479_, 1, v___x_478_);
v___x_480_ = l_Lean_Syntax_node1(v___x_341_, v___x_347_, v___x_479_);
v___x_481_ = l_Lean_Syntax_node6(v___x_341_, v___x_474_, v___x_475_, v___x_477_, v___x_438_, v___x_480_, v___x_438_, v___x_438_);
v___x_482_ = l_Lean_Syntax_node1(v___x_341_, v___x_347_, v___x_481_);
v___x_483_ = l_Lean_Syntax_node1(v___x_341_, v___x_346_, v___x_482_);
v___x_484_ = l_Lean_Syntax_node1(v___x_341_, v___x_345_, v___x_483_);
v___x_485_ = l_Lean_Syntax_node2(v___x_341_, v___x_354_, v___x_356_, v___x_484_);
v___x_486_ = l_Lean_Syntax_node8(v___x_341_, v___x_347_, v___x_376_, v___x_387_, v___x_399_, v___x_410_, v___x_452_, v___x_464_, v___x_472_, v___x_485_);
v___x_487_ = l_Lean_Syntax_node2(v___x_341_, v___x_352_, v___x_353_, v___x_486_);
v___x_488_ = l_Lean_Syntax_node1(v___x_341_, v___x_347_, v___x_487_);
v___x_489_ = l_Lean_Syntax_node1(v___x_341_, v___x_346_, v___x_488_);
v___x_490_ = l_Lean_Syntax_node1(v___x_341_, v___x_345_, v___x_489_);
v___x_491_ = l_Lean_Syntax_node3(v___x_341_, v___x_348_, v___x_350_, v___x_490_, v___x_444_);
v___x_492_ = l_Lean_Syntax_node1(v___x_341_, v___x_347_, v___x_491_);
v___x_493_ = l_Lean_Syntax_node1(v___x_341_, v___x_346_, v___x_492_);
v___x_494_ = l_Lean_Syntax_node1(v___x_341_, v___x_345_, v___x_493_);
v___x_495_ = l_Lean_Syntax_node2(v___x_341_, v___x_343_, v___x_344_, v___x_494_);
v___x_496_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_496_, 0, v___x_495_);
lean_ctor_set(v___x_496_, 1, v_a_332_);
return v___x_496_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1___boxed(lean_object* v_x_497_, lean_object* v_a_498_, lean_object* v_a_499_){
_start:
{
lean_object* v_res_500_; 
v_res_500_ = lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Concrete______macroRules__TensorEngine__Rules__tacticPl__tac__1(v_x_497_, v_a_498_, v_a_499_);
lean_dec_ref(v_a_498_);
return v_res_500_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Concrete_0__TensorEngine_Rules_Claim_coef_match__1_splitter___redArg(lean_object* v_x_501_, lean_object* v_h__1_502_, lean_object* v_h__2_503_){
_start:
{
if (lean_obj_tag(v_x_501_) == 0)
{
lean_object* v___x_504_; lean_object* v___x_505_; 
lean_dec(v_h__1_502_);
v___x_504_ = lean_box(0);
v___x_505_ = lean_apply_1(v_h__2_503_, v___x_504_);
return v___x_505_;
}
else
{
lean_object* v_val_506_; lean_object* v___x_507_; 
lean_dec(v_h__2_503_);
v_val_506_ = lean_ctor_get(v_x_501_, 0);
lean_inc(v_val_506_);
lean_dec_ref_known(v_x_501_, 1);
v___x_507_ = lean_apply_1(v_h__1_502_, v_val_506_);
return v___x_507_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Concrete_0__TensorEngine_Rules_Claim_coef_match__1_splitter(lean_object* v_motive_508_, lean_object* v_x_509_, lean_object* v_h__1_510_, lean_object* v_h__2_511_){
_start:
{
if (lean_obj_tag(v_x_509_) == 0)
{
lean_object* v___x_512_; lean_object* v___x_513_; 
lean_dec(v_h__1_510_);
v___x_512_ = lean_box(0);
v___x_513_ = lean_apply_1(v_h__2_511_, v___x_512_);
return v___x_513_;
}
else
{
lean_object* v_val_514_; lean_object* v___x_515_; 
lean_dec(v_h__2_511_);
v_val_514_ = lean_ctor_get(v_x_509_, 0);
lean_inc(v_val_514_);
lean_dec_ref_known(v_x_509_, 1);
v___x_515_ = lean_apply_1(v_h__1_510_, v_val_514_);
return v___x_515_;
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__2(lean_object* v___f_516_, lean_object* v_a_517_, lean_object* v_b_518_){
_start:
{
uint8_t v___x_519_; 
lean_inc_ref(v___f_516_);
v___x_519_ = l_instDecidableEqProd___redArg(v___f_516_, v___f_516_, v_a_517_, v_b_518_);
return v___x_519_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__2___boxed(lean_object* v___f_520_, lean_object* v_a_521_, lean_object* v_b_522_){
_start:
{
uint8_t v_res_523_; lean_object* v_r_524_; 
v_res_523_ = lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__2(v___f_520_, v_a_521_, v_b_522_);
v_r_524_ = lean_box(v_res_523_);
return v_r_524_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__0(lean_object* v___x_525_, lean_object* v_a_526_, lean_object* v_b_527_){
_start:
{
lean_object* v___x_528_; uint8_t v___x_529_; 
v___x_528_ = lean_alloc_closure((void*)(l_instDecidableEqRat___boxed), 2, 0);
v___x_529_ = l_instDecidableEqProd___redArg(v___x_525_, v___x_528_, v_a_526_, v_b_527_);
return v___x_529_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__0___boxed(lean_object* v___x_530_, lean_object* v_a_531_, lean_object* v_b_532_){
_start:
{
uint8_t v_res_533_; lean_object* v_r_534_; 
v_res_533_ = lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__0(v___x_530_, v_a_531_, v_b_532_);
v_r_534_ = lean_box(v_res_533_);
return v_r_534_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3___closed__0(void){
_start:
{
lean_object* v___x_535_; lean_object* v___f_536_; 
v___x_535_ = lean_alloc_closure((void*)(l_instDecidableEqString___boxed), 2, 0);
v___f_536_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__0___boxed), 3, 1);
lean_closure_set(v___f_536_, 0, v___x_535_);
return v___f_536_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3___closed__1(void){
_start:
{
lean_object* v___f_537_; lean_object* v___f_538_; 
v___f_537_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3___closed__0, &lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3___closed__0);
v___f_538_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_decEqOptExp___lam__1___boxed), 3, 1);
lean_closure_set(v___f_538_, 0, v___f_537_);
return v___f_538_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3(lean_object* v_a_539_, lean_object* v_b_540_){
_start:
{
lean_object* v___x_541_; lean_object* v___f_542_; uint8_t v___x_543_; 
v___x_541_ = lean_alloc_closure((void*)(l_instDecidableEqString___boxed), 2, 0);
v___f_542_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3___closed__1, &lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3___closed__1);
v___x_543_ = l_instDecidableEqProd___redArg(v___x_541_, v___f_542_, v_a_539_, v_b_540_);
return v___x_543_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3___boxed(lean_object* v_a_544_, lean_object* v_b_545_){
_start:
{
uint8_t v_res_546_; lean_object* v_r_547_; 
v_res_546_ = lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___lam__3(v_a_544_, v_b_545_);
v_r_547_ = lean_box(v_res_546_);
return v_r_547_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq(lean_object* v_x_551_, lean_object* v_x_552_){
_start:
{
lean_object* v_requires_553_; lean_object* v_emits_554_; lean_object* v_requires_555_; lean_object* v_emits_556_; lean_object* v___f_557_; uint8_t v___x_558_; 
v_requires_553_ = lean_ctor_get(v_x_551_, 0);
lean_inc(v_requires_553_);
v_emits_554_ = lean_ctor_get(v_x_551_, 1);
lean_inc(v_emits_554_);
lean_dec_ref(v_x_551_);
v_requires_555_ = lean_ctor_get(v_x_552_, 0);
lean_inc(v_requires_555_);
v_emits_556_ = lean_ctor_get(v_x_552_, 1);
lean_inc(v_emits_556_);
lean_dec_ref(v_x_552_);
v___f_557_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___closed__0));
v___x_558_ = l_instDecidableEqList___redArg(v___f_557_, v_requires_553_, v_requires_555_);
if (v___x_558_ == 0)
{
lean_dec(v_emits_556_);
lean_dec(v_emits_554_);
return v___x_558_;
}
else
{
lean_object* v___f_559_; uint8_t v___x_560_; 
v___f_559_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___closed__1));
v___x_560_ = l_instDecidableEqList___redArg(v___f_559_, v_emits_554_, v_emits_556_);
return v___x_560_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq___boxed(lean_object* v_x_561_, lean_object* v_x_562_){
_start:
{
uint8_t v_res_563_; lean_object* v_r_564_; 
v_res_563_ = lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq(v_x_561_, v_x_562_);
v_r_564_ = lean_box(v_res_563_);
return v_r_564_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects(lean_object* v_x_565_, lean_object* v_x_566_){
_start:
{
uint8_t v___x_567_; 
v___x_567_ = lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects_decEq(v_x_565_, v_x_566_);
return v___x_567_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects___boxed(lean_object* v_x_568_, lean_object* v_x_569_){
_start:
{
uint8_t v_res_570_; lean_object* v_r_571_; 
v_res_570_ = lp_TensorEngine_TensorEngine_Rules_instDecidableEqEffects(v_x_568_, v_x_569_);
v_r_571_ = lean_box(v_res_570_);
return v_r_571_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__9(void){
_start:
{
lean_object* v___x_597_; lean_object* v___x_598_; 
v___x_597_ = lean_unsigned_to_nat(1u);
v___x_598_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalRPow_spec__0(v___x_597_);
return v___x_598_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__10(void){
_start:
{
lean_object* v___x_599_; lean_object* v___x_600_; 
v___x_599_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__9, &lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__9);
v___x_600_ = l_Rat_neg(v___x_599_);
return v___x_600_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__11(void){
_start:
{
lean_object* v___x_601_; lean_object* v___x_602_; 
v___x_601_ = lean_unsigned_to_nat(2u);
v___x_602_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalRPow_spec__0(v___x_601_);
return v___x_602_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__12(void){
_start:
{
lean_object* v___x_603_; lean_object* v___x_604_; lean_object* v___x_605_; 
v___x_603_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__11, &lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__11);
v___x_604_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__10, &lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__10);
v___x_605_ = l_Rat_div(v___x_604_, v___x_603_);
return v___x_605_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__13(void){
_start:
{
lean_object* v___x_606_; lean_object* v___x_607_; 
v___x_606_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__12, &lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__12);
v___x_607_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_width(v___x_606_);
return v___x_607_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__14(void){
_start:
{
lean_object* v___x_608_; lean_object* v___x_609_; lean_object* v___x_610_; 
v___x_608_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__7));
v___x_609_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__13, &lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__13);
v___x_610_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_610_, 0, v___x_609_);
lean_ctor_set(v___x_610_, 1, v___x_608_);
return v___x_610_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__16(void){
_start:
{
lean_object* v___x_614_; lean_object* v___x_615_; lean_object* v___x_616_; 
v___x_614_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__15));
v___x_615_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__14, &lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__14);
v___x_616_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_616_, 0, v___x_615_);
lean_ctor_set(v___x_616_, 1, v___x_614_);
return v___x_616_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__17(void){
_start:
{
lean_object* v___x_617_; lean_object* v___x_618_; lean_object* v___x_619_; 
v___x_617_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__16, &lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__16);
v___x_618_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__8));
v___x_619_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_619_, 0, v___x_618_);
lean_ctor_set(v___x_619_, 1, v___x_617_);
return v___x_619_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__18(void){
_start:
{
lean_object* v___x_620_; lean_object* v___x_621_; lean_object* v___x_622_; 
v___x_620_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__17, &lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__17);
v___x_621_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__8));
v___x_622_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_622_, 0, v___x_621_);
lean_ctor_set(v___x_622_, 1, v___x_620_);
return v___x_622_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__19(void){
_start:
{
lean_object* v___x_623_; lean_object* v___x_624_; lean_object* v___x_625_; 
v___x_623_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__18, &lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__18);
v___x_624_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__8));
v___x_625_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_625_, 0, v___x_624_);
lean_ctor_set(v___x_625_, 1, v___x_623_);
return v___x_625_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__20(void){
_start:
{
lean_object* v___x_626_; lean_object* v___x_627_; lean_object* v___x_628_; 
v___x_626_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__19, &lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__19);
v___x_627_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__5));
v___x_628_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_628_, 0, v___x_627_);
lean_ctor_set(v___x_628_, 1, v___x_626_);
return v___x_628_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__21(void){
_start:
{
lean_object* v___x_629_; lean_object* v___x_630_; lean_object* v___x_631_; 
v___x_629_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__20, &lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__20);
v___x_630_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__5));
v___x_631_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_631_, 0, v___x_630_);
lean_ctor_set(v___x_631_, 1, v___x_629_);
return v___x_631_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__22(void){
_start:
{
lean_object* v___x_632_; lean_object* v___x_633_; lean_object* v___x_634_; 
v___x_632_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__21, &lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__21);
v___x_633_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__5));
v___x_634_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_634_, 0, v___x_633_);
lean_ctor_set(v___x_634_, 1, v___x_632_);
return v___x_634_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__23(void){
_start:
{
lean_object* v___x_635_; lean_object* v___x_636_; lean_object* v___x_637_; 
v___x_635_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__22, &lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__22);
v___x_636_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__2));
v___x_637_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_637_, 0, v___x_636_);
lean_ctor_set(v___x_637_, 1, v___x_635_);
return v___x_637_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals(void){
_start:
{
lean_object* v___x_638_; 
v___x_638_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__23, &lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals___closed__23);
return v___x_638_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelGraphBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_ExamplesBasic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Concrete(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelGraphBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_ExamplesBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_Mlp2_vals = _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_vals();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Mlp2_vals);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
