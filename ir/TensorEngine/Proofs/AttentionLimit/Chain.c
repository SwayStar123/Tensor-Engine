// Lean compiler output
// Module: TensorEngine.Proofs.AttentionLimit.Chain
// Imports: public import Init public meta import Init public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.AttentionLimit.Limit public import TensorEngine.Proofs.AttentionLimit.RowEval public import TensorEngine.Proofs.AttentionLimit.Step2G public import TensorEngine.Proofs.AttentionLimit.Step2Forms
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
lean_object* l_Lean_Name_str___override(lean_object*, lean_object*);
lean_object* l_Lean_Name_num___override(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_isOfKind(lean_object*, lean_object*);
lean_object* l_Lean_SourceInfo_fromRef(lean_object*, uint8_t);
lean_object* l_Lean_Name_mkStr4(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Name_mkStr1(lean_object*);
lean_object* l_Array_mkArray0(lean_object*);
lean_object* l_Lean_Syntax_node1(lean_object*, lean_object*, lean_object*);
lean_object* l_String_toRawSubstring_x27(lean_object*);
lean_object* l_Lean_Name_mkStr2(lean_object*, lean_object*);
lean_object* l_Lean_addMacroScope(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Name_mkStr5(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node6(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_to_int(lean_object*);
lean_object* l_Repr_addAppParen(lean_object*, lean_object*);
lean_object* l_Nat_reprFast(lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_xI___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_xI___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_xI(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_xI___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_dlY___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_dlY(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_dlY___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorIdx___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorIdx___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorIdx(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorIdx___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_emb_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_emb_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_emb_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rd_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rd_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rd_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_qq_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_qq_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_qq_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_kk_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_kk_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_kk_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_vv_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_vv_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_vv_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_qk_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_qk_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_qk_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rf0_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rf0_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rf0_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b0v_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b0v_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b0v_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rf1_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rf1_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rf1_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_f0f1_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_f0f1_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_f0f1_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b1v_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b1v_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b1v_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b1b0_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b1b0_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b1b0_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery_decEq___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery_decEq___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery_decEq(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery_decEq___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 46, .m_capacity = 46, .m_length = 45, .m_data = "TensorEngine.Programs.AttnNet.Ch.GramQuery.rd"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 47, .m_capacity = 47, .m_length = 46, .m_data = "TensorEngine.Programs.AttnNet.Ch.GramQuery.emb"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__3_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__4_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 46, .m_capacity = 46, .m_length = 45, .m_data = "TensorEngine.Programs.AttnNet.Ch.GramQuery.qq"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__8_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 46, .m_capacity = 46, .m_length = 45, .m_data = "TensorEngine.Programs.AttnNet.Ch.GramQuery.kk"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__10_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__11_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__12_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 46, .m_capacity = 46, .m_length = 45, .m_data = "TensorEngine.Programs.AttnNet.Ch.GramQuery.vv"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__13_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__13_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__14_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__15_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 46, .m_capacity = 46, .m_length = 45, .m_data = "TensorEngine.Programs.AttnNet.Ch.GramQuery.qk"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__16_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__17_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__17_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__18_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 47, .m_capacity = 47, .m_length = 46, .m_data = "TensorEngine.Programs.AttnNet.Ch.GramQuery.rf0"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__19_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__19_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__20_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__20_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__21_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 47, .m_capacity = 47, .m_length = 46, .m_data = "TensorEngine.Programs.AttnNet.Ch.GramQuery.b0v"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__22_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__22_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__23_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__23_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__24_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 47, .m_capacity = 47, .m_length = 46, .m_data = "TensorEngine.Programs.AttnNet.Ch.GramQuery.rf1"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__25_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__25_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__26_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__26_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__27_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 48, .m_capacity = 48, .m_length = 47, .m_data = "TensorEngine.Programs.AttnNet.Ch.GramQuery.f0f1"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__28_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__28_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__29_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__29_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__30_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 47, .m_capacity = 47, .m_length = 46, .m_data = "TensorEngine.Programs.AttnNet.Ch.GramQuery.b1v"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__31_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__31_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__32_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__32_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__33_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 48, .m_capacity = 48, .m_length = 47, .m_data = "TensorEngine.Programs.AttnNet.Ch.GramQuery.b1b0"};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__34 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__34_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__34_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__35_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__35_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__36_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery(lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "_private"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__0_value),LEAN_SCALAR_PTR_LITERAL(103, 214, 75, 80, 34, 198, 193, 153)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "TensorEngine"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__2_value),LEAN_SCALAR_PTR_LITERAL(60, 86, 75, 104, 125, 210, 160, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__3_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Proofs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__4_value),LEAN_SCALAR_PTR_LITERAL(83, 3, 10, 103, 110, 218, 85, 76)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "AttentionLimit"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__5_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__6_value),LEAN_SCALAR_PTR_LITERAL(14, 172, 54, 56, 197, 211, 154, 68)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__7_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "Chain"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__7_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__8_value),LEAN_SCALAR_PTR_LITERAL(35, 103, 162, 85, 54, 73, 117, 182)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(238, 181, 187, 202, 204, 172, 83, 28)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__10_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__2_value),LEAN_SCALAR_PTR_LITERAL(169, 8, 193, 100, 41, 99, 209, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__11_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "Programs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__11_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__12_value),LEAN_SCALAR_PTR_LITERAL(194, 195, 157, 123, 51, 222, 220, 182)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__13_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "AttnNet"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__14_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__13_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__14_value),LEAN_SCALAR_PTR_LITERAL(196, 174, 176, 135, 175, 233, 165, 56)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__15_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Ch"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__16_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__15_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__16_value),LEAN_SCALAR_PTR_LITERAL(65, 43, 255, 52, 93, 225, 170, 100)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__17_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "tacticBsimp"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__18_value),LEAN_SCALAR_PTR_LITERAL(255, 69, 245, 155, 24, 74, 89, 53)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__19_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "bsimp"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 8, .m_other = 1, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__20_value),LEAN_SCALAR_PTR_LITERAL(0, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__21_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__19_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__21_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__22_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__22_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__0_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Tactic"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__2_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "simp"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(50, 13, 241, 145, 67, 153, 105, 177)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "optConfig"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__5_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__6_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__6_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__6_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__6_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__6_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__6_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(137, 208, 10, 74, 108, 50, 106, 48)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__6_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__7_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__7_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__8_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__9;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "only"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__10_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "["};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__11_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "simpLemma"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__13_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__13_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__13_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__13_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__13_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__13_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__12_value),LEAN_SCALAR_PTR_LITERAL(38, 215, 101, 250, 181, 108, 118, 102)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__13_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 16, .m_capacity = 16, .m_length = 15, .m_data = "RE.bil_add_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__14_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__15;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "RE"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "bil_add_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__17_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__18_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__18_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(119, 149, 205, 37, 83, 212, 233, 85)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__19_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__19_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__19_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__19_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__19_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__19_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__19_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__19_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(241, 181, 242, 171, 132, 184, 80, 131)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__19_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__20_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__21_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ","};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__22_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "RE.bil_add_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__23 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__23_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__24;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "bil_add_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__25 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__25_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__26_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__26_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(95, 41, 7, 190, 154, 127, 53, 215)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__26 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__26_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__27_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__27_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__27_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__27_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__27_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__27_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__27_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__27_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(57, 255, 64, 151, 18, 199, 13, 202)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__27 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__27_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__27_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__28 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__28_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__28_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__29 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__29_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 16, .m_capacity = 16, .m_length = 15, .m_data = "RE.bil_sub_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__30 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__30_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__31_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__31;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "bil_sub_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__32 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__32_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__33_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__33_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__32_value),LEAN_SCALAR_PTR_LITERAL(138, 224, 44, 14, 136, 108, 134, 101)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__33 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__33_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__34_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__34_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__34_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__34_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__34_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__34_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__34_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__34_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__32_value),LEAN_SCALAR_PTR_LITERAL(100, 126, 241, 197, 213, 216, 195, 88)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__34 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__34_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__34_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__35 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__35_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__35_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__36 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__36_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "RE.bil_sub_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__37 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__37_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__38_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__38;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "bil_sub_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__39 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__39_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__40_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__40_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__39_value),LEAN_SCALAR_PTR_LITERAL(199, 35, 219, 113, 210, 137, 161, 148)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__40 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__40_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__41_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__41_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__41_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__41_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__41_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__41_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__41_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__41_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__39_value),LEAN_SCALAR_PTR_LITERAL(161, 169, 27, 7, 151, 180, 12, 174)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__41 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__41_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__41_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__42 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__42_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__42_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__43 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__43_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "RE.bil_smul_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__44 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__44_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__45_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__45;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "bil_smul_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__46 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__46_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__47_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__47_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__46_value),LEAN_SCALAR_PTR_LITERAL(56, 55, 151, 1, 46, 36, 225, 57)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__47 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__47_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__48_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__48_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__48_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__48_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__48_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__48_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__48_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__48_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__46_value),LEAN_SCALAR_PTR_LITERAL(6, 174, 202, 54, 84, 74, 46, 74)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__48 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__48_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__49_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__48_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__49 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__49_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__49_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__50 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__50_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = "RE.bil_smul_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__51 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__51_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__52_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__52;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "bil_smul_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__53 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__53_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__54_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__54_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__53_value),LEAN_SCALAR_PTR_LITERAL(217, 41, 137, 173, 97, 86, 127, 170)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__54 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__54_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__55_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__55_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__55_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__55_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__55_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__55_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__55_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__55_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__55_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__53_value),LEAN_SCALAR_PTR_LITERAL(191, 126, 135, 255, 97, 176, 29, 169)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__55 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__55_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__55_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__56 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__56_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__57_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__56_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__57 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__57_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__58_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 16, .m_capacity = 16, .m_length = 15, .m_data = "RE.bil_sum_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__58 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__58_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__59_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__59;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "bil_sum_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__60 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__60_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__61_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__61_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__61_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__60_value),LEAN_SCALAR_PTR_LITERAL(159, 238, 54, 116, 48, 227, 11, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__61 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__61_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__62_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__62_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__62_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__62_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__62_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__62_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__62_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__62_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__62_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__60_value),LEAN_SCALAR_PTR_LITERAL(121, 132, 107, 229, 49, 13, 150, 253)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__62 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__62_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__63_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__62_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__63 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__63_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__64_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__63_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__64 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__64_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__65_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "RE.bil_sum_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__65 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__65_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__66_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__66;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__67_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "bil_sum_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__67 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__67_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__68_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__68_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__68_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__67_value),LEAN_SCALAR_PTR_LITERAL(86, 86, 77, 61, 68, 204, 66, 61)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__68 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__68_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__69_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__69_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__69_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__69_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__69_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__69_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__69_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__69_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__69_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__67_value),LEAN_SCALAR_PTR_LITERAL(232, 108, 43, 24, 186, 152, 25, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__69 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__69_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__70_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__69_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__70 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__70_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__71_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__70_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__71 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__71_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__72_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "RE.bil_zero_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__72 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__72_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__73_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__73;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__74_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "bil_zero_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__74 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__74_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__75_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__75_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__75_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__74_value),LEAN_SCALAR_PTR_LITERAL(147, 225, 92, 102, 5, 231, 235, 22)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__75 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__75_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__76_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__76_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__76_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__76_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__76_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__76_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__76_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__76_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__76_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__74_value),LEAN_SCALAR_PTR_LITERAL(5, 232, 123, 165, 217, 68, 167, 211)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__76 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__76_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__77_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__76_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__77 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__77_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__78_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__77_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__78 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__78_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__79_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = "RE.bil_zero_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__79 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__79_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__80_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__80;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__81_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "bil_zero_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__81 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__81_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__82_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__82_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__82_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__81_value),LEAN_SCALAR_PTR_LITERAL(149, 91, 50, 203, 221, 68, 158, 20)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__82 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__82_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__83_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__83_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__83_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__83_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__83_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__83_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__83_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__16_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__83_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__83_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__81_value),LEAN_SCALAR_PTR_LITERAL(3, 173, 219, 181, 216, 95, 224, 187)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__83 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__83_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__84_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__83_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__84 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__84_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__85_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__84_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__85 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__85_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__86_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "B_bs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__86 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__86_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__87_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__87;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__88_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__86_value),LEAN_SCALAR_PTR_LITERAL(30, 126, 45, 167, 170, 211, 197, 13)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__88 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__88_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__89_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__89_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__89_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__89_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__89_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__89_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__89_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__16_value),LEAN_SCALAR_PTR_LITERAL(212, 186, 217, 19, 175, 72, 124, 150)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__89_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__89_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__86_value),LEAN_SCALAR_PTR_LITERAL(125, 137, 83, 166, 215, 8, 3, 195)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__89 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__89_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__90_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__89_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__90 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__90_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__91_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__90_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__91 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__91_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__92_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "]"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__92 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__92_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_xI___redArg(lean_object* v_p_1_, lean_object* v_c_2_){
_start:
{
uint8_t v___x_3_; 
v___x_3_ = lean_nat_dec_eq(v_p_1_, v_c_2_);
if (v___x_3_ == 0)
{
lean_object* v___x_4_; 
v___x_4_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_4_;
}
else
{
lean_object* v___x_5_; 
v___x_5_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_5_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_xI___redArg___boxed(lean_object* v_p_6_, lean_object* v_c_7_){
_start:
{
lean_object* v_res_8_; 
v_res_8_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_xI___redArg(v_p_6_, v_c_7_);
lean_dec(v_c_7_);
lean_dec(v_p_6_);
return v_res_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_xI(lean_object* v_S_9_, lean_object* v_p_10_, lean_object* v_c_11_){
_start:
{
uint8_t v___x_12_; 
v___x_12_ = lean_nat_dec_eq(v_p_10_, v_c_11_);
if (v___x_12_ == 0)
{
lean_object* v___x_13_; 
v___x_13_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_13_;
}
else
{
lean_object* v___x_14_; 
v___x_14_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_14_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_xI___boxed(lean_object* v_S_15_, lean_object* v_p_16_, lean_object* v_c_17_){
_start:
{
lean_object* v_res_18_; 
v_res_18_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_xI(v_S_15_, v_p_16_, v_c_17_);
lean_dec(v_c_17_);
lean_dec(v_p_16_);
lean_dec(v_S_15_);
return v_res_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_dlY___redArg(lean_object* v_y_19_, lean_object* v_p_20_, lean_object* v_f_21_){
_start:
{
lean_object* v___x_22_; lean_object* v___f_23_; lean_object* v___f_24_; 
v___x_22_ = lean_apply_1(v_y_19_, v_p_20_);
v___f_23_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_23_, 0, v___x_22_);
v___f_24_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_24_, 0, v_f_21_);
lean_closure_set(v___f_24_, 1, v___f_23_);
return v___f_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_dlY(lean_object* v_S_25_, lean_object* v_y_26_, lean_object* v_p_27_, lean_object* v_f_28_){
_start:
{
lean_object* v___x_29_; lean_object* v___f_30_; lean_object* v___f_31_; 
v___x_29_ = lean_apply_1(v_y_26_, v_p_27_);
v___f_30_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_30_, 0, v___x_29_);
v___f_31_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_31_, 0, v_f_28_);
lean_closure_set(v___f_31_, 1, v___f_30_);
return v___f_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_dlY___boxed(lean_object* v_S_32_, lean_object* v_y_33_, lean_object* v_p_34_, lean_object* v_f_35_){
_start:
{
lean_object* v_res_36_; 
v_res_36_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_dlY(v_S_32_, v_y_33_, v_p_34_, v_f_35_);
lean_dec(v_S_32_);
return v_res_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorIdx___redArg(lean_object* v_x_37_){
_start:
{
switch(lean_obj_tag(v_x_37_))
{
case 0:
{
lean_object* v___x_38_; 
v___x_38_ = lean_unsigned_to_nat(0u);
return v___x_38_;
}
case 1:
{
lean_object* v___x_39_; 
v___x_39_ = lean_unsigned_to_nat(1u);
return v___x_39_;
}
case 2:
{
lean_object* v___x_40_; 
v___x_40_ = lean_unsigned_to_nat(2u);
return v___x_40_;
}
case 3:
{
lean_object* v___x_41_; 
v___x_41_ = lean_unsigned_to_nat(3u);
return v___x_41_;
}
case 4:
{
lean_object* v___x_42_; 
v___x_42_ = lean_unsigned_to_nat(4u);
return v___x_42_;
}
case 5:
{
lean_object* v___x_43_; 
v___x_43_ = lean_unsigned_to_nat(5u);
return v___x_43_;
}
case 6:
{
lean_object* v___x_44_; 
v___x_44_ = lean_unsigned_to_nat(6u);
return v___x_44_;
}
case 7:
{
lean_object* v___x_45_; 
v___x_45_ = lean_unsigned_to_nat(7u);
return v___x_45_;
}
case 8:
{
lean_object* v___x_46_; 
v___x_46_ = lean_unsigned_to_nat(8u);
return v___x_46_;
}
case 9:
{
lean_object* v___x_47_; 
v___x_47_ = lean_unsigned_to_nat(9u);
return v___x_47_;
}
case 10:
{
lean_object* v___x_48_; 
v___x_48_ = lean_unsigned_to_nat(10u);
return v___x_48_;
}
default: 
{
lean_object* v___x_49_; 
v___x_49_ = lean_unsigned_to_nat(11u);
return v___x_49_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorIdx___redArg___boxed(lean_object* v_x_50_){
_start:
{
lean_object* v_res_51_; 
v_res_51_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorIdx___redArg(v_x_50_);
lean_dec(v_x_50_);
return v_res_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorIdx(lean_object* v_S_52_, lean_object* v_d_53_, lean_object* v_x_54_){
_start:
{
lean_object* v___x_55_; 
v___x_55_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorIdx___redArg(v_x_54_);
return v___x_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorIdx___boxed(lean_object* v_S_56_, lean_object* v_d_57_, lean_object* v_x_58_){
_start:
{
lean_object* v_res_59_; 
v_res_59_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorIdx(v_S_56_, v_d_57_, v_x_58_);
lean_dec(v_x_58_);
lean_dec(v_d_57_);
lean_dec(v_S_56_);
return v_res_59_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(lean_object* v_t_60_, lean_object* v_k_61_){
_start:
{
switch(lean_obj_tag(v_t_60_))
{
case 1:
{
return v_k_61_;
}
case 6:
{
lean_object* v_p_62_; lean_object* v___x_63_; 
v_p_62_ = lean_ctor_get(v_t_60_, 0);
lean_inc(v_p_62_);
lean_dec_ref_known(v_t_60_, 1);
v___x_63_ = lean_apply_1(v_k_61_, v_p_62_);
return v___x_63_;
}
case 8:
{
lean_object* v_p_64_; lean_object* v___x_65_; 
v_p_64_ = lean_ctor_get(v_t_60_, 0);
lean_inc(v_p_64_);
lean_dec_ref_known(v_t_60_, 1);
v___x_65_ = lean_apply_1(v_k_61_, v_p_64_);
return v___x_65_;
}
default: 
{
lean_object* v_c_66_; lean_object* v_c_x27_67_; lean_object* v___x_68_; 
v_c_66_ = lean_ctor_get(v_t_60_, 0);
lean_inc(v_c_66_);
v_c_x27_67_ = lean_ctor_get(v_t_60_, 1);
lean_inc(v_c_x27_67_);
lean_dec(v_t_60_);
v___x_68_ = lean_apply_2(v_k_61_, v_c_66_, v_c_x27_67_);
return v___x_68_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim(lean_object* v_S_69_, lean_object* v_d_70_, lean_object* v_motive_71_, lean_object* v_ctorIdx_72_, lean_object* v_t_73_, lean_object* v_h_74_, lean_object* v_k_75_){
_start:
{
lean_object* v___x_76_; 
v___x_76_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_73_, v_k_75_);
return v___x_76_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___boxed(lean_object* v_S_77_, lean_object* v_d_78_, lean_object* v_motive_79_, lean_object* v_ctorIdx_80_, lean_object* v_t_81_, lean_object* v_h_82_, lean_object* v_k_83_){
_start:
{
lean_object* v_res_84_; 
v_res_84_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim(v_S_77_, v_d_78_, v_motive_79_, v_ctorIdx_80_, v_t_81_, v_h_82_, v_k_83_);
lean_dec(v_ctorIdx_80_);
lean_dec(v_d_78_);
lean_dec(v_S_77_);
return v_res_84_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_emb_elim___redArg(lean_object* v_t_85_, lean_object* v_emb_86_){
_start:
{
lean_object* v___x_87_; 
v___x_87_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_85_, v_emb_86_);
return v___x_87_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_emb_elim(lean_object* v_S_88_, lean_object* v_d_89_, lean_object* v_motive_90_, lean_object* v_t_91_, lean_object* v_h_92_, lean_object* v_emb_93_){
_start:
{
lean_object* v___x_94_; 
v___x_94_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_91_, v_emb_93_);
return v___x_94_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_emb_elim___boxed(lean_object* v_S_95_, lean_object* v_d_96_, lean_object* v_motive_97_, lean_object* v_t_98_, lean_object* v_h_99_, lean_object* v_emb_100_){
_start:
{
lean_object* v_res_101_; 
v_res_101_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_emb_elim(v_S_95_, v_d_96_, v_motive_97_, v_t_98_, v_h_99_, v_emb_100_);
lean_dec(v_d_96_);
lean_dec(v_S_95_);
return v_res_101_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rd_elim___redArg(lean_object* v_t_102_, lean_object* v_rd_103_){
_start:
{
lean_object* v___x_104_; 
v___x_104_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_102_, v_rd_103_);
return v___x_104_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rd_elim(lean_object* v_S_105_, lean_object* v_d_106_, lean_object* v_motive_107_, lean_object* v_t_108_, lean_object* v_h_109_, lean_object* v_rd_110_){
_start:
{
lean_object* v___x_111_; 
v___x_111_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_108_, v_rd_110_);
return v___x_111_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rd_elim___boxed(lean_object* v_S_112_, lean_object* v_d_113_, lean_object* v_motive_114_, lean_object* v_t_115_, lean_object* v_h_116_, lean_object* v_rd_117_){
_start:
{
lean_object* v_res_118_; 
v_res_118_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rd_elim(v_S_112_, v_d_113_, v_motive_114_, v_t_115_, v_h_116_, v_rd_117_);
lean_dec(v_d_113_);
lean_dec(v_S_112_);
return v_res_118_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_qq_elim___redArg(lean_object* v_t_119_, lean_object* v_qq_120_){
_start:
{
lean_object* v___x_121_; 
v___x_121_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_119_, v_qq_120_);
return v___x_121_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_qq_elim(lean_object* v_S_122_, lean_object* v_d_123_, lean_object* v_motive_124_, lean_object* v_t_125_, lean_object* v_h_126_, lean_object* v_qq_127_){
_start:
{
lean_object* v___x_128_; 
v___x_128_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_125_, v_qq_127_);
return v___x_128_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_qq_elim___boxed(lean_object* v_S_129_, lean_object* v_d_130_, lean_object* v_motive_131_, lean_object* v_t_132_, lean_object* v_h_133_, lean_object* v_qq_134_){
_start:
{
lean_object* v_res_135_; 
v_res_135_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_qq_elim(v_S_129_, v_d_130_, v_motive_131_, v_t_132_, v_h_133_, v_qq_134_);
lean_dec(v_d_130_);
lean_dec(v_S_129_);
return v_res_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_kk_elim___redArg(lean_object* v_t_136_, lean_object* v_kk_137_){
_start:
{
lean_object* v___x_138_; 
v___x_138_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_136_, v_kk_137_);
return v___x_138_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_kk_elim(lean_object* v_S_139_, lean_object* v_d_140_, lean_object* v_motive_141_, lean_object* v_t_142_, lean_object* v_h_143_, lean_object* v_kk_144_){
_start:
{
lean_object* v___x_145_; 
v___x_145_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_142_, v_kk_144_);
return v___x_145_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_kk_elim___boxed(lean_object* v_S_146_, lean_object* v_d_147_, lean_object* v_motive_148_, lean_object* v_t_149_, lean_object* v_h_150_, lean_object* v_kk_151_){
_start:
{
lean_object* v_res_152_; 
v_res_152_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_kk_elim(v_S_146_, v_d_147_, v_motive_148_, v_t_149_, v_h_150_, v_kk_151_);
lean_dec(v_d_147_);
lean_dec(v_S_146_);
return v_res_152_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_vv_elim___redArg(lean_object* v_t_153_, lean_object* v_vv_154_){
_start:
{
lean_object* v___x_155_; 
v___x_155_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_153_, v_vv_154_);
return v___x_155_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_vv_elim(lean_object* v_S_156_, lean_object* v_d_157_, lean_object* v_motive_158_, lean_object* v_t_159_, lean_object* v_h_160_, lean_object* v_vv_161_){
_start:
{
lean_object* v___x_162_; 
v___x_162_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_159_, v_vv_161_);
return v___x_162_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_vv_elim___boxed(lean_object* v_S_163_, lean_object* v_d_164_, lean_object* v_motive_165_, lean_object* v_t_166_, lean_object* v_h_167_, lean_object* v_vv_168_){
_start:
{
lean_object* v_res_169_; 
v_res_169_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_vv_elim(v_S_163_, v_d_164_, v_motive_165_, v_t_166_, v_h_167_, v_vv_168_);
lean_dec(v_d_164_);
lean_dec(v_S_163_);
return v_res_169_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_qk_elim___redArg(lean_object* v_t_170_, lean_object* v_qk_171_){
_start:
{
lean_object* v___x_172_; 
v___x_172_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_170_, v_qk_171_);
return v___x_172_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_qk_elim(lean_object* v_S_173_, lean_object* v_d_174_, lean_object* v_motive_175_, lean_object* v_t_176_, lean_object* v_h_177_, lean_object* v_qk_178_){
_start:
{
lean_object* v___x_179_; 
v___x_179_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_176_, v_qk_178_);
return v___x_179_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_qk_elim___boxed(lean_object* v_S_180_, lean_object* v_d_181_, lean_object* v_motive_182_, lean_object* v_t_183_, lean_object* v_h_184_, lean_object* v_qk_185_){
_start:
{
lean_object* v_res_186_; 
v_res_186_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_qk_elim(v_S_180_, v_d_181_, v_motive_182_, v_t_183_, v_h_184_, v_qk_185_);
lean_dec(v_d_181_);
lean_dec(v_S_180_);
return v_res_186_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rf0_elim___redArg(lean_object* v_t_187_, lean_object* v_rf0_188_){
_start:
{
lean_object* v___x_189_; 
v___x_189_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_187_, v_rf0_188_);
return v___x_189_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rf0_elim(lean_object* v_S_190_, lean_object* v_d_191_, lean_object* v_motive_192_, lean_object* v_t_193_, lean_object* v_h_194_, lean_object* v_rf0_195_){
_start:
{
lean_object* v___x_196_; 
v___x_196_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_193_, v_rf0_195_);
return v___x_196_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rf0_elim___boxed(lean_object* v_S_197_, lean_object* v_d_198_, lean_object* v_motive_199_, lean_object* v_t_200_, lean_object* v_h_201_, lean_object* v_rf0_202_){
_start:
{
lean_object* v_res_203_; 
v_res_203_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rf0_elim(v_S_197_, v_d_198_, v_motive_199_, v_t_200_, v_h_201_, v_rf0_202_);
lean_dec(v_d_198_);
lean_dec(v_S_197_);
return v_res_203_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b0v_elim___redArg(lean_object* v_t_204_, lean_object* v_b0v_205_){
_start:
{
lean_object* v___x_206_; 
v___x_206_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_204_, v_b0v_205_);
return v___x_206_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b0v_elim(lean_object* v_S_207_, lean_object* v_d_208_, lean_object* v_motive_209_, lean_object* v_t_210_, lean_object* v_h_211_, lean_object* v_b0v_212_){
_start:
{
lean_object* v___x_213_; 
v___x_213_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_210_, v_b0v_212_);
return v___x_213_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b0v_elim___boxed(lean_object* v_S_214_, lean_object* v_d_215_, lean_object* v_motive_216_, lean_object* v_t_217_, lean_object* v_h_218_, lean_object* v_b0v_219_){
_start:
{
lean_object* v_res_220_; 
v_res_220_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b0v_elim(v_S_214_, v_d_215_, v_motive_216_, v_t_217_, v_h_218_, v_b0v_219_);
lean_dec(v_d_215_);
lean_dec(v_S_214_);
return v_res_220_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rf1_elim___redArg(lean_object* v_t_221_, lean_object* v_rf1_222_){
_start:
{
lean_object* v___x_223_; 
v___x_223_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_221_, v_rf1_222_);
return v___x_223_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rf1_elim(lean_object* v_S_224_, lean_object* v_d_225_, lean_object* v_motive_226_, lean_object* v_t_227_, lean_object* v_h_228_, lean_object* v_rf1_229_){
_start:
{
lean_object* v___x_230_; 
v___x_230_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_227_, v_rf1_229_);
return v___x_230_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rf1_elim___boxed(lean_object* v_S_231_, lean_object* v_d_232_, lean_object* v_motive_233_, lean_object* v_t_234_, lean_object* v_h_235_, lean_object* v_rf1_236_){
_start:
{
lean_object* v_res_237_; 
v_res_237_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_rf1_elim(v_S_231_, v_d_232_, v_motive_233_, v_t_234_, v_h_235_, v_rf1_236_);
lean_dec(v_d_232_);
lean_dec(v_S_231_);
return v_res_237_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_f0f1_elim___redArg(lean_object* v_t_238_, lean_object* v_f0f1_239_){
_start:
{
lean_object* v___x_240_; 
v___x_240_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_238_, v_f0f1_239_);
return v___x_240_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_f0f1_elim(lean_object* v_S_241_, lean_object* v_d_242_, lean_object* v_motive_243_, lean_object* v_t_244_, lean_object* v_h_245_, lean_object* v_f0f1_246_){
_start:
{
lean_object* v___x_247_; 
v___x_247_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_244_, v_f0f1_246_);
return v___x_247_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_f0f1_elim___boxed(lean_object* v_S_248_, lean_object* v_d_249_, lean_object* v_motive_250_, lean_object* v_t_251_, lean_object* v_h_252_, lean_object* v_f0f1_253_){
_start:
{
lean_object* v_res_254_; 
v_res_254_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_f0f1_elim(v_S_248_, v_d_249_, v_motive_250_, v_t_251_, v_h_252_, v_f0f1_253_);
lean_dec(v_d_249_);
lean_dec(v_S_248_);
return v_res_254_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b1v_elim___redArg(lean_object* v_t_255_, lean_object* v_b1v_256_){
_start:
{
lean_object* v___x_257_; 
v___x_257_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_255_, v_b1v_256_);
return v___x_257_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b1v_elim(lean_object* v_S_258_, lean_object* v_d_259_, lean_object* v_motive_260_, lean_object* v_t_261_, lean_object* v_h_262_, lean_object* v_b1v_263_){
_start:
{
lean_object* v___x_264_; 
v___x_264_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_261_, v_b1v_263_);
return v___x_264_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b1v_elim___boxed(lean_object* v_S_265_, lean_object* v_d_266_, lean_object* v_motive_267_, lean_object* v_t_268_, lean_object* v_h_269_, lean_object* v_b1v_270_){
_start:
{
lean_object* v_res_271_; 
v_res_271_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b1v_elim(v_S_265_, v_d_266_, v_motive_267_, v_t_268_, v_h_269_, v_b1v_270_);
lean_dec(v_d_266_);
lean_dec(v_S_265_);
return v_res_271_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b1b0_elim___redArg(lean_object* v_t_272_, lean_object* v_b1b0_273_){
_start:
{
lean_object* v___x_274_; 
v___x_274_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_272_, v_b1b0_273_);
return v___x_274_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b1b0_elim(lean_object* v_S_275_, lean_object* v_d_276_, lean_object* v_motive_277_, lean_object* v_t_278_, lean_object* v_h_279_, lean_object* v_b1b0_280_){
_start:
{
lean_object* v___x_281_; 
v___x_281_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorElim___redArg(v_t_278_, v_b1b0_280_);
return v___x_281_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b1b0_elim___boxed(lean_object* v_S_282_, lean_object* v_d_283_, lean_object* v_motive_284_, lean_object* v_t_285_, lean_object* v_h_286_, lean_object* v_b1b0_287_){
_start:
{
lean_object* v_res_288_; 
v_res_288_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_b1b0_elim(v_S_282_, v_d_283_, v_motive_284_, v_t_285_, v_h_286_, v_b1b0_287_);
lean_dec(v_d_283_);
lean_dec(v_S_282_);
return v_res_288_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery_decEq___redArg(lean_object* v_x_289_, lean_object* v_x_290_){
_start:
{
lean_object* v___x_291_; lean_object* v___x_292_; uint8_t v___x_293_; 
v___x_291_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorIdx___redArg(v_x_289_);
v___x_292_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_GramQuery_ctorIdx___redArg(v_x_290_);
v___x_293_ = lean_nat_dec_eq(v___x_291_, v___x_292_);
lean_dec(v___x_292_);
lean_dec(v___x_291_);
if (v___x_293_ == 0)
{
return v___x_293_;
}
else
{
switch(lean_obj_tag(v_x_289_))
{
case 1:
{
return v___x_293_;
}
case 6:
{
lean_object* v_p_294_; lean_object* v_p_295_; uint8_t v___x_296_; 
v_p_294_ = lean_ctor_get(v_x_289_, 0);
v_p_295_ = lean_ctor_get(v_x_290_, 0);
v___x_296_ = lean_nat_dec_eq(v_p_294_, v_p_295_);
return v___x_296_;
}
case 8:
{
lean_object* v_p_297_; lean_object* v_p_298_; uint8_t v___x_299_; 
v_p_297_ = lean_ctor_get(v_x_289_, 0);
v_p_298_ = lean_ctor_get(v_x_290_, 0);
v___x_299_ = lean_nat_dec_eq(v_p_297_, v_p_298_);
return v___x_299_;
}
default: 
{
lean_object* v_c_300_; lean_object* v_c_x27_301_; lean_object* v_c_302_; lean_object* v_c_x27_303_; uint8_t v___x_304_; 
v_c_300_ = lean_ctor_get(v_x_289_, 0);
v_c_x27_301_ = lean_ctor_get(v_x_289_, 1);
v_c_302_ = lean_ctor_get(v_x_290_, 0);
v_c_x27_303_ = lean_ctor_get(v_x_290_, 1);
v___x_304_ = lean_nat_dec_eq(v_c_300_, v_c_302_);
if (v___x_304_ == 0)
{
return v___x_304_;
}
else
{
uint8_t v___x_305_; 
v___x_305_ = lean_nat_dec_eq(v_c_x27_301_, v_c_x27_303_);
return v___x_305_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery_decEq___redArg___boxed(lean_object* v_x_306_, lean_object* v_x_307_){
_start:
{
uint8_t v_res_308_; lean_object* v_r_309_; 
v_res_308_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery_decEq___redArg(v_x_306_, v_x_307_);
lean_dec(v_x_307_);
lean_dec(v_x_306_);
v_r_309_ = lean_box(v_res_308_);
return v_r_309_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery_decEq(lean_object* v_S_310_, lean_object* v_d_311_, lean_object* v_x_312_, lean_object* v_x_313_){
_start:
{
uint8_t v___x_314_; 
v___x_314_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery_decEq___redArg(v_x_312_, v_x_313_);
return v___x_314_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery_decEq___boxed(lean_object* v_S_315_, lean_object* v_d_316_, lean_object* v_x_317_, lean_object* v_x_318_){
_start:
{
uint8_t v_res_319_; lean_object* v_r_320_; 
v_res_319_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery_decEq(v_S_315_, v_d_316_, v_x_317_, v_x_318_);
lean_dec(v_x_318_);
lean_dec(v_x_317_);
lean_dec(v_d_316_);
lean_dec(v_S_315_);
v_r_320_ = lean_box(v_res_319_);
return v_r_320_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery___redArg(lean_object* v_x_321_, lean_object* v_x_322_){
_start:
{
uint8_t v___x_323_; 
v___x_323_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery_decEq___redArg(v_x_321_, v_x_322_);
return v___x_323_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery___redArg___boxed(lean_object* v_x_324_, lean_object* v_x_325_){
_start:
{
uint8_t v_res_326_; lean_object* v_r_327_; 
v_res_326_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery___redArg(v_x_324_, v_x_325_);
lean_dec(v_x_325_);
lean_dec(v_x_324_);
v_r_327_ = lean_box(v_res_326_);
return v_r_327_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery(lean_object* v_S_328_, lean_object* v_d_329_, lean_object* v_x_330_, lean_object* v_x_331_){
_start:
{
uint8_t v___x_332_; 
v___x_332_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery_decEq___redArg(v_x_330_, v_x_331_);
return v___x_332_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery___boxed(lean_object* v_S_333_, lean_object* v_d_334_, lean_object* v_x_335_, lean_object* v_x_336_){
_start:
{
uint8_t v_res_337_; lean_object* v_r_338_; 
v_res_337_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instDecidableEqGramQuery(v_S_333_, v_d_334_, v_x_335_, v_x_336_);
lean_dec(v_x_336_);
lean_dec(v_x_335_);
lean_dec(v_d_334_);
lean_dec(v_S_333_);
v_r_338_ = lean_box(v_res_337_);
return v_r_338_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5(void){
_start:
{
lean_object* v___x_348_; lean_object* v___x_349_; 
v___x_348_ = lean_unsigned_to_nat(2u);
v___x_349_ = lean_nat_to_int(v___x_348_);
return v___x_349_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6(void){
_start:
{
lean_object* v___x_350_; lean_object* v___x_351_; 
v___x_350_ = lean_unsigned_to_nat(1u);
v___x_351_ = lean_nat_to_int(v___x_350_);
return v___x_351_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg(lean_object* v_x_412_, lean_object* v_prec_413_){
_start:
{
lean_object* v___y_415_; 
switch(lean_obj_tag(v_x_412_))
{
case 0:
{
lean_object* v_c_421_; lean_object* v_c_x27_422_; lean_object* v___x_424_; uint8_t v_isShared_425_; uint8_t v_isSharedCheck_447_; 
v_c_421_ = lean_ctor_get(v_x_412_, 0);
v_c_x27_422_ = lean_ctor_get(v_x_412_, 1);
v_isSharedCheck_447_ = !lean_is_exclusive(v_x_412_);
if (v_isSharedCheck_447_ == 0)
{
v___x_424_ = v_x_412_;
v_isShared_425_ = v_isSharedCheck_447_;
goto v_resetjp_423_;
}
else
{
lean_inc(v_c_x27_422_);
lean_inc(v_c_421_);
lean_dec(v_x_412_);
v___x_424_ = lean_box(0);
v_isShared_425_ = v_isSharedCheck_447_;
goto v_resetjp_423_;
}
v_resetjp_423_:
{
lean_object* v___y_427_; lean_object* v___x_443_; uint8_t v___x_444_; 
v___x_443_ = lean_unsigned_to_nat(1024u);
v___x_444_ = lean_nat_dec_le(v___x_443_, v_prec_413_);
if (v___x_444_ == 0)
{
lean_object* v___x_445_; 
v___x_445_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5);
v___y_427_ = v___x_445_;
goto v___jp_426_;
}
else
{
lean_object* v___x_446_; 
v___x_446_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6);
v___y_427_ = v___x_446_;
goto v___jp_426_;
}
v___jp_426_:
{
lean_object* v___x_428_; lean_object* v___x_429_; lean_object* v___x_430_; lean_object* v___x_431_; lean_object* v___x_433_; 
v___x_428_ = lean_box(1);
v___x_429_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__4));
v___x_430_ = l_Nat_reprFast(v_c_421_);
v___x_431_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_431_, 0, v___x_430_);
if (v_isShared_425_ == 0)
{
lean_ctor_set_tag(v___x_424_, 5);
lean_ctor_set(v___x_424_, 1, v___x_431_);
lean_ctor_set(v___x_424_, 0, v___x_429_);
v___x_433_ = v___x_424_;
goto v_reusejp_432_;
}
else
{
lean_object* v_reuseFailAlloc_442_; 
v_reuseFailAlloc_442_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v_reuseFailAlloc_442_, 0, v___x_429_);
lean_ctor_set(v_reuseFailAlloc_442_, 1, v___x_431_);
v___x_433_ = v_reuseFailAlloc_442_;
goto v_reusejp_432_;
}
v_reusejp_432_:
{
lean_object* v___x_434_; lean_object* v___x_435_; lean_object* v___x_436_; lean_object* v___x_437_; lean_object* v___x_438_; uint8_t v___x_439_; lean_object* v___x_440_; lean_object* v___x_441_; 
v___x_434_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_434_, 0, v___x_433_);
lean_ctor_set(v___x_434_, 1, v___x_428_);
v___x_435_ = l_Nat_reprFast(v_c_x27_422_);
v___x_436_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_436_, 0, v___x_435_);
v___x_437_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_437_, 0, v___x_434_);
lean_ctor_set(v___x_437_, 1, v___x_436_);
lean_inc(v___y_427_);
v___x_438_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_438_, 0, v___y_427_);
lean_ctor_set(v___x_438_, 1, v___x_437_);
v___x_439_ = 0;
v___x_440_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_440_, 0, v___x_438_);
lean_ctor_set_uint8(v___x_440_, sizeof(void*)*1, v___x_439_);
v___x_441_ = l_Repr_addAppParen(v___x_440_, v_prec_413_);
return v___x_441_;
}
}
}
}
case 1:
{
lean_object* v___x_448_; uint8_t v___x_449_; 
v___x_448_ = lean_unsigned_to_nat(1024u);
v___x_449_ = lean_nat_dec_le(v___x_448_, v_prec_413_);
if (v___x_449_ == 0)
{
lean_object* v___x_450_; 
v___x_450_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5);
v___y_415_ = v___x_450_;
goto v___jp_414_;
}
else
{
lean_object* v___x_451_; 
v___x_451_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6);
v___y_415_ = v___x_451_;
goto v___jp_414_;
}
}
case 2:
{
lean_object* v_p_452_; lean_object* v_p_x27_453_; lean_object* v___x_455_; uint8_t v_isShared_456_; uint8_t v_isSharedCheck_478_; 
v_p_452_ = lean_ctor_get(v_x_412_, 0);
v_p_x27_453_ = lean_ctor_get(v_x_412_, 1);
v_isSharedCheck_478_ = !lean_is_exclusive(v_x_412_);
if (v_isSharedCheck_478_ == 0)
{
v___x_455_ = v_x_412_;
v_isShared_456_ = v_isSharedCheck_478_;
goto v_resetjp_454_;
}
else
{
lean_inc(v_p_x27_453_);
lean_inc(v_p_452_);
lean_dec(v_x_412_);
v___x_455_ = lean_box(0);
v_isShared_456_ = v_isSharedCheck_478_;
goto v_resetjp_454_;
}
v_resetjp_454_:
{
lean_object* v___y_458_; lean_object* v___x_474_; uint8_t v___x_475_; 
v___x_474_ = lean_unsigned_to_nat(1024u);
v___x_475_ = lean_nat_dec_le(v___x_474_, v_prec_413_);
if (v___x_475_ == 0)
{
lean_object* v___x_476_; 
v___x_476_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5);
v___y_458_ = v___x_476_;
goto v___jp_457_;
}
else
{
lean_object* v___x_477_; 
v___x_477_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6);
v___y_458_ = v___x_477_;
goto v___jp_457_;
}
v___jp_457_:
{
lean_object* v___x_459_; lean_object* v___x_460_; lean_object* v___x_461_; lean_object* v___x_462_; lean_object* v___x_464_; 
v___x_459_ = lean_box(1);
v___x_460_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__9));
v___x_461_ = l_Nat_reprFast(v_p_452_);
v___x_462_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_462_, 0, v___x_461_);
if (v_isShared_456_ == 0)
{
lean_ctor_set_tag(v___x_455_, 5);
lean_ctor_set(v___x_455_, 1, v___x_462_);
lean_ctor_set(v___x_455_, 0, v___x_460_);
v___x_464_ = v___x_455_;
goto v_reusejp_463_;
}
else
{
lean_object* v_reuseFailAlloc_473_; 
v_reuseFailAlloc_473_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v_reuseFailAlloc_473_, 0, v___x_460_);
lean_ctor_set(v_reuseFailAlloc_473_, 1, v___x_462_);
v___x_464_ = v_reuseFailAlloc_473_;
goto v_reusejp_463_;
}
v_reusejp_463_:
{
lean_object* v___x_465_; lean_object* v___x_466_; lean_object* v___x_467_; lean_object* v___x_468_; lean_object* v___x_469_; uint8_t v___x_470_; lean_object* v___x_471_; lean_object* v___x_472_; 
v___x_465_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_465_, 0, v___x_464_);
lean_ctor_set(v___x_465_, 1, v___x_459_);
v___x_466_ = l_Nat_reprFast(v_p_x27_453_);
v___x_467_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_467_, 0, v___x_466_);
v___x_468_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_468_, 0, v___x_465_);
lean_ctor_set(v___x_468_, 1, v___x_467_);
lean_inc(v___y_458_);
v___x_469_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_469_, 0, v___y_458_);
lean_ctor_set(v___x_469_, 1, v___x_468_);
v___x_470_ = 0;
v___x_471_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_471_, 0, v___x_469_);
lean_ctor_set_uint8(v___x_471_, sizeof(void*)*1, v___x_470_);
v___x_472_ = l_Repr_addAppParen(v___x_471_, v_prec_413_);
return v___x_472_;
}
}
}
}
case 3:
{
lean_object* v_p_479_; lean_object* v_p_x27_480_; lean_object* v___x_482_; uint8_t v_isShared_483_; uint8_t v_isSharedCheck_505_; 
v_p_479_ = lean_ctor_get(v_x_412_, 0);
v_p_x27_480_ = lean_ctor_get(v_x_412_, 1);
v_isSharedCheck_505_ = !lean_is_exclusive(v_x_412_);
if (v_isSharedCheck_505_ == 0)
{
v___x_482_ = v_x_412_;
v_isShared_483_ = v_isSharedCheck_505_;
goto v_resetjp_481_;
}
else
{
lean_inc(v_p_x27_480_);
lean_inc(v_p_479_);
lean_dec(v_x_412_);
v___x_482_ = lean_box(0);
v_isShared_483_ = v_isSharedCheck_505_;
goto v_resetjp_481_;
}
v_resetjp_481_:
{
lean_object* v___y_485_; lean_object* v___x_501_; uint8_t v___x_502_; 
v___x_501_ = lean_unsigned_to_nat(1024u);
v___x_502_ = lean_nat_dec_le(v___x_501_, v_prec_413_);
if (v___x_502_ == 0)
{
lean_object* v___x_503_; 
v___x_503_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5);
v___y_485_ = v___x_503_;
goto v___jp_484_;
}
else
{
lean_object* v___x_504_; 
v___x_504_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6);
v___y_485_ = v___x_504_;
goto v___jp_484_;
}
v___jp_484_:
{
lean_object* v___x_486_; lean_object* v___x_487_; lean_object* v___x_488_; lean_object* v___x_489_; lean_object* v___x_491_; 
v___x_486_ = lean_box(1);
v___x_487_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__12));
v___x_488_ = l_Nat_reprFast(v_p_479_);
v___x_489_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_489_, 0, v___x_488_);
if (v_isShared_483_ == 0)
{
lean_ctor_set_tag(v___x_482_, 5);
lean_ctor_set(v___x_482_, 1, v___x_489_);
lean_ctor_set(v___x_482_, 0, v___x_487_);
v___x_491_ = v___x_482_;
goto v_reusejp_490_;
}
else
{
lean_object* v_reuseFailAlloc_500_; 
v_reuseFailAlloc_500_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v_reuseFailAlloc_500_, 0, v___x_487_);
lean_ctor_set(v_reuseFailAlloc_500_, 1, v___x_489_);
v___x_491_ = v_reuseFailAlloc_500_;
goto v_reusejp_490_;
}
v_reusejp_490_:
{
lean_object* v___x_492_; lean_object* v___x_493_; lean_object* v___x_494_; lean_object* v___x_495_; lean_object* v___x_496_; uint8_t v___x_497_; lean_object* v___x_498_; lean_object* v___x_499_; 
v___x_492_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_492_, 0, v___x_491_);
lean_ctor_set(v___x_492_, 1, v___x_486_);
v___x_493_ = l_Nat_reprFast(v_p_x27_480_);
v___x_494_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_494_, 0, v___x_493_);
v___x_495_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_495_, 0, v___x_492_);
lean_ctor_set(v___x_495_, 1, v___x_494_);
lean_inc(v___y_485_);
v___x_496_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_496_, 0, v___y_485_);
lean_ctor_set(v___x_496_, 1, v___x_495_);
v___x_497_ = 0;
v___x_498_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_498_, 0, v___x_496_);
lean_ctor_set_uint8(v___x_498_, sizeof(void*)*1, v___x_497_);
v___x_499_ = l_Repr_addAppParen(v___x_498_, v_prec_413_);
return v___x_499_;
}
}
}
}
case 4:
{
lean_object* v_p_506_; lean_object* v_p_x27_507_; lean_object* v___x_509_; uint8_t v_isShared_510_; uint8_t v_isSharedCheck_532_; 
v_p_506_ = lean_ctor_get(v_x_412_, 0);
v_p_x27_507_ = lean_ctor_get(v_x_412_, 1);
v_isSharedCheck_532_ = !lean_is_exclusive(v_x_412_);
if (v_isSharedCheck_532_ == 0)
{
v___x_509_ = v_x_412_;
v_isShared_510_ = v_isSharedCheck_532_;
goto v_resetjp_508_;
}
else
{
lean_inc(v_p_x27_507_);
lean_inc(v_p_506_);
lean_dec(v_x_412_);
v___x_509_ = lean_box(0);
v_isShared_510_ = v_isSharedCheck_532_;
goto v_resetjp_508_;
}
v_resetjp_508_:
{
lean_object* v___y_512_; lean_object* v___x_528_; uint8_t v___x_529_; 
v___x_528_ = lean_unsigned_to_nat(1024u);
v___x_529_ = lean_nat_dec_le(v___x_528_, v_prec_413_);
if (v___x_529_ == 0)
{
lean_object* v___x_530_; 
v___x_530_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5);
v___y_512_ = v___x_530_;
goto v___jp_511_;
}
else
{
lean_object* v___x_531_; 
v___x_531_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6);
v___y_512_ = v___x_531_;
goto v___jp_511_;
}
v___jp_511_:
{
lean_object* v___x_513_; lean_object* v___x_514_; lean_object* v___x_515_; lean_object* v___x_516_; lean_object* v___x_518_; 
v___x_513_ = lean_box(1);
v___x_514_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__15));
v___x_515_ = l_Nat_reprFast(v_p_506_);
v___x_516_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_516_, 0, v___x_515_);
if (v_isShared_510_ == 0)
{
lean_ctor_set_tag(v___x_509_, 5);
lean_ctor_set(v___x_509_, 1, v___x_516_);
lean_ctor_set(v___x_509_, 0, v___x_514_);
v___x_518_ = v___x_509_;
goto v_reusejp_517_;
}
else
{
lean_object* v_reuseFailAlloc_527_; 
v_reuseFailAlloc_527_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v_reuseFailAlloc_527_, 0, v___x_514_);
lean_ctor_set(v_reuseFailAlloc_527_, 1, v___x_516_);
v___x_518_ = v_reuseFailAlloc_527_;
goto v_reusejp_517_;
}
v_reusejp_517_:
{
lean_object* v___x_519_; lean_object* v___x_520_; lean_object* v___x_521_; lean_object* v___x_522_; lean_object* v___x_523_; uint8_t v___x_524_; lean_object* v___x_525_; lean_object* v___x_526_; 
v___x_519_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_519_, 0, v___x_518_);
lean_ctor_set(v___x_519_, 1, v___x_513_);
v___x_520_ = l_Nat_reprFast(v_p_x27_507_);
v___x_521_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_521_, 0, v___x_520_);
v___x_522_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_522_, 0, v___x_519_);
lean_ctor_set(v___x_522_, 1, v___x_521_);
lean_inc(v___y_512_);
v___x_523_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_523_, 0, v___y_512_);
lean_ctor_set(v___x_523_, 1, v___x_522_);
v___x_524_ = 0;
v___x_525_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_525_, 0, v___x_523_);
lean_ctor_set_uint8(v___x_525_, sizeof(void*)*1, v___x_524_);
v___x_526_ = l_Repr_addAppParen(v___x_525_, v_prec_413_);
return v___x_526_;
}
}
}
}
case 5:
{
lean_object* v_p_533_; lean_object* v_q_534_; lean_object* v___x_536_; uint8_t v_isShared_537_; uint8_t v_isSharedCheck_559_; 
v_p_533_ = lean_ctor_get(v_x_412_, 0);
v_q_534_ = lean_ctor_get(v_x_412_, 1);
v_isSharedCheck_559_ = !lean_is_exclusive(v_x_412_);
if (v_isSharedCheck_559_ == 0)
{
v___x_536_ = v_x_412_;
v_isShared_537_ = v_isSharedCheck_559_;
goto v_resetjp_535_;
}
else
{
lean_inc(v_q_534_);
lean_inc(v_p_533_);
lean_dec(v_x_412_);
v___x_536_ = lean_box(0);
v_isShared_537_ = v_isSharedCheck_559_;
goto v_resetjp_535_;
}
v_resetjp_535_:
{
lean_object* v___y_539_; lean_object* v___x_555_; uint8_t v___x_556_; 
v___x_555_ = lean_unsigned_to_nat(1024u);
v___x_556_ = lean_nat_dec_le(v___x_555_, v_prec_413_);
if (v___x_556_ == 0)
{
lean_object* v___x_557_; 
v___x_557_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5);
v___y_539_ = v___x_557_;
goto v___jp_538_;
}
else
{
lean_object* v___x_558_; 
v___x_558_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6);
v___y_539_ = v___x_558_;
goto v___jp_538_;
}
v___jp_538_:
{
lean_object* v___x_540_; lean_object* v___x_541_; lean_object* v___x_542_; lean_object* v___x_543_; lean_object* v___x_545_; 
v___x_540_ = lean_box(1);
v___x_541_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__18));
v___x_542_ = l_Nat_reprFast(v_p_533_);
v___x_543_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_543_, 0, v___x_542_);
if (v_isShared_537_ == 0)
{
lean_ctor_set(v___x_536_, 1, v___x_543_);
lean_ctor_set(v___x_536_, 0, v___x_541_);
v___x_545_ = v___x_536_;
goto v_reusejp_544_;
}
else
{
lean_object* v_reuseFailAlloc_554_; 
v_reuseFailAlloc_554_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v_reuseFailAlloc_554_, 0, v___x_541_);
lean_ctor_set(v_reuseFailAlloc_554_, 1, v___x_543_);
v___x_545_ = v_reuseFailAlloc_554_;
goto v_reusejp_544_;
}
v_reusejp_544_:
{
lean_object* v___x_546_; lean_object* v___x_547_; lean_object* v___x_548_; lean_object* v___x_549_; lean_object* v___x_550_; uint8_t v___x_551_; lean_object* v___x_552_; lean_object* v___x_553_; 
v___x_546_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_546_, 0, v___x_545_);
lean_ctor_set(v___x_546_, 1, v___x_540_);
v___x_547_ = l_Nat_reprFast(v_q_534_);
v___x_548_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_548_, 0, v___x_547_);
v___x_549_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_549_, 0, v___x_546_);
lean_ctor_set(v___x_549_, 1, v___x_548_);
lean_inc(v___y_539_);
v___x_550_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_550_, 0, v___y_539_);
lean_ctor_set(v___x_550_, 1, v___x_549_);
v___x_551_ = 0;
v___x_552_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_552_, 0, v___x_550_);
lean_ctor_set_uint8(v___x_552_, sizeof(void*)*1, v___x_551_);
v___x_553_ = l_Repr_addAppParen(v___x_552_, v_prec_413_);
return v___x_553_;
}
}
}
}
case 6:
{
lean_object* v_p_560_; lean_object* v___x_562_; uint8_t v_isShared_563_; uint8_t v_isSharedCheck_580_; 
v_p_560_ = lean_ctor_get(v_x_412_, 0);
v_isSharedCheck_580_ = !lean_is_exclusive(v_x_412_);
if (v_isSharedCheck_580_ == 0)
{
v___x_562_ = v_x_412_;
v_isShared_563_ = v_isSharedCheck_580_;
goto v_resetjp_561_;
}
else
{
lean_inc(v_p_560_);
lean_dec(v_x_412_);
v___x_562_ = lean_box(0);
v_isShared_563_ = v_isSharedCheck_580_;
goto v_resetjp_561_;
}
v_resetjp_561_:
{
lean_object* v___y_565_; lean_object* v___x_576_; uint8_t v___x_577_; 
v___x_576_ = lean_unsigned_to_nat(1024u);
v___x_577_ = lean_nat_dec_le(v___x_576_, v_prec_413_);
if (v___x_577_ == 0)
{
lean_object* v___x_578_; 
v___x_578_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5);
v___y_565_ = v___x_578_;
goto v___jp_564_;
}
else
{
lean_object* v___x_579_; 
v___x_579_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6);
v___y_565_ = v___x_579_;
goto v___jp_564_;
}
v___jp_564_:
{
lean_object* v___x_566_; lean_object* v___x_567_; lean_object* v___x_569_; 
v___x_566_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__21));
v___x_567_ = l_Nat_reprFast(v_p_560_);
if (v_isShared_563_ == 0)
{
lean_ctor_set_tag(v___x_562_, 3);
lean_ctor_set(v___x_562_, 0, v___x_567_);
v___x_569_ = v___x_562_;
goto v_reusejp_568_;
}
else
{
lean_object* v_reuseFailAlloc_575_; 
v_reuseFailAlloc_575_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v_reuseFailAlloc_575_, 0, v___x_567_);
v___x_569_ = v_reuseFailAlloc_575_;
goto v_reusejp_568_;
}
v_reusejp_568_:
{
lean_object* v___x_570_; lean_object* v___x_571_; uint8_t v___x_572_; lean_object* v___x_573_; lean_object* v___x_574_; 
v___x_570_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_570_, 0, v___x_566_);
lean_ctor_set(v___x_570_, 1, v___x_569_);
lean_inc(v___y_565_);
v___x_571_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_571_, 0, v___y_565_);
lean_ctor_set(v___x_571_, 1, v___x_570_);
v___x_572_ = 0;
v___x_573_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_573_, 0, v___x_571_);
lean_ctor_set_uint8(v___x_573_, sizeof(void*)*1, v___x_572_);
v___x_574_ = l_Repr_addAppParen(v___x_573_, v_prec_413_);
return v___x_574_;
}
}
}
}
case 7:
{
lean_object* v_p_581_; lean_object* v_q_582_; lean_object* v___x_584_; uint8_t v_isShared_585_; uint8_t v_isSharedCheck_607_; 
v_p_581_ = lean_ctor_get(v_x_412_, 0);
v_q_582_ = lean_ctor_get(v_x_412_, 1);
v_isSharedCheck_607_ = !lean_is_exclusive(v_x_412_);
if (v_isSharedCheck_607_ == 0)
{
v___x_584_ = v_x_412_;
v_isShared_585_ = v_isSharedCheck_607_;
goto v_resetjp_583_;
}
else
{
lean_inc(v_q_582_);
lean_inc(v_p_581_);
lean_dec(v_x_412_);
v___x_584_ = lean_box(0);
v_isShared_585_ = v_isSharedCheck_607_;
goto v_resetjp_583_;
}
v_resetjp_583_:
{
lean_object* v___y_587_; lean_object* v___x_603_; uint8_t v___x_604_; 
v___x_603_ = lean_unsigned_to_nat(1024u);
v___x_604_ = lean_nat_dec_le(v___x_603_, v_prec_413_);
if (v___x_604_ == 0)
{
lean_object* v___x_605_; 
v___x_605_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5);
v___y_587_ = v___x_605_;
goto v___jp_586_;
}
else
{
lean_object* v___x_606_; 
v___x_606_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6);
v___y_587_ = v___x_606_;
goto v___jp_586_;
}
v___jp_586_:
{
lean_object* v___x_588_; lean_object* v___x_589_; lean_object* v___x_590_; lean_object* v___x_591_; lean_object* v___x_593_; 
v___x_588_ = lean_box(1);
v___x_589_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__24));
v___x_590_ = l_Nat_reprFast(v_p_581_);
v___x_591_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_591_, 0, v___x_590_);
if (v_isShared_585_ == 0)
{
lean_ctor_set_tag(v___x_584_, 5);
lean_ctor_set(v___x_584_, 1, v___x_591_);
lean_ctor_set(v___x_584_, 0, v___x_589_);
v___x_593_ = v___x_584_;
goto v_reusejp_592_;
}
else
{
lean_object* v_reuseFailAlloc_602_; 
v_reuseFailAlloc_602_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v_reuseFailAlloc_602_, 0, v___x_589_);
lean_ctor_set(v_reuseFailAlloc_602_, 1, v___x_591_);
v___x_593_ = v_reuseFailAlloc_602_;
goto v_reusejp_592_;
}
v_reusejp_592_:
{
lean_object* v___x_594_; lean_object* v___x_595_; lean_object* v___x_596_; lean_object* v___x_597_; lean_object* v___x_598_; uint8_t v___x_599_; lean_object* v___x_600_; lean_object* v___x_601_; 
v___x_594_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_594_, 0, v___x_593_);
lean_ctor_set(v___x_594_, 1, v___x_588_);
v___x_595_ = l_Nat_reprFast(v_q_582_);
v___x_596_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_596_, 0, v___x_595_);
v___x_597_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_597_, 0, v___x_594_);
lean_ctor_set(v___x_597_, 1, v___x_596_);
lean_inc(v___y_587_);
v___x_598_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_598_, 0, v___y_587_);
lean_ctor_set(v___x_598_, 1, v___x_597_);
v___x_599_ = 0;
v___x_600_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_600_, 0, v___x_598_);
lean_ctor_set_uint8(v___x_600_, sizeof(void*)*1, v___x_599_);
v___x_601_ = l_Repr_addAppParen(v___x_600_, v_prec_413_);
return v___x_601_;
}
}
}
}
case 8:
{
lean_object* v_p_608_; lean_object* v___x_610_; uint8_t v_isShared_611_; uint8_t v_isSharedCheck_628_; 
v_p_608_ = lean_ctor_get(v_x_412_, 0);
v_isSharedCheck_628_ = !lean_is_exclusive(v_x_412_);
if (v_isSharedCheck_628_ == 0)
{
v___x_610_ = v_x_412_;
v_isShared_611_ = v_isSharedCheck_628_;
goto v_resetjp_609_;
}
else
{
lean_inc(v_p_608_);
lean_dec(v_x_412_);
v___x_610_ = lean_box(0);
v_isShared_611_ = v_isSharedCheck_628_;
goto v_resetjp_609_;
}
v_resetjp_609_:
{
lean_object* v___y_613_; lean_object* v___x_624_; uint8_t v___x_625_; 
v___x_624_ = lean_unsigned_to_nat(1024u);
v___x_625_ = lean_nat_dec_le(v___x_624_, v_prec_413_);
if (v___x_625_ == 0)
{
lean_object* v___x_626_; 
v___x_626_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5);
v___y_613_ = v___x_626_;
goto v___jp_612_;
}
else
{
lean_object* v___x_627_; 
v___x_627_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6);
v___y_613_ = v___x_627_;
goto v___jp_612_;
}
v___jp_612_:
{
lean_object* v___x_614_; lean_object* v___x_615_; lean_object* v___x_617_; 
v___x_614_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__27));
v___x_615_ = l_Nat_reprFast(v_p_608_);
if (v_isShared_611_ == 0)
{
lean_ctor_set_tag(v___x_610_, 3);
lean_ctor_set(v___x_610_, 0, v___x_615_);
v___x_617_ = v___x_610_;
goto v_reusejp_616_;
}
else
{
lean_object* v_reuseFailAlloc_623_; 
v_reuseFailAlloc_623_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v_reuseFailAlloc_623_, 0, v___x_615_);
v___x_617_ = v_reuseFailAlloc_623_;
goto v_reusejp_616_;
}
v_reusejp_616_:
{
lean_object* v___x_618_; lean_object* v___x_619_; uint8_t v___x_620_; lean_object* v___x_621_; lean_object* v___x_622_; 
v___x_618_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_618_, 0, v___x_614_);
lean_ctor_set(v___x_618_, 1, v___x_617_);
lean_inc(v___y_613_);
v___x_619_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_619_, 0, v___y_613_);
lean_ctor_set(v___x_619_, 1, v___x_618_);
v___x_620_ = 0;
v___x_621_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_621_, 0, v___x_619_);
lean_ctor_set_uint8(v___x_621_, sizeof(void*)*1, v___x_620_);
v___x_622_ = l_Repr_addAppParen(v___x_621_, v_prec_413_);
return v___x_622_;
}
}
}
}
case 9:
{
lean_object* v_p_x27_629_; lean_object* v_p_630_; lean_object* v___x_632_; uint8_t v_isShared_633_; uint8_t v_isSharedCheck_655_; 
v_p_x27_629_ = lean_ctor_get(v_x_412_, 0);
v_p_630_ = lean_ctor_get(v_x_412_, 1);
v_isSharedCheck_655_ = !lean_is_exclusive(v_x_412_);
if (v_isSharedCheck_655_ == 0)
{
v___x_632_ = v_x_412_;
v_isShared_633_ = v_isSharedCheck_655_;
goto v_resetjp_631_;
}
else
{
lean_inc(v_p_630_);
lean_inc(v_p_x27_629_);
lean_dec(v_x_412_);
v___x_632_ = lean_box(0);
v_isShared_633_ = v_isSharedCheck_655_;
goto v_resetjp_631_;
}
v_resetjp_631_:
{
lean_object* v___y_635_; lean_object* v___x_651_; uint8_t v___x_652_; 
v___x_651_ = lean_unsigned_to_nat(1024u);
v___x_652_ = lean_nat_dec_le(v___x_651_, v_prec_413_);
if (v___x_652_ == 0)
{
lean_object* v___x_653_; 
v___x_653_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5);
v___y_635_ = v___x_653_;
goto v___jp_634_;
}
else
{
lean_object* v___x_654_; 
v___x_654_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6);
v___y_635_ = v___x_654_;
goto v___jp_634_;
}
v___jp_634_:
{
lean_object* v___x_636_; lean_object* v___x_637_; lean_object* v___x_638_; lean_object* v___x_639_; lean_object* v___x_641_; 
v___x_636_ = lean_box(1);
v___x_637_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__30));
v___x_638_ = l_Nat_reprFast(v_p_x27_629_);
v___x_639_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_639_, 0, v___x_638_);
if (v_isShared_633_ == 0)
{
lean_ctor_set_tag(v___x_632_, 5);
lean_ctor_set(v___x_632_, 1, v___x_639_);
lean_ctor_set(v___x_632_, 0, v___x_637_);
v___x_641_ = v___x_632_;
goto v_reusejp_640_;
}
else
{
lean_object* v_reuseFailAlloc_650_; 
v_reuseFailAlloc_650_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v_reuseFailAlloc_650_, 0, v___x_637_);
lean_ctor_set(v_reuseFailAlloc_650_, 1, v___x_639_);
v___x_641_ = v_reuseFailAlloc_650_;
goto v_reusejp_640_;
}
v_reusejp_640_:
{
lean_object* v___x_642_; lean_object* v___x_643_; lean_object* v___x_644_; lean_object* v___x_645_; lean_object* v___x_646_; uint8_t v___x_647_; lean_object* v___x_648_; lean_object* v___x_649_; 
v___x_642_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_642_, 0, v___x_641_);
lean_ctor_set(v___x_642_, 1, v___x_636_);
v___x_643_ = l_Nat_reprFast(v_p_630_);
v___x_644_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_644_, 0, v___x_643_);
v___x_645_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_645_, 0, v___x_642_);
lean_ctor_set(v___x_645_, 1, v___x_644_);
lean_inc(v___y_635_);
v___x_646_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_646_, 0, v___y_635_);
lean_ctor_set(v___x_646_, 1, v___x_645_);
v___x_647_ = 0;
v___x_648_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_648_, 0, v___x_646_);
lean_ctor_set_uint8(v___x_648_, sizeof(void*)*1, v___x_647_);
v___x_649_ = l_Repr_addAppParen(v___x_648_, v_prec_413_);
return v___x_649_;
}
}
}
}
case 10:
{
lean_object* v_p_656_; lean_object* v_q_657_; lean_object* v___x_659_; uint8_t v_isShared_660_; uint8_t v_isSharedCheck_682_; 
v_p_656_ = lean_ctor_get(v_x_412_, 0);
v_q_657_ = lean_ctor_get(v_x_412_, 1);
v_isSharedCheck_682_ = !lean_is_exclusive(v_x_412_);
if (v_isSharedCheck_682_ == 0)
{
v___x_659_ = v_x_412_;
v_isShared_660_ = v_isSharedCheck_682_;
goto v_resetjp_658_;
}
else
{
lean_inc(v_q_657_);
lean_inc(v_p_656_);
lean_dec(v_x_412_);
v___x_659_ = lean_box(0);
v_isShared_660_ = v_isSharedCheck_682_;
goto v_resetjp_658_;
}
v_resetjp_658_:
{
lean_object* v___y_662_; lean_object* v___x_678_; uint8_t v___x_679_; 
v___x_678_ = lean_unsigned_to_nat(1024u);
v___x_679_ = lean_nat_dec_le(v___x_678_, v_prec_413_);
if (v___x_679_ == 0)
{
lean_object* v___x_680_; 
v___x_680_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5);
v___y_662_ = v___x_680_;
goto v___jp_661_;
}
else
{
lean_object* v___x_681_; 
v___x_681_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6);
v___y_662_ = v___x_681_;
goto v___jp_661_;
}
v___jp_661_:
{
lean_object* v___x_663_; lean_object* v___x_664_; lean_object* v___x_665_; lean_object* v___x_666_; lean_object* v___x_668_; 
v___x_663_ = lean_box(1);
v___x_664_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__33));
v___x_665_ = l_Nat_reprFast(v_p_656_);
v___x_666_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_666_, 0, v___x_665_);
if (v_isShared_660_ == 0)
{
lean_ctor_set_tag(v___x_659_, 5);
lean_ctor_set(v___x_659_, 1, v___x_666_);
lean_ctor_set(v___x_659_, 0, v___x_664_);
v___x_668_ = v___x_659_;
goto v_reusejp_667_;
}
else
{
lean_object* v_reuseFailAlloc_677_; 
v_reuseFailAlloc_677_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v_reuseFailAlloc_677_, 0, v___x_664_);
lean_ctor_set(v_reuseFailAlloc_677_, 1, v___x_666_);
v___x_668_ = v_reuseFailAlloc_677_;
goto v_reusejp_667_;
}
v_reusejp_667_:
{
lean_object* v___x_669_; lean_object* v___x_670_; lean_object* v___x_671_; lean_object* v___x_672_; lean_object* v___x_673_; uint8_t v___x_674_; lean_object* v___x_675_; lean_object* v___x_676_; 
v___x_669_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_669_, 0, v___x_668_);
lean_ctor_set(v___x_669_, 1, v___x_663_);
v___x_670_ = l_Nat_reprFast(v_q_657_);
v___x_671_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_671_, 0, v___x_670_);
v___x_672_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_672_, 0, v___x_669_);
lean_ctor_set(v___x_672_, 1, v___x_671_);
lean_inc(v___y_662_);
v___x_673_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_673_, 0, v___y_662_);
lean_ctor_set(v___x_673_, 1, v___x_672_);
v___x_674_ = 0;
v___x_675_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_675_, 0, v___x_673_);
lean_ctor_set_uint8(v___x_675_, sizeof(void*)*1, v___x_674_);
v___x_676_ = l_Repr_addAppParen(v___x_675_, v_prec_413_);
return v___x_676_;
}
}
}
}
default: 
{
lean_object* v_p_683_; lean_object* v_p_x27_684_; lean_object* v___x_686_; uint8_t v_isShared_687_; uint8_t v_isSharedCheck_709_; 
v_p_683_ = lean_ctor_get(v_x_412_, 0);
v_p_x27_684_ = lean_ctor_get(v_x_412_, 1);
v_isSharedCheck_709_ = !lean_is_exclusive(v_x_412_);
if (v_isSharedCheck_709_ == 0)
{
v___x_686_ = v_x_412_;
v_isShared_687_ = v_isSharedCheck_709_;
goto v_resetjp_685_;
}
else
{
lean_inc(v_p_x27_684_);
lean_inc(v_p_683_);
lean_dec(v_x_412_);
v___x_686_ = lean_box(0);
v_isShared_687_ = v_isSharedCheck_709_;
goto v_resetjp_685_;
}
v_resetjp_685_:
{
lean_object* v___y_689_; lean_object* v___x_705_; uint8_t v___x_706_; 
v___x_705_ = lean_unsigned_to_nat(1024u);
v___x_706_ = lean_nat_dec_le(v___x_705_, v_prec_413_);
if (v___x_706_ == 0)
{
lean_object* v___x_707_; 
v___x_707_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__5);
v___y_689_ = v___x_707_;
goto v___jp_688_;
}
else
{
lean_object* v___x_708_; 
v___x_708_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__6);
v___y_689_ = v___x_708_;
goto v___jp_688_;
}
v___jp_688_:
{
lean_object* v___x_690_; lean_object* v___x_691_; lean_object* v___x_692_; lean_object* v___x_693_; lean_object* v___x_695_; 
v___x_690_ = lean_box(1);
v___x_691_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__36));
v___x_692_ = l_Nat_reprFast(v_p_683_);
v___x_693_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_693_, 0, v___x_692_);
if (v_isShared_687_ == 0)
{
lean_ctor_set_tag(v___x_686_, 5);
lean_ctor_set(v___x_686_, 1, v___x_693_);
lean_ctor_set(v___x_686_, 0, v___x_691_);
v___x_695_ = v___x_686_;
goto v_reusejp_694_;
}
else
{
lean_object* v_reuseFailAlloc_704_; 
v_reuseFailAlloc_704_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v_reuseFailAlloc_704_, 0, v___x_691_);
lean_ctor_set(v_reuseFailAlloc_704_, 1, v___x_693_);
v___x_695_ = v_reuseFailAlloc_704_;
goto v_reusejp_694_;
}
v_reusejp_694_:
{
lean_object* v___x_696_; lean_object* v___x_697_; lean_object* v___x_698_; lean_object* v___x_699_; lean_object* v___x_700_; uint8_t v___x_701_; lean_object* v___x_702_; lean_object* v___x_703_; 
v___x_696_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_696_, 0, v___x_695_);
lean_ctor_set(v___x_696_, 1, v___x_690_);
v___x_697_ = l_Nat_reprFast(v_p_x27_684_);
v___x_698_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_698_, 0, v___x_697_);
v___x_699_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_699_, 0, v___x_696_);
lean_ctor_set(v___x_699_, 1, v___x_698_);
lean_inc(v___y_689_);
v___x_700_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_700_, 0, v___y_689_);
lean_ctor_set(v___x_700_, 1, v___x_699_);
v___x_701_ = 0;
v___x_702_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_702_, 0, v___x_700_);
lean_ctor_set_uint8(v___x_702_, sizeof(void*)*1, v___x_701_);
v___x_703_ = l_Repr_addAppParen(v___x_702_, v_prec_413_);
return v___x_703_;
}
}
}
}
}
v___jp_414_:
{
lean_object* v___x_416_; lean_object* v___x_417_; uint8_t v___x_418_; lean_object* v___x_419_; lean_object* v___x_420_; 
v___x_416_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___closed__1));
lean_inc(v___y_415_);
v___x_417_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_417_, 0, v___y_415_);
lean_ctor_set(v___x_417_, 1, v___x_416_);
v___x_418_ = 0;
v___x_419_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_419_, 0, v___x_417_);
lean_ctor_set_uint8(v___x_419_, sizeof(void*)*1, v___x_418_);
v___x_420_ = l_Repr_addAppParen(v___x_419_, v_prec_413_);
return v___x_420_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg___boxed(lean_object* v_x_710_, lean_object* v_prec_711_){
_start:
{
lean_object* v_res_712_; 
v_res_712_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg(v_x_710_, v_prec_711_);
lean_dec(v_prec_711_);
return v_res_712_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr(lean_object* v_S_713_, lean_object* v_d_714_, lean_object* v_x_715_, lean_object* v_prec_716_){
_start:
{
lean_object* v___x_717_; 
v___x_717_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___redArg(v_x_715_, v_prec_716_);
return v___x_717_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___boxed(lean_object* v_S_718_, lean_object* v_d_719_, lean_object* v_x_720_, lean_object* v_prec_721_){
_start:
{
lean_object* v_res_722_; 
v_res_722_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr(v_S_718_, v_d_719_, v_x_720_, v_prec_721_);
lean_dec(v_prec_721_);
lean_dec(v_d_719_);
lean_dec(v_S_718_);
return v_res_722_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery(lean_object* v_S_723_, lean_object* v_d_724_){
_start:
{
lean_object* v___x_725_; 
v___x_725_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_instReprGramQuery_repr___boxed), 4, 2);
lean_closure_set(v___x_725_, 0, v_S_723_);
lean_closure_set(v___x_725_, 1, v_d_724_);
return v___x_725_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__1(void){
_start:
{
lean_object* v___x_728_; lean_object* v___x_729_; lean_object* v___x_730_; 
v___x_728_ = lean_unsigned_to_nat(3u);
v___x_729_ = lean_unsigned_to_nat(0u);
v___x_730_ = lean_nat_mod(v___x_729_, v___x_728_);
return v___x_730_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__2(void){
_start:
{
lean_object* v___x_731_; lean_object* v___x_732_; lean_object* v___x_733_; 
v___x_731_ = lean_unsigned_to_nat(3u);
v___x_732_ = lean_unsigned_to_nat(1u);
v___x_733_ = lean_nat_mod(v___x_732_, v___x_731_);
return v___x_733_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg(lean_object* v_x_734_){
_start:
{
switch(lean_obj_tag(v_x_734_))
{
case 0:
{
lean_object* v_c_735_; lean_object* v_c_x27_736_; lean_object* v___x_738_; uint8_t v_isShared_739_; uint8_t v_isSharedCheck_745_; 
v_c_735_ = lean_ctor_get(v_x_734_, 0);
v_c_x27_736_ = lean_ctor_get(v_x_734_, 1);
v_isSharedCheck_745_ = !lean_is_exclusive(v_x_734_);
if (v_isSharedCheck_745_ == 0)
{
v___x_738_ = v_x_734_;
v_isShared_739_ = v_isSharedCheck_745_;
goto v_resetjp_737_;
}
else
{
lean_inc(v_c_x27_736_);
lean_inc(v_c_735_);
lean_dec(v_x_734_);
v___x_738_ = lean_box(0);
v_isShared_739_ = v_isSharedCheck_745_;
goto v_resetjp_737_;
}
v_resetjp_737_:
{
lean_object* v___x_740_; lean_object* v___x_741_; lean_object* v___x_743_; 
v___x_740_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_740_, 0, v_c_735_);
v___x_741_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_741_, 0, v_c_x27_736_);
if (v_isShared_739_ == 0)
{
lean_ctor_set(v___x_738_, 1, v___x_741_);
lean_ctor_set(v___x_738_, 0, v___x_740_);
v___x_743_ = v___x_738_;
goto v_reusejp_742_;
}
else
{
lean_object* v_reuseFailAlloc_744_; 
v_reuseFailAlloc_744_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_744_, 0, v___x_740_);
lean_ctor_set(v_reuseFailAlloc_744_, 1, v___x_741_);
v___x_743_ = v_reuseFailAlloc_744_;
goto v_reusejp_742_;
}
v_reusejp_742_:
{
return v___x_743_;
}
}
}
case 1:
{
lean_object* v___x_746_; 
v___x_746_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__0));
return v___x_746_;
}
case 2:
{
lean_object* v_p_747_; lean_object* v_p_x27_748_; lean_object* v___x_750_; uint8_t v_isShared_751_; uint8_t v_isSharedCheck_757_; 
v_p_747_ = lean_ctor_get(v_x_734_, 0);
v_p_x27_748_ = lean_ctor_get(v_x_734_, 1);
v_isSharedCheck_757_ = !lean_is_exclusive(v_x_734_);
if (v_isSharedCheck_757_ == 0)
{
v___x_750_ = v_x_734_;
v_isShared_751_ = v_isSharedCheck_757_;
goto v_resetjp_749_;
}
else
{
lean_inc(v_p_x27_748_);
lean_inc(v_p_747_);
lean_dec(v_x_734_);
v___x_750_ = lean_box(0);
v_isShared_751_ = v_isSharedCheck_757_;
goto v_resetjp_749_;
}
v_resetjp_749_:
{
lean_object* v___x_752_; lean_object* v___x_753_; lean_object* v___x_755_; 
v___x_752_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_752_, 0, v_p_747_);
v___x_753_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_753_, 0, v_p_x27_748_);
if (v_isShared_751_ == 0)
{
lean_ctor_set_tag(v___x_750_, 0);
lean_ctor_set(v___x_750_, 1, v___x_753_);
lean_ctor_set(v___x_750_, 0, v___x_752_);
v___x_755_ = v___x_750_;
goto v_reusejp_754_;
}
else
{
lean_object* v_reuseFailAlloc_756_; 
v_reuseFailAlloc_756_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_756_, 0, v___x_752_);
lean_ctor_set(v_reuseFailAlloc_756_, 1, v___x_753_);
v___x_755_ = v_reuseFailAlloc_756_;
goto v_reusejp_754_;
}
v_reusejp_754_:
{
return v___x_755_;
}
}
}
case 3:
{
lean_object* v_p_758_; lean_object* v_p_x27_759_; lean_object* v___x_761_; uint8_t v_isShared_762_; uint8_t v_isSharedCheck_768_; 
v_p_758_ = lean_ctor_get(v_x_734_, 0);
v_p_x27_759_ = lean_ctor_get(v_x_734_, 1);
v_isSharedCheck_768_ = !lean_is_exclusive(v_x_734_);
if (v_isSharedCheck_768_ == 0)
{
v___x_761_ = v_x_734_;
v_isShared_762_ = v_isSharedCheck_768_;
goto v_resetjp_760_;
}
else
{
lean_inc(v_p_x27_759_);
lean_inc(v_p_758_);
lean_dec(v_x_734_);
v___x_761_ = lean_box(0);
v_isShared_762_ = v_isSharedCheck_768_;
goto v_resetjp_760_;
}
v_resetjp_760_:
{
lean_object* v___x_763_; lean_object* v___x_764_; lean_object* v___x_766_; 
v___x_763_ = lean_alloc_ctor(4, 1, 0);
lean_ctor_set(v___x_763_, 0, v_p_758_);
v___x_764_ = lean_alloc_ctor(4, 1, 0);
lean_ctor_set(v___x_764_, 0, v_p_x27_759_);
if (v_isShared_762_ == 0)
{
lean_ctor_set_tag(v___x_761_, 0);
lean_ctor_set(v___x_761_, 1, v___x_764_);
lean_ctor_set(v___x_761_, 0, v___x_763_);
v___x_766_ = v___x_761_;
goto v_reusejp_765_;
}
else
{
lean_object* v_reuseFailAlloc_767_; 
v_reuseFailAlloc_767_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_767_, 0, v___x_763_);
lean_ctor_set(v_reuseFailAlloc_767_, 1, v___x_764_);
v___x_766_ = v_reuseFailAlloc_767_;
goto v_reusejp_765_;
}
v_reusejp_765_:
{
return v___x_766_;
}
}
}
case 4:
{
lean_object* v_p_769_; lean_object* v_p_x27_770_; lean_object* v___x_772_; uint8_t v_isShared_773_; uint8_t v_isSharedCheck_779_; 
v_p_769_ = lean_ctor_get(v_x_734_, 0);
v_p_x27_770_ = lean_ctor_get(v_x_734_, 1);
v_isSharedCheck_779_ = !lean_is_exclusive(v_x_734_);
if (v_isSharedCheck_779_ == 0)
{
v___x_772_ = v_x_734_;
v_isShared_773_ = v_isSharedCheck_779_;
goto v_resetjp_771_;
}
else
{
lean_inc(v_p_x27_770_);
lean_inc(v_p_769_);
lean_dec(v_x_734_);
v___x_772_ = lean_box(0);
v_isShared_773_ = v_isSharedCheck_779_;
goto v_resetjp_771_;
}
v_resetjp_771_:
{
lean_object* v___x_774_; lean_object* v___x_775_; lean_object* v___x_777_; 
v___x_774_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_774_, 0, v_p_769_);
v___x_775_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_775_, 0, v_p_x27_770_);
if (v_isShared_773_ == 0)
{
lean_ctor_set_tag(v___x_772_, 0);
lean_ctor_set(v___x_772_, 1, v___x_775_);
lean_ctor_set(v___x_772_, 0, v___x_774_);
v___x_777_ = v___x_772_;
goto v_reusejp_776_;
}
else
{
lean_object* v_reuseFailAlloc_778_; 
v_reuseFailAlloc_778_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_778_, 0, v___x_774_);
lean_ctor_set(v_reuseFailAlloc_778_, 1, v___x_775_);
v___x_777_ = v_reuseFailAlloc_778_;
goto v_reusejp_776_;
}
v_reusejp_776_:
{
return v___x_777_;
}
}
}
case 5:
{
lean_object* v_p_780_; lean_object* v_q_781_; lean_object* v___x_783_; uint8_t v_isShared_784_; uint8_t v_isSharedCheck_790_; 
v_p_780_ = lean_ctor_get(v_x_734_, 0);
v_q_781_ = lean_ctor_get(v_x_734_, 1);
v_isSharedCheck_790_ = !lean_is_exclusive(v_x_734_);
if (v_isSharedCheck_790_ == 0)
{
v___x_783_ = v_x_734_;
v_isShared_784_ = v_isSharedCheck_790_;
goto v_resetjp_782_;
}
else
{
lean_inc(v_q_781_);
lean_inc(v_p_780_);
lean_dec(v_x_734_);
v___x_783_ = lean_box(0);
v_isShared_784_ = v_isSharedCheck_790_;
goto v_resetjp_782_;
}
v_resetjp_782_:
{
lean_object* v___x_785_; lean_object* v___x_786_; lean_object* v___x_788_; 
v___x_785_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_785_, 0, v_p_780_);
v___x_786_ = lean_alloc_ctor(4, 1, 0);
lean_ctor_set(v___x_786_, 0, v_q_781_);
if (v_isShared_784_ == 0)
{
lean_ctor_set_tag(v___x_783_, 0);
lean_ctor_set(v___x_783_, 1, v___x_786_);
lean_ctor_set(v___x_783_, 0, v___x_785_);
v___x_788_ = v___x_783_;
goto v_reusejp_787_;
}
else
{
lean_object* v_reuseFailAlloc_789_; 
v_reuseFailAlloc_789_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_789_, 0, v___x_785_);
lean_ctor_set(v_reuseFailAlloc_789_, 1, v___x_786_);
v___x_788_ = v_reuseFailAlloc_789_;
goto v_reusejp_787_;
}
v_reusejp_787_:
{
return v___x_788_;
}
}
}
case 6:
{
lean_object* v_p_791_; lean_object* v___x_792_; lean_object* v___x_793_; lean_object* v___x_794_; lean_object* v___x_795_; 
v_p_791_ = lean_ctor_get(v_x_734_, 0);
lean_inc(v_p_791_);
lean_dec_ref_known(v_x_734_, 1);
v___x_792_ = lean_box(1);
v___x_793_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__1, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__1);
v___x_794_ = lean_alloc_ctor(8, 2, 0);
lean_ctor_set(v___x_794_, 0, v___x_793_);
lean_ctor_set(v___x_794_, 1, v_p_791_);
v___x_795_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_795_, 0, v___x_792_);
lean_ctor_set(v___x_795_, 1, v___x_794_);
return v___x_795_;
}
case 7:
{
lean_object* v_p_796_; lean_object* v_q_797_; lean_object* v___x_799_; uint8_t v_isShared_800_; uint8_t v_isSharedCheck_807_; 
v_p_796_ = lean_ctor_get(v_x_734_, 0);
v_q_797_ = lean_ctor_get(v_x_734_, 1);
v_isSharedCheck_807_ = !lean_is_exclusive(v_x_734_);
if (v_isSharedCheck_807_ == 0)
{
v___x_799_ = v_x_734_;
v_isShared_800_ = v_isSharedCheck_807_;
goto v_resetjp_798_;
}
else
{
lean_inc(v_q_797_);
lean_inc(v_p_796_);
lean_dec(v_x_734_);
v___x_799_ = lean_box(0);
v_isShared_800_ = v_isSharedCheck_807_;
goto v_resetjp_798_;
}
v_resetjp_798_:
{
lean_object* v___x_801_; lean_object* v___x_803_; 
v___x_801_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__1, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__1);
if (v_isShared_800_ == 0)
{
lean_ctor_set_tag(v___x_799_, 11);
lean_ctor_set(v___x_799_, 1, v_p_796_);
lean_ctor_set(v___x_799_, 0, v___x_801_);
v___x_803_ = v___x_799_;
goto v_reusejp_802_;
}
else
{
lean_object* v_reuseFailAlloc_806_; 
v_reuseFailAlloc_806_ = lean_alloc_ctor(11, 2, 0);
lean_ctor_set(v_reuseFailAlloc_806_, 0, v___x_801_);
lean_ctor_set(v_reuseFailAlloc_806_, 1, v_p_796_);
v___x_803_ = v_reuseFailAlloc_806_;
goto v_reusejp_802_;
}
v_reusejp_802_:
{
lean_object* v___x_804_; lean_object* v___x_805_; 
v___x_804_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_804_, 0, v_q_797_);
v___x_805_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_805_, 0, v___x_803_);
lean_ctor_set(v___x_805_, 1, v___x_804_);
return v___x_805_;
}
}
}
case 8:
{
lean_object* v_p_808_; lean_object* v___x_809_; lean_object* v___x_810_; lean_object* v___x_811_; lean_object* v___x_812_; 
v_p_808_ = lean_ctor_get(v_x_734_, 0);
lean_inc(v_p_808_);
lean_dec_ref_known(v_x_734_, 1);
v___x_809_ = lean_box(1);
v___x_810_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__2, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__2_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__2);
v___x_811_ = lean_alloc_ctor(8, 2, 0);
lean_ctor_set(v___x_811_, 0, v___x_810_);
lean_ctor_set(v___x_811_, 1, v_p_808_);
v___x_812_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_812_, 0, v___x_809_);
lean_ctor_set(v___x_812_, 1, v___x_811_);
return v___x_812_;
}
case 9:
{
lean_object* v_p_x27_813_; lean_object* v_p_814_; lean_object* v___x_816_; uint8_t v_isShared_817_; uint8_t v_isSharedCheck_825_; 
v_p_x27_813_ = lean_ctor_get(v_x_734_, 0);
v_p_814_ = lean_ctor_get(v_x_734_, 1);
v_isSharedCheck_825_ = !lean_is_exclusive(v_x_734_);
if (v_isSharedCheck_825_ == 0)
{
v___x_816_ = v_x_734_;
v_isShared_817_ = v_isSharedCheck_825_;
goto v_resetjp_815_;
}
else
{
lean_inc(v_p_814_);
lean_inc(v_p_x27_813_);
lean_dec(v_x_734_);
v___x_816_ = lean_box(0);
v_isShared_817_ = v_isSharedCheck_825_;
goto v_resetjp_815_;
}
v_resetjp_815_:
{
lean_object* v___x_818_; lean_object* v___x_820_; 
v___x_818_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__1, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__1);
if (v_isShared_817_ == 0)
{
lean_ctor_set_tag(v___x_816_, 8);
lean_ctor_set(v___x_816_, 1, v_p_x27_813_);
lean_ctor_set(v___x_816_, 0, v___x_818_);
v___x_820_ = v___x_816_;
goto v_reusejp_819_;
}
else
{
lean_object* v_reuseFailAlloc_824_; 
v_reuseFailAlloc_824_ = lean_alloc_ctor(8, 2, 0);
lean_ctor_set(v_reuseFailAlloc_824_, 0, v___x_818_);
lean_ctor_set(v_reuseFailAlloc_824_, 1, v_p_x27_813_);
v___x_820_ = v_reuseFailAlloc_824_;
goto v_reusejp_819_;
}
v_reusejp_819_:
{
lean_object* v___x_821_; lean_object* v___x_822_; lean_object* v___x_823_; 
v___x_821_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__2, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__2_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__2);
v___x_822_ = lean_alloc_ctor(8, 2, 0);
lean_ctor_set(v___x_822_, 0, v___x_821_);
lean_ctor_set(v___x_822_, 1, v_p_814_);
v___x_823_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_823_, 0, v___x_820_);
lean_ctor_set(v___x_823_, 1, v___x_822_);
return v___x_823_;
}
}
}
case 10:
{
lean_object* v_p_826_; lean_object* v_q_827_; lean_object* v___x_829_; uint8_t v_isShared_830_; uint8_t v_isSharedCheck_837_; 
v_p_826_ = lean_ctor_get(v_x_734_, 0);
v_q_827_ = lean_ctor_get(v_x_734_, 1);
v_isSharedCheck_837_ = !lean_is_exclusive(v_x_734_);
if (v_isSharedCheck_837_ == 0)
{
v___x_829_ = v_x_734_;
v_isShared_830_ = v_isSharedCheck_837_;
goto v_resetjp_828_;
}
else
{
lean_inc(v_q_827_);
lean_inc(v_p_826_);
lean_dec(v_x_734_);
v___x_829_ = lean_box(0);
v_isShared_830_ = v_isSharedCheck_837_;
goto v_resetjp_828_;
}
v_resetjp_828_:
{
lean_object* v___x_831_; lean_object* v___x_833_; 
v___x_831_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__2, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__2_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__2);
if (v_isShared_830_ == 0)
{
lean_ctor_set_tag(v___x_829_, 11);
lean_ctor_set(v___x_829_, 1, v_p_826_);
lean_ctor_set(v___x_829_, 0, v___x_831_);
v___x_833_ = v___x_829_;
goto v_reusejp_832_;
}
else
{
lean_object* v_reuseFailAlloc_836_; 
v_reuseFailAlloc_836_ = lean_alloc_ctor(11, 2, 0);
lean_ctor_set(v_reuseFailAlloc_836_, 0, v___x_831_);
lean_ctor_set(v_reuseFailAlloc_836_, 1, v_p_826_);
v___x_833_ = v_reuseFailAlloc_836_;
goto v_reusejp_832_;
}
v_reusejp_832_:
{
lean_object* v___x_834_; lean_object* v___x_835_; 
v___x_834_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_834_, 0, v_q_827_);
v___x_835_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_835_, 0, v___x_833_);
lean_ctor_set(v___x_835_, 1, v___x_834_);
return v___x_835_;
}
}
}
default: 
{
lean_object* v_p_838_; lean_object* v_p_x27_839_; lean_object* v___x_841_; uint8_t v_isShared_842_; uint8_t v_isSharedCheck_850_; 
v_p_838_ = lean_ctor_get(v_x_734_, 0);
v_p_x27_839_ = lean_ctor_get(v_x_734_, 1);
v_isSharedCheck_850_ = !lean_is_exclusive(v_x_734_);
if (v_isSharedCheck_850_ == 0)
{
v___x_841_ = v_x_734_;
v_isShared_842_ = v_isSharedCheck_850_;
goto v_resetjp_840_;
}
else
{
lean_inc(v_p_x27_839_);
lean_inc(v_p_838_);
lean_dec(v_x_734_);
v___x_841_ = lean_box(0);
v_isShared_842_ = v_isSharedCheck_850_;
goto v_resetjp_840_;
}
v_resetjp_840_:
{
lean_object* v___x_843_; lean_object* v___x_845_; 
v___x_843_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__2, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__2_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__2);
if (v_isShared_842_ == 0)
{
lean_ctor_set(v___x_841_, 1, v_p_838_);
lean_ctor_set(v___x_841_, 0, v___x_843_);
v___x_845_ = v___x_841_;
goto v_reusejp_844_;
}
else
{
lean_object* v_reuseFailAlloc_849_; 
v_reuseFailAlloc_849_ = lean_alloc_ctor(11, 2, 0);
lean_ctor_set(v_reuseFailAlloc_849_, 0, v___x_843_);
lean_ctor_set(v_reuseFailAlloc_849_, 1, v_p_838_);
v___x_845_ = v_reuseFailAlloc_849_;
goto v_reusejp_844_;
}
v_reusejp_844_:
{
lean_object* v___x_846_; lean_object* v___x_847_; lean_object* v___x_848_; 
v___x_846_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__1, &lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg___closed__1);
v___x_847_ = lean_alloc_ctor(11, 2, 0);
lean_ctor_set(v___x_847_, 0, v___x_846_);
lean_ctor_set(v___x_847_, 1, v_p_x27_839_);
v___x_848_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_848_, 0, v___x_845_);
lean_ctor_set(v___x_848_, 1, v___x_847_);
return v___x_848_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags(lean_object* v_S_851_, lean_object* v_d_852_, lean_object* v_x_853_){
_start:
{
lean_object* v___x_854_; 
v___x_854_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___redArg(v_x_853_);
return v___x_854_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags___boxed(lean_object* v_S_855_, lean_object* v_d_856_, lean_object* v_x_857_){
_start:
{
lean_object* v_res_858_; 
v_res_858_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_Ch_queryTags(v_S_855_, v_d_856_, v_x_857_);
lean_dec(v_d_856_);
lean_dec(v_S_855_);
return v_res_858_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__9(void){
_start:
{
lean_object* v___x_928_; 
v___x_928_ = l_Array_mkArray0(lean_box(0));
return v___x_928_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__15(void){
_start:
{
lean_object* v___x_938_; lean_object* v___x_939_; 
v___x_938_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__14));
v___x_939_ = l_String_toRawSubstring_x27(v___x_938_);
return v___x_939_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__24(void){
_start:
{
lean_object* v___x_959_; lean_object* v___x_960_; 
v___x_959_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__23));
v___x_960_ = l_String_toRawSubstring_x27(v___x_959_);
return v___x_960_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__31(void){
_start:
{
lean_object* v___x_978_; lean_object* v___x_979_; 
v___x_978_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__30));
v___x_979_ = l_String_toRawSubstring_x27(v___x_978_);
return v___x_979_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__38(void){
_start:
{
lean_object* v___x_997_; lean_object* v___x_998_; 
v___x_997_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__37));
v___x_998_ = l_String_toRawSubstring_x27(v___x_997_);
return v___x_998_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__45(void){
_start:
{
lean_object* v___x_1016_; lean_object* v___x_1017_; 
v___x_1016_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__44));
v___x_1017_ = l_String_toRawSubstring_x27(v___x_1016_);
return v___x_1017_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__52(void){
_start:
{
lean_object* v___x_1035_; lean_object* v___x_1036_; 
v___x_1035_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__51));
v___x_1036_ = l_String_toRawSubstring_x27(v___x_1035_);
return v___x_1036_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__59(void){
_start:
{
lean_object* v___x_1054_; lean_object* v___x_1055_; 
v___x_1054_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__58));
v___x_1055_ = l_String_toRawSubstring_x27(v___x_1054_);
return v___x_1055_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__66(void){
_start:
{
lean_object* v___x_1073_; lean_object* v___x_1074_; 
v___x_1073_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__65));
v___x_1074_ = l_String_toRawSubstring_x27(v___x_1073_);
return v___x_1074_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__73(void){
_start:
{
lean_object* v___x_1092_; lean_object* v___x_1093_; 
v___x_1092_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__72));
v___x_1093_ = l_String_toRawSubstring_x27(v___x_1092_);
return v___x_1093_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__80(void){
_start:
{
lean_object* v___x_1111_; lean_object* v___x_1112_; 
v___x_1111_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__79));
v___x_1112_ = l_String_toRawSubstring_x27(v___x_1111_);
return v___x_1112_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__87(void){
_start:
{
lean_object* v___x_1130_; lean_object* v___x_1131_; 
v___x_1130_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__86));
v___x_1131_ = l_String_toRawSubstring_x27(v___x_1130_);
return v___x_1131_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1(lean_object* v_x_1147_, lean_object* v_a_1148_, lean_object* v_a_1149_){
_start:
{
lean_object* v___x_1150_; uint8_t v___x_1151_; 
v___x_1150_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch_tacticBsimp___closed__19));
v___x_1151_ = l_Lean_Syntax_isOfKind(v_x_1147_, v___x_1150_);
if (v___x_1151_ == 0)
{
lean_object* v___x_1152_; lean_object* v___x_1153_; 
v___x_1152_ = lean_box(1);
v___x_1153_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1153_, 0, v___x_1152_);
lean_ctor_set(v___x_1153_, 1, v_a_1149_);
return v___x_1153_;
}
else
{
lean_object* v_quotContext_1154_; lean_object* v_currMacroScope_1155_; lean_object* v_ref_1156_; uint8_t v___x_1157_; lean_object* v___x_1158_; lean_object* v___x_1159_; lean_object* v___x_1160_; lean_object* v___x_1161_; lean_object* v___x_1162_; lean_object* v___x_1163_; lean_object* v___x_1164_; lean_object* v___x_1165_; lean_object* v___x_1166_; lean_object* v___x_1167_; lean_object* v___x_1168_; lean_object* v___x_1169_; lean_object* v___x_1170_; lean_object* v___x_1171_; lean_object* v___x_1172_; lean_object* v___x_1173_; lean_object* v___x_1174_; lean_object* v___x_1175_; lean_object* v___x_1176_; lean_object* v___x_1177_; lean_object* v___x_1178_; lean_object* v___x_1179_; lean_object* v___x_1180_; lean_object* v___x_1181_; lean_object* v___x_1182_; lean_object* v___x_1183_; lean_object* v___x_1184_; lean_object* v___x_1185_; lean_object* v___x_1186_; lean_object* v___x_1187_; lean_object* v___x_1188_; lean_object* v___x_1189_; lean_object* v___x_1190_; lean_object* v___x_1191_; lean_object* v___x_1192_; lean_object* v___x_1193_; lean_object* v___x_1194_; lean_object* v___x_1195_; lean_object* v___x_1196_; lean_object* v___x_1197_; lean_object* v___x_1198_; lean_object* v___x_1199_; lean_object* v___x_1200_; lean_object* v___x_1201_; lean_object* v___x_1202_; lean_object* v___x_1203_; lean_object* v___x_1204_; lean_object* v___x_1205_; lean_object* v___x_1206_; lean_object* v___x_1207_; lean_object* v___x_1208_; lean_object* v___x_1209_; lean_object* v___x_1210_; lean_object* v___x_1211_; lean_object* v___x_1212_; lean_object* v___x_1213_; lean_object* v___x_1214_; lean_object* v___x_1215_; lean_object* v___x_1216_; lean_object* v___x_1217_; lean_object* v___x_1218_; lean_object* v___x_1219_; lean_object* v___x_1220_; lean_object* v___x_1221_; lean_object* v___x_1222_; lean_object* v___x_1223_; lean_object* v___x_1224_; lean_object* v___x_1225_; lean_object* v___x_1226_; lean_object* v___x_1227_; lean_object* v___x_1228_; lean_object* v___x_1229_; lean_object* v___x_1230_; lean_object* v___x_1231_; lean_object* v___x_1232_; lean_object* v___x_1233_; lean_object* v___x_1234_; lean_object* v___x_1235_; lean_object* v___x_1236_; lean_object* v___x_1237_; lean_object* v___x_1238_; lean_object* v___x_1239_; lean_object* v___x_1240_; lean_object* v___x_1241_; lean_object* v___x_1242_; lean_object* v___x_1243_; lean_object* v___x_1244_; lean_object* v___x_1245_; lean_object* v___x_1246_; lean_object* v___x_1247_; lean_object* v___x_1248_; lean_object* v___x_1249_; lean_object* v___x_1250_; lean_object* v___x_1251_; lean_object* v___x_1252_; lean_object* v___x_1253_; lean_object* v___x_1254_; lean_object* v___x_1255_; lean_object* v___x_1256_; lean_object* v___x_1257_; lean_object* v___x_1258_; lean_object* v___x_1259_; lean_object* v___x_1260_; lean_object* v___x_1261_; lean_object* v___x_1262_; lean_object* v___x_1263_; lean_object* v___x_1264_; lean_object* v___x_1265_; lean_object* v___x_1266_; lean_object* v___x_1267_; lean_object* v___x_1268_; lean_object* v___x_1269_; 
v_quotContext_1154_ = lean_ctor_get(v_a_1148_, 1);
v_currMacroScope_1155_ = lean_ctor_get(v_a_1148_, 2);
v_ref_1156_ = lean_ctor_get(v_a_1148_, 5);
v___x_1157_ = 0;
v___x_1158_ = l_Lean_SourceInfo_fromRef(v_ref_1156_, v___x_1157_);
v___x_1159_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__3));
v___x_1160_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__4));
lean_inc_n(v___x_1158_, 32);
v___x_1161_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1161_, 0, v___x_1158_);
lean_ctor_set(v___x_1161_, 1, v___x_1159_);
v___x_1162_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__6));
v___x_1163_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__8));
v___x_1164_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__9, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__9_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__9);
v___x_1165_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_1165_, 0, v___x_1158_);
lean_ctor_set(v___x_1165_, 1, v___x_1163_);
lean_ctor_set(v___x_1165_, 2, v___x_1164_);
lean_inc_ref_n(v___x_1165_, 24);
v___x_1166_ = l_Lean_Syntax_node1(v___x_1158_, v___x_1162_, v___x_1165_);
v___x_1167_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__10));
v___x_1168_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1168_, 0, v___x_1158_);
lean_ctor_set(v___x_1168_, 1, v___x_1167_);
v___x_1169_ = l_Lean_Syntax_node1(v___x_1158_, v___x_1163_, v___x_1168_);
v___x_1170_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__11));
v___x_1171_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1171_, 0, v___x_1158_);
lean_ctor_set(v___x_1171_, 1, v___x_1170_);
v___x_1172_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__13));
v___x_1173_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__15, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__15_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__15);
v___x_1174_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__18));
lean_inc_n(v_currMacroScope_1155_, 11);
lean_inc_n(v_quotContext_1154_, 11);
v___x_1175_ = l_Lean_addMacroScope(v_quotContext_1154_, v___x_1174_, v_currMacroScope_1155_);
v___x_1176_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__21));
v___x_1177_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1177_, 0, v___x_1158_);
lean_ctor_set(v___x_1177_, 1, v___x_1173_);
lean_ctor_set(v___x_1177_, 2, v___x_1175_);
lean_ctor_set(v___x_1177_, 3, v___x_1176_);
v___x_1178_ = l_Lean_Syntax_node3(v___x_1158_, v___x_1172_, v___x_1165_, v___x_1165_, v___x_1177_);
v___x_1179_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__22));
v___x_1180_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1180_, 0, v___x_1158_);
lean_ctor_set(v___x_1180_, 1, v___x_1179_);
v___x_1181_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__24, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__24_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__24);
v___x_1182_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__26));
v___x_1183_ = l_Lean_addMacroScope(v_quotContext_1154_, v___x_1182_, v_currMacroScope_1155_);
v___x_1184_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__29));
v___x_1185_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1185_, 0, v___x_1158_);
lean_ctor_set(v___x_1185_, 1, v___x_1181_);
lean_ctor_set(v___x_1185_, 2, v___x_1183_);
lean_ctor_set(v___x_1185_, 3, v___x_1184_);
v___x_1186_ = l_Lean_Syntax_node3(v___x_1158_, v___x_1172_, v___x_1165_, v___x_1165_, v___x_1185_);
v___x_1187_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__31, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__31_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__31);
v___x_1188_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__33));
v___x_1189_ = l_Lean_addMacroScope(v_quotContext_1154_, v___x_1188_, v_currMacroScope_1155_);
v___x_1190_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__36));
v___x_1191_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1191_, 0, v___x_1158_);
lean_ctor_set(v___x_1191_, 1, v___x_1187_);
lean_ctor_set(v___x_1191_, 2, v___x_1189_);
lean_ctor_set(v___x_1191_, 3, v___x_1190_);
v___x_1192_ = l_Lean_Syntax_node3(v___x_1158_, v___x_1172_, v___x_1165_, v___x_1165_, v___x_1191_);
v___x_1193_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__38, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__38_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__38);
v___x_1194_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__40));
v___x_1195_ = l_Lean_addMacroScope(v_quotContext_1154_, v___x_1194_, v_currMacroScope_1155_);
v___x_1196_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__43));
v___x_1197_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1197_, 0, v___x_1158_);
lean_ctor_set(v___x_1197_, 1, v___x_1193_);
lean_ctor_set(v___x_1197_, 2, v___x_1195_);
lean_ctor_set(v___x_1197_, 3, v___x_1196_);
v___x_1198_ = l_Lean_Syntax_node3(v___x_1158_, v___x_1172_, v___x_1165_, v___x_1165_, v___x_1197_);
v___x_1199_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__45, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__45_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__45);
v___x_1200_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__47));
v___x_1201_ = l_Lean_addMacroScope(v_quotContext_1154_, v___x_1200_, v_currMacroScope_1155_);
v___x_1202_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__50));
v___x_1203_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1203_, 0, v___x_1158_);
lean_ctor_set(v___x_1203_, 1, v___x_1199_);
lean_ctor_set(v___x_1203_, 2, v___x_1201_);
lean_ctor_set(v___x_1203_, 3, v___x_1202_);
v___x_1204_ = l_Lean_Syntax_node3(v___x_1158_, v___x_1172_, v___x_1165_, v___x_1165_, v___x_1203_);
v___x_1205_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__52, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__52_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__52);
v___x_1206_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__54));
v___x_1207_ = l_Lean_addMacroScope(v_quotContext_1154_, v___x_1206_, v_currMacroScope_1155_);
v___x_1208_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__57));
v___x_1209_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1209_, 0, v___x_1158_);
lean_ctor_set(v___x_1209_, 1, v___x_1205_);
lean_ctor_set(v___x_1209_, 2, v___x_1207_);
lean_ctor_set(v___x_1209_, 3, v___x_1208_);
v___x_1210_ = l_Lean_Syntax_node3(v___x_1158_, v___x_1172_, v___x_1165_, v___x_1165_, v___x_1209_);
v___x_1211_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__59, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__59_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__59);
v___x_1212_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__61));
v___x_1213_ = l_Lean_addMacroScope(v_quotContext_1154_, v___x_1212_, v_currMacroScope_1155_);
v___x_1214_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__64));
v___x_1215_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1215_, 0, v___x_1158_);
lean_ctor_set(v___x_1215_, 1, v___x_1211_);
lean_ctor_set(v___x_1215_, 2, v___x_1213_);
lean_ctor_set(v___x_1215_, 3, v___x_1214_);
v___x_1216_ = l_Lean_Syntax_node3(v___x_1158_, v___x_1172_, v___x_1165_, v___x_1165_, v___x_1215_);
v___x_1217_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__66, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__66_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__66);
v___x_1218_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__68));
v___x_1219_ = l_Lean_addMacroScope(v_quotContext_1154_, v___x_1218_, v_currMacroScope_1155_);
v___x_1220_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__71));
v___x_1221_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1221_, 0, v___x_1158_);
lean_ctor_set(v___x_1221_, 1, v___x_1217_);
lean_ctor_set(v___x_1221_, 2, v___x_1219_);
lean_ctor_set(v___x_1221_, 3, v___x_1220_);
v___x_1222_ = l_Lean_Syntax_node3(v___x_1158_, v___x_1172_, v___x_1165_, v___x_1165_, v___x_1221_);
v___x_1223_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__73, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__73_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__73);
v___x_1224_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__75));
v___x_1225_ = l_Lean_addMacroScope(v_quotContext_1154_, v___x_1224_, v_currMacroScope_1155_);
v___x_1226_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__78));
v___x_1227_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1227_, 0, v___x_1158_);
lean_ctor_set(v___x_1227_, 1, v___x_1223_);
lean_ctor_set(v___x_1227_, 2, v___x_1225_);
lean_ctor_set(v___x_1227_, 3, v___x_1226_);
v___x_1228_ = l_Lean_Syntax_node3(v___x_1158_, v___x_1172_, v___x_1165_, v___x_1165_, v___x_1227_);
v___x_1229_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__80, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__80_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__80);
v___x_1230_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__82));
v___x_1231_ = l_Lean_addMacroScope(v_quotContext_1154_, v___x_1230_, v_currMacroScope_1155_);
v___x_1232_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__85));
v___x_1233_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1233_, 0, v___x_1158_);
lean_ctor_set(v___x_1233_, 1, v___x_1229_);
lean_ctor_set(v___x_1233_, 2, v___x_1231_);
lean_ctor_set(v___x_1233_, 3, v___x_1232_);
v___x_1234_ = l_Lean_Syntax_node3(v___x_1158_, v___x_1172_, v___x_1165_, v___x_1165_, v___x_1233_);
v___x_1235_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__87, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__87_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__87);
v___x_1236_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__88));
v___x_1237_ = l_Lean_addMacroScope(v_quotContext_1154_, v___x_1236_, v_currMacroScope_1155_);
v___x_1238_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__91));
v___x_1239_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1239_, 0, v___x_1158_);
lean_ctor_set(v___x_1239_, 1, v___x_1235_);
lean_ctor_set(v___x_1239_, 2, v___x_1237_);
lean_ctor_set(v___x_1239_, 3, v___x_1238_);
v___x_1240_ = l_Lean_Syntax_node3(v___x_1158_, v___x_1172_, v___x_1165_, v___x_1165_, v___x_1239_);
v___x_1241_ = lean_unsigned_to_nat(21u);
v___x_1242_ = lean_mk_empty_array_with_capacity(v___x_1241_);
v___x_1243_ = lean_array_push(v___x_1242_, v___x_1178_);
lean_inc_ref_n(v___x_1180_, 9);
v___x_1244_ = lean_array_push(v___x_1243_, v___x_1180_);
v___x_1245_ = lean_array_push(v___x_1244_, v___x_1186_);
v___x_1246_ = lean_array_push(v___x_1245_, v___x_1180_);
v___x_1247_ = lean_array_push(v___x_1246_, v___x_1192_);
v___x_1248_ = lean_array_push(v___x_1247_, v___x_1180_);
v___x_1249_ = lean_array_push(v___x_1248_, v___x_1198_);
v___x_1250_ = lean_array_push(v___x_1249_, v___x_1180_);
v___x_1251_ = lean_array_push(v___x_1250_, v___x_1204_);
v___x_1252_ = lean_array_push(v___x_1251_, v___x_1180_);
v___x_1253_ = lean_array_push(v___x_1252_, v___x_1210_);
v___x_1254_ = lean_array_push(v___x_1253_, v___x_1180_);
v___x_1255_ = lean_array_push(v___x_1254_, v___x_1216_);
v___x_1256_ = lean_array_push(v___x_1255_, v___x_1180_);
v___x_1257_ = lean_array_push(v___x_1256_, v___x_1222_);
v___x_1258_ = lean_array_push(v___x_1257_, v___x_1180_);
v___x_1259_ = lean_array_push(v___x_1258_, v___x_1228_);
v___x_1260_ = lean_array_push(v___x_1259_, v___x_1180_);
v___x_1261_ = lean_array_push(v___x_1260_, v___x_1234_);
v___x_1262_ = lean_array_push(v___x_1261_, v___x_1180_);
v___x_1263_ = lean_array_push(v___x_1262_, v___x_1240_);
v___x_1264_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_1264_, 0, v___x_1158_);
lean_ctor_set(v___x_1264_, 1, v___x_1163_);
lean_ctor_set(v___x_1264_, 2, v___x_1263_);
v___x_1265_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___closed__92));
v___x_1266_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1266_, 0, v___x_1158_);
lean_ctor_set(v___x_1266_, 1, v___x_1265_);
v___x_1267_ = l_Lean_Syntax_node3(v___x_1158_, v___x_1163_, v___x_1171_, v___x_1264_, v___x_1266_);
v___x_1268_ = l_Lean_Syntax_node6(v___x_1158_, v___x_1160_, v___x_1161_, v___x_1166_, v___x_1165_, v___x_1169_, v___x_1267_, v___x_1165_);
v___x_1269_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1269_, 0, v___x_1268_);
lean_ctor_set(v___x_1269_, 1, v_a_1149_);
return v___x_1269_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1___boxed(lean_object* v_x_1270_, lean_object* v_a_1271_, lean_object* v_a_1272_){
_start:
{
lean_object* v_res_1273_; 
v_res_1273_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Chain_0__TensorEngine_Programs_AttnNet_Ch___aux__TensorEngine__Proofs__AttentionLimit__Chain______macroRules____private__TensorEngine__Proofs__AttentionLimit__Chain__0__TensorEngine__Programs__AttnNet__Ch__tacticBsimp__1(v_x_1270_, v_a_1271_, v_a_1272_);
lean_dec_ref(v_a_1271_);
return v_res_1273_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Limit(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_RowEval(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Step2G(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Step2Forms(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Chain(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Limit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_RowEval(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Step2G(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Step2Forms(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
